// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `--ui dashboard` presenter for `aiperf eval run`: the TUI's
//! evaluation page on the alternate screen.
//!
//! Composition: one [`DashboardSession`] owns the terminal (render thread,
//! coalescing inbox, console-log divert); one [`Feed`] implements every suite
//! observer ([`EvalRunProgress`], [`EvalRunLive`], [`ImagesProgress`],
//! [`AcquisitionProgress`]) by handing each observation to the
//! `EvalRunEventV2` producer
//! ([`aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer`]), which encodes
//! one frame per fact; the frames cross a bounded in-process channel
//! ([`aiperf_eval::runs::scheduler::frame_channel`]) to one consumer thread, which
//! decodes them, reduces them through [`wire::WireReducer`] and writes the
//! resulting evaluation events into the inbox. Observers therefore only take
//! two short locks and never touch the terminal; and a signal watcher keeps
//! ctrl+c, SIGTERM, and SIGHUP honest while the screen is up.
//!
//! The page is fed from the **wire**, not from a private callback channel:
//! the reducer is the same one the protocol-v2 eval envelope is defined
//! against,
//! so the terminal renderer and the `--web` viewer read the same facts. The
//! private translator survives only as the equivalence oracle in
//! `dashboard::translate`'s tests; no production path uses it.
//!
//! Observation is a side-channel and its losses are the view's, never the
//! suite's: a frame the producer cannot build, admit or encode, and a frame
//! the transport cannot queue, are both dropped and counted. The journal
//! stays authoritative for committed lifecycle, retries and termination.
//!
//! Cancellation: `ctrl+c` sends a process-directed SIGINT. While a suite,
//! eligibility run, or image pool owns shutdown signals
//! ([`super::shutdown::is_shutdown_owned`]) it cancels through that owner
//! (live trials retire their containers; the run resumes), and the page
//! shows Cancelling. Outside an owner (resolving, fetching sources) the
//! command ends at once with exit 130 after restoring the terminal. A second
//! `ctrl+c` stops at once, like SIGKILL, leaving containers for the next
//! run's label sweep.

pub(crate) mod translate;
// The wire consumer of the `EvalRunEventV2` boundary: the page's own event
// source in production (see the module documentation).
pub(crate) mod wire;

use std::collections::VecDeque;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::tui::eval::model::{EvalEvent, PrepPhase};
use crate::tui::model::LogRecord;
use crate::tui::panels::logs::plain_log_line;
use crate::tui::terminal::HostRequest;
use aiperf_eval::model::wire::eval_run::event::{EvalRunEventV2, EvalRunPrepPhaseV2};
use aiperf_eval::model::wire::journal::EvalJournalEvent;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::model::wire::trial::stage::TrialStage;
use aiperf_eval::runs::journal::EvalJournalRecord;
use aiperf_eval::runs::scheduler::frame_channel::{FRAME_CHANNEL_CAPACITY, FrameChannel};
use aiperf_eval::runs::scheduler::live::{
    EvalRunLive, ModelCallObservation, TrialBudgetObservation,
};
use aiperf_eval::runs::scheduler::observe_v2::{EvalRunEventProducer, EvalRunEventSink};
use aiperf_eval::runs::scheduler::progress::EvalRunProgress;
use aiperf_eval::runs::trial::images::pool::{ImagesProgress, ImagesProgressEvent};

use super::presenter::{DashboardInputs, EvalPresenter};
use super::progress::ProgressPhase;
use crate::dashboard_view::DashboardSession;

/// The exit status of a command the operator stopped.
const EXIT_INTERRUPTED: i32 = 130;

/// Every suite observer, feeding the wire producer.
struct Feed {
    producer: EvalRunEventProducer,
    /// A suite pass started. Taken from [`EvalRunProgress::replay`], the
    /// durable start of the pass, so recovery guidance never waits on the
    /// wire consumer having caught up with the plan frame.
    is_planned: AtomicBool,
    /// The journal's close state.
    close: CloseState,
}

/// The journal's close state, tracked from the durable event itself so
/// recovery guidance never depends on what the view could present.
#[derive(Debug, Default)]
struct CloseState {
    /// The journal closed.
    is_closed: AtomicBool,
    /// The closing event's completeness (meaningful once `is_closed`).
    is_complete: AtomicBool,
}

impl CloseState {
    fn observe(&self, event: &EvalJournalEvent) {
        if let EvalJournalEvent::Closed { complete } = event {
            self.is_closed.store(true, Ordering::Release);
            self.is_complete.store(*complete, Ordering::Release);
        }
    }

    /// A pass reopens the journal; only its own generation's close counts.
    fn reopen(&self) {
        self.is_closed.store(false, Ordering::Release);
    }

    fn is_closed(&self) -> bool {
        self.is_closed.load(Ordering::Acquire)
    }

    /// The journal closed with work outstanding (aborted admission, …):
    /// resume only re-reports a closed journal, so recovery is a new run.
    fn is_closed_incomplete(&self) -> bool {
        self.is_closed() && !self.is_complete.load(Ordering::Acquire)
    }
}

impl Feed {
    /// Track the journal's close from the durable event itself, so recovery
    /// guidance never depends on what the view could present.
    fn observe_close(&self, event: &EvalJournalEvent) {
        self.close.observe(event);
    }

    /// A suite started and its journal never closed (cancelled or failed).
    fn is_interrupted(&self) -> bool {
        self.is_planned.load(Ordering::Acquire) && !self.close.is_closed()
    }

    /// The journal closed with work outstanding: resume only re-reports a
    /// closed journal, so recovery is a new run, not a resume.
    fn is_closed_incomplete(&self) -> bool {
        self.close.is_closed_incomplete()
    }
}

impl EvalRunProgress for Feed {
    fn replay(
        &self,
        repetitions: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    ) {
        // A pass reopens the journal; only its own generation's close counts.
        self.close.reopen();
        for record in records {
            self.observe_close(&record.event);
        }
        // The pass started: durable, and known before any frame is consumed.
        self.is_planned.store(true, Ordering::Release);
        self.producer
            .replay(repetitions, concurrency, history, records);
    }

    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        self.observe_close(&event);
        self.producer.appended(seq, event);
    }
}

impl EvalRunLive for Feed {
    fn stage(&self, key: &TrialKey, stage: TrialStage) {
        self.producer.stage(key, stage);
    }

    fn budget(&self, key: &TrialKey, budget: TrialBudgetObservation) {
        self.producer.budget(key, budget);
    }

    fn model_call(&self, key: &TrialKey, call: ModelCallObservation) {
        self.producer.model_call(key, call);
    }

    fn admission_paused(&self, is_paused: bool) {
        self.producer.admission_paused(is_paused);
    }
}

impl ImagesProgress for Feed {
    fn update(&self, event: &ImagesProgressEvent) {
        self.producer.images(
            count(event.prepared + event.reused + event.failed),
            count(event.reused),
            count(event.failed),
            count(event.total),
        );
    }
}

impl aiperf_eval::source::AcquisitionProgress for Feed {
    fn progressed(&self, completed: usize, total: usize) {
        self.producer.sources(count(completed), count(total));
    }
}

/// One observation counter as the envelope's `u32` field.
fn count(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// The wire step for a preparation transition, or `None` for a step the
/// suite's observation window cannot carry.
///
/// The window ends at the journal's close: the envelope's authority refuses a
/// provisional fact arriving after it (the close authoritatively supersedes
/// one), and the CLI's last step — assembling, exporting and uploading the
/// report — happens after the suite has closed. That step is the presenter's
/// own, not a suite observation, so it is presented directly; every step
/// inside the window travels as a `phase` frame.
const fn wire_phase(phase: ProgressPhase) -> Option<EvalRunPrepPhaseV2> {
    match phase {
        ProgressPhase::Resolve => Some(EvalRunPrepPhaseV2::Resolve),
        ProgressPhase::Sources => Some(EvalRunPrepPhaseV2::Sources),
        ProgressPhase::Preflight => Some(EvalRunPrepPhaseV2::Preflight),
        ProgressPhase::Images => Some(EvalRunPrepPhaseV2::Images),
        ProgressPhase::Eligibility => Some(EvalRunPrepPhaseV2::Eligibility),
        ProgressPhase::Report => None,
    }
}

/// The full-screen eval presenter.
pub(crate) struct DashboardPresenter {
    session: Arc<DashboardSession>,
    feed: Arc<Feed>,
    /// The page's wire transport.
    ///
    /// The in-process producer emits into it, and — when the engine runs in a
    /// child — the parent forwards the child's `EvalRunEventV2` frames into the
    /// same bounded channel and the same reducer. Only one of the two ever
    /// produces for a given session, so the page is fed from the wire either way
    /// without duplicating a fact.
    wire: Arc<dyn EvalRunEventSink>,
    run_dir: Mutex<Option<PathBuf>>,
    screenshot_dir: PathBuf,
    /// Screenshots already in `screenshot_dir` at start (a resume reuses it).
    screenshots_before: usize,
    /// Warnings and errors the log pane showed, replayed on the console once
    /// the screen is released (they would otherwise vanish with it).
    warnings: Arc<Mutex<Warnings>>,
    is_released: AtomicBool,
}

/// Warnings kept for the console replay; later ones are counted, not kept.
const MAX_REPLAYED_WARNINGS: usize = 100;

/// The log pane's warnings and errors, bounded.
#[derive(Debug, Default)]
struct Warnings {
    lines: Vec<String>,
    not_kept: usize,
}

/// Keep `record` for the console replay when it is a warning or worse.
fn keep_warning(warnings: &Mutex<Warnings>, record: &LogRecord) {
    if matches!(record.level.as_str(), "WARNING" | "ERROR" | "CRITICAL") {
        let mut warnings = warnings.lock().unwrap_or_else(PoisonError::into_inner);
        if warnings.lines.len() < MAX_REPLAYED_WARNINGS {
            warnings.lines.push(plain_log_line(record));
        } else {
            warnings.not_kept += 1;
        }
    }
}

/// Files in `dir` (zero when it does not exist).
fn file_count(dir: &Path) -> usize {
    std::fs::read_dir(dir).map_or(0, Iterator::count)
}

impl DashboardPresenter {
    /// Take over the terminal and show the evaluation page.
    pub(crate) fn start(inputs: DashboardInputs) -> std::io::Result<Self> {
        // Signal streams first: once raw mode and the alternate screen are
        // up, no signal may take the default disposition.
        let watched = watch_signals()?;
        let warnings: Arc<Mutex<Warnings>> = Arc::default();
        let screenshots_before = file_count(&inputs.screenshot_dir);
        let kept = Arc::clone(&warnings);
        let session = Arc::new(DashboardSession::start_with(
            inputs.screenshot_dir.clone(),
            false,
            Arc::new(Mutex::new(VecDeque::new())),
            Arc::new(on_host_request),
            Some(Arc::new(move |record: &LogRecord| {
                keep_warning(&kept, record)
            })),
        )?);
        *watched.lock().unwrap_or_else(PoisonError::into_inner) = Arc::downgrade(&session);
        // The presenter's own identity, shown before the plan frame arrives:
        // the suite plan carries the same subtitle for a wire consumer, and
        // the page applies it idempotently.
        session
            .inbox()
            .eval(EvalEvent::Subtitle(inputs.subtitle.clone()));
        let (channel, receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        let wire: Arc<dyn EvalRunEventSink> = Arc::new(channel);
        let feed = Arc::new(Feed {
            producer: EvalRunEventProducer::new(
                Arc::clone(&wire),
                inputs.eval_run_id,
                Some(inputs.subtitle),
            ),
            is_planned: AtomicBool::new(false),
            close: CloseState::default(),
        });
        // One consumer for the whole pass: frames are reduced in emission
        // order and written to the inbox, so the page sees the same ordered
        // events the private channel delivered. The thread ends when the
        // presenter (the last producer end) is dropped.
        let consumer = Arc::clone(&session);
        std::thread::Builder::new()
            .name("aiperf-eval-dashboard-wire".to_owned())
            .spawn(move || wire::consume(receiver, |event| consumer.inbox().eval(event)))?;
        Ok(Self {
            session,
            feed,
            wire,
            run_dir: Mutex::new(None),
            screenshot_dir: inputs.screenshot_dir,
            screenshots_before,
            warnings,
            is_released: AtomicBool::new(false),
        })
    }
}

impl EvalPresenter for DashboardPresenter {
    fn progress(&self) -> Option<Arc<dyn EvalRunProgress>> {
        Some(self.feed.clone())
    }

    fn live(&self) -> Option<Arc<dyn EvalRunLive>> {
        Some(self.feed.clone())
    }

    fn images(&self) -> Option<Arc<dyn ImagesProgress>> {
        Some(self.feed.clone())
    }

    fn sources(&self) -> Option<Arc<dyn aiperf_eval::source::AcquisitionProgress>> {
        Some(self.feed.clone())
    }

    fn run_dir(&self, run_dir: &Path) {
        *self.run_dir.lock().unwrap_or_else(PoisonError::into_inner) = Some(run_dir.to_owned());
    }

    fn phase(&self, phase: ProgressPhase) {
        match wire_phase(phase) {
            Some(phase) => self.feed.producer.phase(phase),
            // See `wire_phase`: the close ends the suite's observation window,
            // so the presenter presents its own post-suite step directly.
            None => self
                .session
                .inbox()
                .eval(EvalEvent::Phase(PrepPhase::Report)),
        }
    }

    fn observe(&self, encoded: &str, event: &EvalRunEventV2) {
        // The engine child's frames enter the page's own bounded transport, so
        // the same reducer, the same ordering and the same drop accounting apply
        // whether the producer was in this process or behind the boundary.
        self.wire.emit(
            encoded.to_owned(),
            aiperf_eval::runs::scheduler::observe_v2::EvalRunDropClass::of(event.kind()),
        );
    }

    /// Restore the terminal, then leave the recovery guidance on the console
    /// for a suite that was interrupted or closed with work outstanding.
    fn release(&self) {
        if self.is_released.swap(true, Ordering::AcqRel) {
            return;
        }
        self.session.release();
        // A closed or unwritable stderr must not panic (in `Drop`, an unwind
        // would abort).
        let mut stderr = std::io::stderr().lock();
        let run_dir = self
            .run_dir
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let warnings =
            std::mem::take(&mut *self.warnings.lock().unwrap_or_else(PoisonError::into_inner));
        for line in &warnings.lines {
            let _ = writeln!(stderr, "{line}");
        }
        if warnings.not_kept > 0 {
            // The replay is bounded; the durable run log keeps every line.
            let log = run_dir.as_ref().map(|dir| {
                format!(
                    "; full log: {}",
                    dir.join(crate::logging::LOG_DIR)
                        .join(crate::logging::LOG_FILE_NAME)
                        .display()
                )
            });
            let _ = writeln!(
                stderr,
                "({} later warnings not shown{})",
                warnings.not_kept,
                log.as_deref().unwrap_or_default()
            );
        }
        if file_count(&self.screenshot_dir) > self.screenshots_before {
            let _ = writeln!(
                stderr,
                "Dashboard screenshots: {}",
                self.screenshot_dir.display()
            );
        }
        if let Some(run_dir) =
            run_dir.filter(|_| self.feed.is_interrupted() || self.feed.is_closed_incomplete())
        {
            let _ = writeln!(
                stderr,
                "{}",
                recovery_guidance(&run_dir, self.feed.close.is_closed())
            );
        }
    }
}

impl Drop for DashboardPresenter {
    fn drop(&mut self) {
        self.release();
    }
}

/// The recovery line printed as the dashboard releases, named for how the
/// suite ended: the resume command for an interrupted journal (`not
/// closed`), and the new-run guidance for a journal that `closed:
/// incomplete` — `eval resume` only re-assembles and re-reports a closed
/// journal, so it cannot continue the outstanding trials.
fn recovery_guidance(run_dir: &Path, was_closed: bool) -> String {
    if was_closed {
        format!(
            "[trials] closed: incomplete; {}",
            super::progress::closed_incomplete_guidance()
        )
    } else {
        format!(
            "[trials] not closed; {}",
            super::progress::resume_command(run_dir)
        )
    }
}

/// Dashboard keys: the first `ctrl+c` raises SIGINT for the signal owners
/// (group-directed, so whichever thread is unblocked takes it and children
/// see it as from a terminal); the second stops at once.
fn on_host_request(request: HostRequest) {
    match request {
        HostRequest::Cancel => {
            // What ctrl+c does in a cooked terminal: SIGINT to the whole
            // foreground process group, so helper children (`git fetch`,
            // the Docker CLI) see it too.
            let _ =
                nix::sys::signal::killpg(nix::unistd::getpgrp(), nix::sys::signal::Signal::SIGINT);
        }
        HostRequest::ForceQuit => stop_now(
            "aiperf: stopped by a second ctrl+c without finishing cleanup; \
             leftover containers are swept by the next run with this label",
        ),
        HostRequest::EnableLiveGpuTelemetry => {}
    }
}

/// Restore the terminal, say why, and exit as interrupted.
fn stop_now(message: &str) -> ! {
    crate::tui::terminal::restore_if_active();
    crate::logging::console::set_console_divert(None);
    // Exit even when stderr is gone (a hung-up terminal): a panic here would
    // kill the watcher and leave its signal streams swallowing signals.
    let _ = writeln!(std::io::stderr(), "{message}");
    std::process::exit(EXIT_INTERRUPTED);
}

/// Watch SIGINT, SIGTERM, and SIGHUP for the rest of the process. Signal
/// streams replace the default disposition, so the watcher keeps its
/// meaning: an owned signal reaches its owner (and shows Cancelling while the
/// screen is up); an unowned one ends the command. Returns once the streams
/// are registered, with the slot the session goes in; a registration failure
/// is a setup error, so the command falls back to progress lines rather than
/// take over the terminal without a signal owner.
fn watch_signals() -> std::io::Result<Arc<Mutex<Weak<DashboardSession>>>> {
    let slot: Arc<Mutex<Weak<DashboardSession>>> = Arc::new(Mutex::new(Weak::new()));
    let watched = Arc::clone(&slot);
    let (ready, registered) = std::sync::mpsc::channel::<std::io::Result<()>>();
    std::thread::Builder::new()
        .name("aiperf-eval-dashboard-signals".to_owned())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    let _ = ready.send(Err(error));
                    return;
                }
            };
            runtime.block_on(async move {
                use tokio::signal::unix::{SignalKind, signal};
                let streams = (|| {
                    Ok::<_, std::io::Error>((
                        signal(SignalKind::interrupt())?,
                        signal(SignalKind::terminate())?,
                        signal(SignalKind::hangup())?,
                    ))
                })();
                let (mut interrupt, mut terminate, mut hangup) = match streams {
                    Ok(streams) => {
                        let _ = ready.send(Ok(()));
                        streams
                    }
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                loop {
                    tokio::select! {
                        _ = interrupt.recv() => {}
                        _ = terminate.recv() => {}
                        _ = hangup.recv() => {}
                    }
                    if super::shutdown::is_shutdown_owned() {
                        let session = watched
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .upgrade();
                        if let Some(session) = session {
                            session.inbox().cancel_requested();
                        }
                    } else {
                        stop_now("aiperf: cancelled by operator shutdown signal");
                    }
                }
            });
        })?;
    registered
        .recv()
        .map_err(|_| std::io::Error::other("the signal watcher exited during setup"))??;
    Ok(slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_warnings_and_worse_are_kept_for_the_console_bounded() {
        let warnings = Mutex::new(Warnings::default());
        let record = |level: &str| LogRecord {
            timestamp: "12:00:00.000".into(),
            level: level.into(),
            message: "probe inconclusive".into(),
            filename: None,
            lineno: None,
        };
        keep_warning(&warnings, &record("INFO"));
        keep_warning(&warnings, &record("WARNING"));
        assert_eq!(warnings.lock().unwrap().lines.len(), 1);
        assert!(warnings.lock().unwrap().lines[0].contains("WARNING"));
        for _ in 0..300 {
            keep_warning(&warnings, &record("ERROR"));
        }
        let warnings = warnings.lock().unwrap();
        assert_eq!(warnings.lines.len(), MAX_REPLAYED_WARNINGS);
        assert_eq!(warnings.not_kept, 201);
    }

    #[test]
    fn recovery_guidance_matches_how_the_journal_ended() {
        // An interrupted journal resumes; the command is shell-quoted for
        // pasting.
        assert_eq!(
            recovery_guidance(Path::new("/tmp/it's here"), false),
            "[trials] not closed; use aiperf eval resume -- '/tmp/it'\\''s here'"
        );
        // A closed-incomplete journal is only re-reported by resume, so the
        // guidance is a new run and never names `eval resume`.
        assert_eq!(
            recovery_guidance(Path::new("/tmp/it's here"), true),
            "[trials] closed: incomplete; start a new run to retry it (resume only re-reports a closed job)"
        );
    }

    #[test]
    fn close_state_tracks_completeness_from_the_durable_event() {
        let state = CloseState::default();
        assert!(!state.is_closed());
        assert!(!state.is_closed_incomplete());
        state.observe(&EvalJournalEvent::Closed { complete: false });
        assert!(state.is_closed());
        assert!(state.is_closed_incomplete());
        // A pass reopens its journal; only the new generation's close counts.
        state.reopen();
        assert!(!state.is_closed());
        assert!(!state.is_closed_incomplete());
        state.observe(&EvalJournalEvent::Closed { complete: true });
        assert!(state.is_closed());
        assert!(!state.is_closed_incomplete());
    }

    #[test]
    fn every_preparation_transition_has_a_wire_step_except_the_post_close_report() {
        assert_eq!(
            wire_phase(ProgressPhase::Resolve),
            Some(EvalRunPrepPhaseV2::Resolve)
        );
        assert_eq!(
            wire_phase(ProgressPhase::Images),
            Some(EvalRunPrepPhaseV2::Images)
        );
        // The journal's close ends the suite's observation window, so the
        // report step is the presenter's own and is never a wire frame.
        assert_eq!(wire_phase(ProgressPhase::Report), None);
    }
}
