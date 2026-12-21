// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The parent side of the eval process boundary: spawn, acknowledge, fold,
//! collect.
//!
//! Foreground eval execution is split into a **surface parent** and an **engine child**. This
//! module is
//! the parent's half: it spawns the exact current executable with the private
//! `--execute-eval-v2` mode, writes the strict request, reads the child's stdout
//! as the bounded protocol stream, folds the child's frames into the existing
//! presenter, performs the parent's half of the `planned` → acknowledgement
//! exchange, and returns the child's typed terminal.
//!
//! # What this parent owns
//!
//! Presentation, the listener, the report/export/upload tail and the public exit
//! decision. It owns **no** acquisition, member binding, image preparation or
//! planning: those are the child's, which is the whole point of the split.
//!
//! # The handshake
//!
//! The parent must acknowledge or refuse on **every** admitted path, including
//! shutdown: a child left waiting at `planned` holds prepared ownership until
//! its own admission deadline expires, and the duplex deadlock the plan records
//! is exactly a parent that forgot one path.
//!
//! 1. `planned` is validated against the submitted intent: the invocation
//!    identity, the resolved route, the frozen plan digest and the root receipt.
//! 2. The parent opens the run location **from its own invocation-local binding
//!    table** — never a pathname the child named — without following links, and
//!    compares the held directory's identity with the receipt. A same-path
//!    replacement, even with byte-identical plan and journal bytes, cannot
//!    satisfy this exchange.
//! 3. Only then does it write exactly one `admitted` frame. Every other outcome
//!    — a mismatched receipt, a cancelled operator, an unreadable location —
//!    writes exactly one `refused` frame, which grants no authority whatever it
//!    echoes.
//!
//! # No in-process fallback
//!
//! If the spawn, the request write or the protocol admission fails, the run
//! fails. It never quietly executes in this process: the whole point of the
//! boundary is that the engine is somewhere else.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use aiperf_eval::capture::execution_projection::EvalRunPrivateValue;
use aiperf_eval::model::wire::eval_run::event::{
    EvalRunEventV2, MAX_EVAL_RUN_EVENT_FRAME_BYTES, decode_eval_run_event,
};
use aiperf_eval::model::wire::eval_run::request::{
    EVAL_RUN_REQUEST_PROTOCOL_VERSION, EvalRunAdmissionV2, EvalRunOperationV2, EvalRunPlannedV2,
    EvalRunPreparationCountersV2, EvalRunPreparationPhaseKindV2, EvalRunPreparationPhaseV2,
    EvalRunPreparationProgressV2, EvalRunRequestV2, EvalRunRootDispositionV2,
    EvalRunRootIdentityV2, EvalRunSessionStartedV2, decode_eval_run_planned,
    decode_eval_run_preparation_phase, decode_eval_run_preparation_progress,
    decode_eval_run_session_started,
};
// The route vocabulary is read only by the Unix custody arm's frozen-plan
// verification (`verify_frozen_plan`), whose non-Unix counterpart is the
// refusing stub; importing it unconditionally would leave it unused there.
#[cfg(unix)]
use aiperf_eval::model::wire::eval_run::request::EvalRunRouteV2;
use aiperf_eval::model::wire::eval_run::terminal::{EvalRunTerminalV2, decode_eval_run_terminal};

use super::presenter::EvalPresenter;
use super::progress::ProgressPhase;

/// How long the parent waits between checks of its own cancellation while the
/// child prepares. A blocked read would not observe an operator signal until the
/// child stopped producing frames, and the child's preparation can be minutes
/// long.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// How long the parent waits for the child to exit after its terminal frame.
///
/// A child that wrote its terminal and then refused to exit is a boundary fault,
/// not a run: the parent must not hold the terminal forever.
const REAP_TIMEOUT: Duration = Duration::from_secs(30);

/// One engine session's inputs, as the parent assembled them.
pub(super) struct EvalChildSession<'a> {
    /// The strict request that crosses on stdin.
    pub(super) request: &'a EvalRunRequestV2,
    /// The private values that never cross on the wire.
    pub(super) private: &'a [EvalRunPrivateValue],
    /// The exact run location the parent selected, from its own binding table.
    ///
    /// The child names this location only by the opaque `run_dir_ref`; the
    /// parent remembers what it selected, which is what makes the receipt
    /// comparison an independent check rather than an echo.
    pub(super) run_location: &'a Path,
    /// The presenter the child's frames are folded into.
    pub(super) presenter: &'a dyn EvalPresenter,
}

/// One engine session's result: the child's typed terminal, validated against
/// the child's real process disposition.
pub(super) struct EvalChildOutcome {
    /// The one terminal envelope the child wrote.
    pub(super) terminal: EvalRunTerminalV2,
    /// The parent's own custody handle on the run location it acknowledged.
    ///
    /// Retained for the command's duration rather than dropped at the end of
    /// admission: the parent's report tail reads the run by pathname, and
    /// holding the handle is what keeps the location it named from being
    /// released and reused underneath it. `None` when no plan was admitted (a
    /// refused or failed session), and always `None` on a platform whose held
    /// directory handle cannot be opened.
    pub(super) custody: Option<std::fs::File>,
}

/// One classified frame from the child's stdout.
enum Inbound {
    /// A session-family frame: preparation or `planned`.
    Session(SessionFrame),
    /// An `EvalRunEventV2` observation.
    Observation(Box<EvalRunEventV2>, String),
    /// The session's one terminal envelope.
    Terminal(Box<EvalRunTerminalV2>),
    /// A frame that is not a well-formed member of any family.
    Malformed(String),
}

/// The session family's frames.
enum SessionFrame {
    Started(Box<EvalRunSessionStartedV2>),
    Phase(Box<EvalRunPreparationPhaseV2>),
    Progress(Box<EvalRunPreparationProgressV2>),
    Planned(Box<EvalRunPlannedV2>),
}

/// Spawn the engine child for one session and drive it to its terminal.
///
/// # Errors
///
/// Fails when the child cannot be spawned, when the request cannot be written,
/// when the child's stream is malformed or ends before a terminal, when the
/// terminal disagrees with the child's process exit, and when the operator
/// cancels the session. A failed session never falls back to executing in this
/// process.
pub(super) fn drive_eval_child(session: EvalChildSession<'_>) -> anyhow::Result<EvalChildOutcome> {
    let mut child = spawn_child(session.request, session.private)?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (Some(mut stdin), Some(stdout)) = (stdin, stdout) else {
        let _ = child.kill();
        let _ = child.wait();
        anyhow::bail!("the eval engine child's stdio was not established");
    };
    let stderr_drain = stderr.map(spawn_stderr_drain);
    let frames = spawn_frame_reader(stdout)?;

    // The operator's own cancellation source: the first SIGINT/SIGTERM/SIGHUP
    // fires it, and the parent then refuses the acknowledgement (if the child is
    // still waiting) and forwards the signal so the child stops too.
    #[cfg(unix)]
    let cancellation = super::shutdown::cancel_flag_on_shutdown();
    #[cfg(not(unix))]
    let cancellation: Option<aiperf_core::clock::cancellation::RunCancellation> = None;

    let outcome = (|| -> anyhow::Result<(EvalRunTerminalV2, Option<std::fs::File>)> {
        write_request(&mut stdin, session.request)?;
        collect(
            &frames,
            &session,
            &mut stdin,
            cancellation.as_ref(),
            child.id(),
        )
    })();

    // Closing the control channel is what unblocks a child still waiting for an
    // acknowledgement the parent will not send: it reads EOF as a refusal
    // rather than holding prepared ownership until its own admission deadline.
    // A child that already wrote its terminal does not read stdin again, so the
    // success path is unaffected.
    drop(stdin);
    let reaped = reap(&mut child);
    if let Some(drain) = stderr_drain {
        drain.finish();
    }
    let (terminal, custody) = outcome?;
    let exit_code = reaped?;
    if exit_code != terminal.exit_code() {
        anyhow::bail!(
            "the eval engine child exited {exit_code} but its terminal claims {}",
            terminal.exit_code()
        );
    }
    // Nothing follows the terminal. The child has exited, so its stream is
    // complete; the reader thread is bounded by a short grace rather than
    // joined, because a descendant that outlives the child can hold the write
    // end open indefinitely. A frame still queued is a boundary fault, never an
    // observation to discard.
    let grace = std::time::Instant::now() + TRAILING_FRAME_GRACE;
    if let Ok(trailing) =
        frames.recv_timeout(grace.saturating_duration_since(std::time::Instant::now()))
    {
        anyhow::bail!("{}", trailing_frame_fault(&trailing));
    }
    // A direct runtime can report its generic interrupted terminal (130).
    // After validating the real child exit, retain the parent's actual signal
    // for the public status. Never mask a cleanup/integrity failure with it.
    if is_superseded_by_operator_shutdown(
        &terminal,
        cancellation
            .as_ref()
            .is_some_and(|flag| flag.is_cancelled()),
    ) {
        return Err(anyhow::Error::new(
            super::shutdown::OperatorShutdown::received(),
        ));
    }
    Ok(EvalChildOutcome { terminal, custody })
}

/// Whether the child's terminal is only its generic interrupted refusal, so
/// the parent's own shutdown (carrying the signal that actually fired) may
/// replace it.
///
/// Only an interrupted *failure* qualifies: it carries nothing but a message
/// the operator-shutdown disposition restates with the resume command. A
/// completed terminal that exits 130 — a retained verification pass or an
/// interrupted multi-trial result — carries output the parent must still
/// render, so it is never discarded for the signal's exit code.
fn is_superseded_by_operator_shutdown(terminal: &EvalRunTerminalV2, cancelled: bool) -> bool {
    use aiperf_eval::model::wire::eval_run::terminal::EvalRunFailureClassV2;
    cancelled
        && matches!(
            terminal,
            EvalRunTerminalV2::Failed(failed)
                if failed.exit_code == 130 && failed.class == EvalRunFailureClassV2::Interrupted
        )
}

/// How long the parent waits for a frame that would follow the terminal.
///
/// The child's own exit is the completeness signal, so this only covers the
/// reader thread's last steps; it is a grace period, not a completeness proof.
const TRAILING_FRAME_GRACE: Duration = Duration::from_millis(50);

/// The boundary fault for one frame that followed the session's terminal.
fn trailing_frame_fault(trailing: &Inbound) -> String {
    match trailing {
        Inbound::Session(_) => {
            "the eval engine child wrote a session frame after its terminal".to_owned()
        }
        Inbound::Observation(_, _) => {
            "the eval engine child wrote an observation after its terminal".to_owned()
        }
        Inbound::Terminal(_) => {
            "the eval engine child wrote a second terminal after its terminal".to_owned()
        }
        Inbound::Malformed(message) => {
            format!("the eval engine child's stream is malformed: {message}")
        }
    }
}

/// Spawn the exact current executable in the private eval execution mode.
///
/// Never a PATH-selected executable: the child is this build, so the parent and
/// the engine cannot disagree about what the eval semantics are. The child gets
/// its own process group and a parent-death signal, so a parent that dies does
/// not leave an orphaned engine holding prepared ownership.
fn spawn_child(
    request: &EvalRunRequestV2,
    private: &[EvalRunPrivateValue],
) -> anyhow::Result<Child> {
    let executable = std::env::current_exe().map_err(|error| {
        anyhow::anyhow!(
            "resolving the current aiperf executable for the eval engine child: {error}"
        )
    })?;
    let mut command = Command::new(executable);
    command
        .arg(crate::execute_mode::EXECUTE_EVAL_V2_FLAG)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // The child's argv carries no verbosity flags, so the parent's resolved
        // log directive travels in the environment it already uses. A generated
        // directive holds only level/target pairs; an operator-set `AIPERF_LOG`
        // is arbitrary filter text passed through unchanged by design.
        .env(crate::logging::LOG_ENV, crate::logging::current_directive());
    // No out-of-band argv: `--execute-eval-v2` admits exactly its own flag, and
    // the eval child's mode dispatch parses no live process metadata (the
    // owned-tree anchor is consumed by the benchmark direct modes only), so
    // appending one here would turn the child's argv back into a public command
    // line rather than an execution mode.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    aiperf_core::fsio::process::set_parent_death_signal(&mut command);
    // The private handoff is prepared last: the descriptor it inherits must not
    // be replaced by a later `pre_exec`, and the parent retains it across spawn.
    let _handoff = crate::eval::handoff::prepare_eval_private_handoff(&mut command, private)?;
    let child = command.spawn().map_err(|error| {
        anyhow::anyhow!(
            "starting the eval engine child (session {}): {error}",
            request.session_id
        )
    })?;
    Ok(child)
}

/// Write the strict request frame and its framing LF.
///
/// The parent keeps stdin open afterwards: it is the control channel the
/// acknowledgement travels on, and closing it before the handshake would present
/// the child with an EOF it must read as a refusal.
fn write_request(stdin: &mut impl Write, request: &EvalRunRequestV2) -> anyhow::Result<()> {
    let encoded = request
        .encode()
        .map_err(|error| anyhow::anyhow!("encoding the eval run request: {error}"))?;
    stdin
        .write_all(encoded.as_bytes())
        .and_then(|()| stdin.write_all(b"\n"))
        .and_then(|()| stdin.flush())
        .map_err(|error| {
            anyhow::anyhow!("writing the eval run request to the engine child: {error}")
        })
}

/// The parent's accounting for the child's session-frame ordinals.
///
/// The child allocates one ordinal per session frame and consumes one even when
/// a preparation frame is later coalesced away, so a gap is the only signal that
/// preparation coverage is incomplete: the parent records the gap rather than
/// folding a stream it cannot account for. A duplicate or regressing ordinal is
/// not a gap but a fault, because it makes the frame order ambiguous.
struct SessionOrdinals {
    /// The lowest ordinal the next session frame may name.
    next: u64,
}

impl SessionOrdinals {
    fn new() -> Self {
        Self { next: 0 }
    }

    /// Account for one session frame's ordinal.
    ///
    /// # Errors
    ///
    /// A boundary fault when the ordinal regresses or repeats.
    fn observe(&mut self, ordinal: u64) -> anyhow::Result<()> {
        if ordinal < self.next {
            anyhow::bail!(
                "the eval engine child's session ordinal {ordinal} does not advance past {}",
                self.next.saturating_sub(1)
            );
        }
        if ordinal > self.next {
            // Coalesced preparation frames are the documented loss. The gap is
            // reported rather than invented back into a transition the child
            // never observed.
            tracing::warn!(
                missing = ordinal - self.next,
                "the eval engine child's preparation coverage is incomplete"
            );
        }
        self.next = ordinal + 1;
        Ok(())
    }
}

/// The parent's accounting for the child's preparation phase occurrences.
///
/// `phase_revision` names an occurrence and strictly advances; `revision`
/// advances within the occurrence it names. A regression in either is a stream
/// the parent cannot fold, so it is refused rather than rendered as a rewind.
#[derive(Default)]
struct PreparationRevisions {
    /// The highest occurrence revision observed.
    phase: Option<u64>,
    /// The highest counter revision observed within that occurrence.
    revision: Option<u64>,
}

impl PreparationRevisions {
    /// Fold one `preparation_phase` entry.
    ///
    /// # Errors
    ///
    /// A boundary fault when the occurrence revision does not advance.
    fn phase(&mut self, phase_revision: u64) -> anyhow::Result<()> {
        if self.phase.is_some_and(|current| phase_revision <= current) {
            anyhow::bail!(
                "the eval engine child's preparation phase revision {phase_revision} does not \
                 advance past the observed occurrence"
            );
        }
        self.phase = Some(phase_revision);
        // A new occurrence owns its own counter scope.
        self.revision = None;
        Ok(())
    }

    /// Fold one `preparation_progress` counter revision.
    ///
    /// # Errors
    ///
    /// A boundary fault when the counters name an earlier occurrence or repeat a
    /// revision within the current one.
    fn progress(&mut self, phase_revision: u64, revision: u64) -> anyhow::Result<()> {
        if let Some(current) = self.phase
            && phase_revision < current
        {
            anyhow::bail!(
                "the eval engine child's preparation progress names occurrence {phase_revision}, \
                 behind the observed occurrence {current}"
            );
        }
        if self.phase != Some(phase_revision) {
            // The phase entry for this occurrence was coalesced away, so its
            // counters start a new scope rather than regressing the old one.
            self.phase = Some(phase_revision);
            self.revision = None;
        }
        if self.revision.is_some_and(|current| revision <= current) {
            anyhow::bail!(
                "the eval engine child's preparation revision {revision} does not advance within \
                 occurrence {phase_revision}"
            );
        }
        self.revision = Some(revision);
        Ok(())
    }
}

/// Require the advertised suite observation identity to be the frozen plan's own
/// derivation.
///
/// The child's wire identity for a journaled suite is `run-{plan_digest}`, and
/// the parent binds both of its wire consumers to it. An identity that does not
/// match the digest advertised in the same frame would bind the view to a run
/// the plan does not name. A route without suite observation advertises no
/// identity, and an absent one is not a mismatch.
fn verify_eval_run_id(planned: &EvalRunPlannedV2) -> Result<(), String> {
    let Some(digest) = planned.plan_digest.as_deref() else {
        return Ok(());
    };
    match planned.eval_run_id.as_deref() {
        None => Ok(()),
        Some(identity) if identity == format!("run-{digest}") => Ok(()),
        Some(identity) => Err(format!(
            "the advertised eval run identity {identity} is not the frozen plan's own derivation"
        )),
    }
}

/// Read the child's stdout until it produces a terminal or the stream ends.
///
/// Returns the terminal together with the parent's retained custody handle on
/// the run location it acknowledged, if any: the handle outlives this function
/// so the report tail that follows reads the root the parent admitted.
fn collect(
    frames: &Receiver<Inbound>,
    session: &EvalChildSession<'_>,
    stdin: &mut impl Write,
    cancellation: Option<&aiperf_core::clock::cancellation::RunCancellation>,
    pid: u32,
) -> anyhow::Result<(EvalRunTerminalV2, Option<std::fs::File>)> {
    let mut has_planned = false;
    let mut acknowledged = false;
    let mut ack_ordinal: u64 = 0;
    let mut custody: Option<std::fs::File> = None;
    let mut ordinals = SessionOrdinals::new();
    let mut revisions = PreparationRevisions::default();
    let mut observation_sequence: Option<u64> = None;
    let mut shutdown_forwarded = false;
    loop {
        if cancellation.is_some_and(aiperf_core::clock::cancellation::RunCancellation::is_cancelled)
        {
            // Forward the operator's shutdown to the child's own process
            // group at once: the child owns the signal handling for its
            // own engine, and a parent that only waited would leave a
            // running engine with nobody to stop it.
            if !shutdown_forwarded {
                forward_shutdown(pid, super::shutdown::OperatorShutdown::received().signal());
                shutdown_forwarded = true;
            }
            // Before the acknowledgement the child is still preparing
            // and is not waiting on the parent, so there is nothing to
            // refuse. After the acknowledgement the child is executing
            // and will return its own interrupted terminal, which the
            // parent must not abandon.
            if !acknowledged {
                // The same typed cancellation the in-process route
                // produced, so the parent's existing interrupted
                // disposition and resume guidance are unchanged.
                return Err(anyhow::Error::new(
                    super::shutdown::OperatorShutdown::received(),
                ));
            }
        }
        let inbound = match frames.recv_timeout(POLL_INTERVAL) {
            Ok(inbound) => inbound,
            Err(RecvTimeoutError::Timeout) => {
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                anyhow::bail!(
                    "the eval engine child's stream ended without a terminal frame; a missing \
                     terminal is a boundary fault, and EOF alone is not success"
                );
            }
        };
        match inbound {
            Inbound::Session(SessionFrame::Started(started)) => {
                validate_session_id(&started.session_id, session.request)?;
                if started.session_ordinal != 0 {
                    anyhow::bail!(
                        "the eval engine child's first frame claims ordinal {}, not 0",
                        started.session_ordinal
                    );
                }
                ordinals.observe(started.session_ordinal)?;
            }
            Inbound::Session(SessionFrame::Phase(phase)) => {
                validate_session_id(&phase.session_id, session.request)?;
                ordinals.observe(phase.session_ordinal)?;
                revisions.phase(phase.phase_revision)?;
                session.presenter.phase(preparation_phase(phase.phase));
            }
            Inbound::Session(SessionFrame::Progress(progress)) => {
                validate_session_id(&progress.session_id, session.request)?;
                ordinals.observe(progress.session_ordinal)?;
                revisions.progress(progress.phase_revision, progress.revision)?;
                fold_progress(session.presenter, &progress);
            }
            Inbound::Session(SessionFrame::Planned(frame)) => {
                if has_planned {
                    // A second `planned` would make the acknowledgement
                    // ambiguous, and an ambiguous acknowledgement authorizes
                    // nothing.
                    refuse(
                        stdin,
                        session,
                        &frame,
                        ack_ordinal,
                        "the session advertised a second planned frame",
                    )?;
                    anyhow::bail!("the eval engine child advertised a second planned frame");
                }
                let admission = admit(session, &frame, ack_ordinal, &mut ordinals);
                let (frame_out, is_admitted, held) = match admission {
                    Ok((admission, held)) => (admission, true, Some(held)),
                    Err(reason) => (refusal(session, &frame, ack_ordinal, &reason), false, None),
                };
                write_admission(stdin, &frame_out)?;
                acknowledged = true;
                ack_ordinal += 1;
                if !is_admitted {
                    anyhow::bail!(
                        "the eval engine child's admitted plan was refused by the parent: {}",
                        refusal_reason(&frame_out)
                    );
                }
                // The parent's custody handle is retained for the command's
                // duration, never dropped at the end of admission.
                custody = held;
                session.presenter.run_dir(session.run_location);
                // The engine created the run root, so the parent's own run log
                // can now be bound: the parent armed its sink before the root
                // existed and the engine reports the directory it actually
                // created through this typed hook. A no-op when no sink is
                // armed (resume and regrade bind their log directly).
                aiperf_eval::model::wire::log_target::notify_run_dir_created(session.run_location);
                has_planned = true;
            }
            Inbound::Observation(event, encoded) => {
                // The child's global observation sequence is the run's own
                // ordering: a frame that repeats or regresses it would fold two
                // observations into one position.
                let sequence = event.sequence();
                if observation_sequence.is_some_and(|current| sequence <= current) {
                    anyhow::bail!(
                        "the eval engine child's observation sequence {sequence} does not advance"
                    );
                }
                observation_sequence = Some(sequence);
                session.presenter.observe(&encoded, &event);
            }
            Inbound::Terminal(terminal) => {
                if terminal.session_id() != session.request.session_id {
                    anyhow::bail!("the eval engine child's terminal names another session");
                }
                if !acknowledged && matches!(&*terminal, EvalRunTerminalV2::Completed(_)) {
                    // A *completed* terminal for a plan the parent never
                    // acknowledged is a protocol fault: the child executed, or
                    // claims to have, without admission. A **failed** terminal
                    // is different: a route resolved before `planned` is
                    // exactly the shape of a refusal the child makes after
                    // acquisition (a single-trial route, a malformed recorded
                    // plan), and the contract says a failed terminal carries the
                    // route whenever resolution occurred.
                    anyhow::bail!(
                        "the eval engine child returned a completed terminal without an \
                         acknowledged plan"
                    );
                }
                return Ok((*terminal, custody));
            }
            Inbound::Malformed(message) => {
                anyhow::bail!("the eval engine child's stream is malformed: {message}");
            }
        }
    }
}

/// Reject a frame that echoes another invocation's identity.
fn validate_session_id(found: &str, request: &EvalRunRequestV2) -> anyhow::Result<()> {
    if found != request.session_id {
        anyhow::bail!("the eval engine child's frame names another session");
    }
    Ok(())
}

/// The presenter's step for one preparation phase.
const fn preparation_phase(phase: EvalRunPreparationPhaseKindV2) -> ProgressPhase {
    match phase {
        EvalRunPreparationPhaseKindV2::Resolve => ProgressPhase::Resolve,
        EvalRunPreparationPhaseKindV2::Sources => ProgressPhase::Sources,
        EvalRunPreparationPhaseKindV2::Preflight => ProgressPhase::Preflight,
        EvalRunPreparationPhaseKindV2::Images => ProgressPhase::Images,
        EvalRunPreparationPhaseKindV2::Eligibility => ProgressPhase::Eligibility,
    }
}

/// Fold one preparation counter revision into the presenter.
///
/// An unknown total stays absent rather than becoming a fabricated zero, and a
/// counter outside the source contract is not invented into another phase's
/// display.
fn fold_progress(presenter: &dyn EvalPresenter, progress: &EvalRunPreparationProgressV2) {
    let EvalRunPreparationCountersV2::Sources { completed, total } = progress.counters else {
        return;
    };
    let Some(total) = total else {
        return;
    };
    let Some(observer) = presenter.sources() else {
        return;
    };
    let (Ok(completed), Ok(total)) = (usize::try_from(completed), usize::try_from(total)) else {
        return;
    };
    observer.progressed(completed, total);
}

/// Validate the advertised plan and produce the parent's admitted frame.
///
/// Every part of the binding is checked, the root receipt is checked against the
/// parent's **own** open of the location it selected, and the frozen plan is read
/// beneath that same held handle and digested: a receipt that agrees on the
/// reference but not on the held directory's identity, or a digest that does not
/// match the bytes the child persisted, is the substitution the fence exists to
/// catch.
///
/// The held handle is returned with the frame so the caller retains the parent's
/// own custody for the command's duration.
fn admit(
    session: &EvalChildSession<'_>,
    planned: &EvalRunPlannedV2,
    ack_ordinal: u64,
    ordinals: &mut SessionOrdinals,
) -> Result<(EvalRunAdmissionV2, std::fs::File), String> {
    validate_session_id(&planned.session_id, session.request).map_err(|error| error.to_string())?;
    if planned.protocol_version != EVAL_RUN_REQUEST_PROTOCOL_VERSION {
        return Err("the advertised plan declares another protocol version".to_owned());
    }
    // The planned frame is a member of this session's own stream, so its ordinal
    // must advance and its suite identity must be the frozen plan's derivation
    // before any part of the binding is answered.
    ordinals.observe(planned.session_ordinal).map_err(|error| {
        format!("the advertised plan is not a well-formed member of this session: {error:#}")
    })?;
    verify_eval_run_id(planned)?;
    let Some(digest) = planned.plan_digest.clone() else {
        return Err("the advertised plan carries no frozen plan digest".to_owned());
    };
    let requested = session
        .request
        .run_dir_ref
        .as_ref()
        .ok_or_else(|| "the request declares no run-root reference".to_owned())?;
    if &planned.root_receipt.run_dir_ref != requested {
        return Err("the advertised root receipt names another run-root reference".to_owned());
    }
    if planned.root_receipt.disposition != expected_disposition(session.request.intent.operation())
    {
        return Err(
            "the advertised root disposition does not match the submitted operation".to_owned(),
        );
    }
    // The parent's own custody: it opens the location it selected, without
    // following links, and compares the held directory's identity with the
    // receipt. The location is never taken from the child's stream.
    let held = open_run_location(session.run_location)
        .map_err(|error| format!("the parent could not open the run location: {error}"))?;
    let observed = identity_of(&held).map_err(|error| {
        format!("the parent could not read the run location's identity: {error}")
    })?;
    if observed != planned.root_receipt.identity {
        return Err("the run location's identity does not match the advertised receipt".to_owned());
    }
    // The frozen plan beneath that same held handle, digested with the route's
    // own rule: the advertised digest is admitted only when the bytes the parent
    // reads under its held identity produce it. An unvalidated digest would let
    // a child advertise one identity while persisting another, and the parent
    // would then bind its report tail to a run the child never wrote.
    verify_frozen_plan(&held, planned, &digest)?;
    Ok((
        EvalRunAdmissionV2::Admitted {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: session.request.session_id.clone(),
            session_ordinal: ack_ordinal,
            planned_ordinal: planned.session_ordinal,
            route: planned.route,
            plan_digest: digest,
            root_receipt: planned.root_receipt.clone(),
        },
        held,
    ))
}

/// Check the frozen plan beneath the parent's custody handle against the
/// advertised digest.
///
/// The bytes are read descriptor-relatively, never by reopening
/// `run_dir/plan.json`, so the check is on the root the parent actually holds.
/// The digest rule is the route's own: a journaled suite digests its strictly
/// validated plan document, and a retained package-terminal plan's identity is
/// the artifact digest of its exact recorded bytes — exactly as the child
/// derives either.
///
/// # Errors
///
/// A redaction-safe reason when the plan cannot be read, is not the plan its
/// route requires, or does not digest to the advertised value.
#[cfg(unix)]
fn verify_frozen_plan(
    held: &std::fs::File,
    planned: &EvalRunPlannedV2,
    digest: &str,
) -> Result<(), String> {
    let bytes = aiperf_eval::runs::scheduler::read_plan_bytes_beneath(held).map_err(|error| {
        format!("the parent could not read the frozen plan beneath its custody handle: {error}")
    })?;
    let derived = match planned.route {
        EvalRunRouteV2::Scheduled => aiperf_eval::runs::scheduler::eval_run_plan_digest(&bytes)
            .map_err(|error| {
                format!(
                    "the frozen plan beneath the parent's custody handle is not a valid eval run \
                     plan: {error}"
                )
            })?,
        EvalRunRouteV2::RetainedTerminal => {
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(&bytes)
                .as_str()
                .to_owned()
        }
        // No executable route advertises a single-trial plan, so a plan that
        // claims one cannot be admitted on a digest this parent cannot derive.
        EvalRunRouteV2::SingleTrial => {
            return Err("no executable plan is advertised on the single-trial route".to_owned());
        }
    };
    if derived != digest {
        return Err(
            "the frozen plan beneath the parent's custody handle does not match the advertised \
             digest"
                .to_owned(),
        );
    }
    Ok(())
}

/// A platform whose held directory handle cannot be read cannot verify the plan
/// beneath it, so the plan is refused rather than admitted on a pathname lookup.
///
/// Unreachable in practice — [`identity_of`] refuses the same platform one step
/// earlier — but total rather than silently unenforced.
#[cfg(not(unix))]
fn verify_frozen_plan(
    _held: &std::fs::File,
    _planned: &EvalRunPlannedV2,
    _digest: &str,
) -> Result<(), String> {
    Err("this platform cannot read the frozen plan beneath a held directory handle".to_owned())
}

/// The parent's refusal of one advertised plan.
fn refusal(
    session: &EvalChildSession<'_>,
    planned: &EvalRunPlannedV2,
    ack_ordinal: u64,
    reason: &str,
) -> EvalRunAdmissionV2 {
    EvalRunAdmissionV2::Refused {
        protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
        session_id: session.request.session_id.clone(),
        session_ordinal: ack_ordinal,
        planned_ordinal: planned.session_ordinal,
        route: planned.route,
        plan_digest: planned.plan_digest.clone(),
        root_receipt: Some(planned.root_receipt.clone()),
        reason: aiperf_core::model::exchange::redact::redact_diagnostic(reason),
    }
}

/// Write one refusal for a plan the parent cannot answer with an admission.
fn refuse(
    stdin: &mut impl Write,
    session: &EvalChildSession<'_>,
    planned: &EvalRunPlannedV2,
    ack_ordinal: u64,
    reason: &str,
) -> anyhow::Result<()> {
    write_admission(stdin, &refusal(session, planned, ack_ordinal, reason))
}

/// Write exactly one acknowledgement frame and its framing LF.
fn write_admission(stdin: &mut impl Write, admission: &EvalRunAdmissionV2) -> anyhow::Result<()> {
    let encoded = admission
        .encode()
        .map_err(|error| anyhow::anyhow!("encoding the eval admission frame: {error}"))?;
    stdin
        .write_all(encoded.as_bytes())
        .and_then(|()| stdin.write_all(b"\n"))
        .and_then(|()| stdin.flush())
        .map_err(|error| {
            anyhow::anyhow!("writing the eval admission frame to the engine child: {error}")
        })
}

/// The refusal's own reason, for the parent's diagnostic.
fn refusal_reason(admission: &EvalRunAdmissionV2) -> String {
    match admission {
        EvalRunAdmissionV2::Refused { reason, .. } => reason.clone(),
        EvalRunAdmissionV2::Admitted { .. } => "admitted".to_owned(),
    }
}

/// Open the run location the parent selected, without following links.
///
/// The parent must hold its own handle on the exact directory it named, which is
/// what makes the receipt comparison an independent check: a pathname that was
/// replaced between the child's admission and this open is a different inode.
fn open_run_location(location: &Path) -> std::io::Result<std::fs::File> {
    let absolute = std::path::absolute(location)?;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY);
    }
    options.open(&absolute)
}

/// The held directory's stable identity, in the wire's own vocabulary.
#[cfg(unix)]
fn identity_of(held: &std::fs::File) -> std::io::Result<EvalRunRootIdentityV2> {
    use std::os::unix::fs::MetadataExt;
    let metadata = held.metadata()?;
    Ok(EvalRunRootIdentityV2::Unix {
        device: metadata.dev(),
        inode: metadata.ino(),
    })
}

/// A platform whose held-handle identity is not expressible here cannot compare
/// a receipt, so the parent refuses rather than admitting on a weaker check.
#[cfg(not(unix))]
fn identity_of(_held: &std::fs::File) -> std::io::Result<EvalRunRootIdentityV2> {
    Err(std::io::Error::other(
        "this platform cannot read a held directory handle's identity",
    ))
}

/// The disposition the receipt must name for the operation the parent
/// submitted: a fresh run publishes a new root, a retained operation reuses the
/// one it already holds.
const fn expected_disposition(operation: EvalRunOperationV2) -> EvalRunRootDispositionV2 {
    match operation {
        EvalRunOperationV2::Run => EvalRunRootDispositionV2::Fresh,
        EvalRunOperationV2::Resume | EvalRunOperationV2::Regrade => {
            EvalRunRootDispositionV2::Retained
        }
    }
}

/// Reap the child, bounded so a child that refuses to exit cannot hold the run.
fn reap(child: &mut Child) -> anyhow::Result<i32> {
    let deadline = std::time::Instant::now() + REAP_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status.code().unwrap_or(2)),
            Ok(None) => {}
            Err(error) => {
                return Err(anyhow::anyhow!(
                    "waiting for the eval engine child: {error}"
                ));
            }
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!(
                "the eval engine child did not exit within {} seconds of its terminal frame",
                REAP_TIMEOUT.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Forward the operator's shutdown to the engine child's own process group.
///
/// The child was spawned into its own process group, so the group id is its pid
/// and the signal reaches every worker it started. On a platform with no
/// process-group signal delivery this is a no-op: the child's own cancellation
/// owner and the parent-death signal remain that platform's shutdown path.
#[cfg_attr(not(unix), allow(unused_variables))]
fn forward_shutdown(pid: u32, signal: i32) {
    #[cfg(unix)]
    // SAFETY: `kill` takes no pointers, and the group id is this child's own pid
    // because it was spawned into a new process group.
    unsafe {
        libc::kill(-(pid as i32), signal);
    }
}

/// Read the child's stdout as bounded, LF-terminated protocol frames.
///
/// One reader thread keeps the main thread free to observe cancellation and to
/// write the acknowledgement, which is what makes the exchange duplex.
///
/// # Errors
///
/// Fails when the reader thread cannot be created: a session whose stream
/// nobody reads would deadlock the child on its own pipe.
fn spawn_frame_reader(stdout: std::process::ChildStdout) -> anyhow::Result<Receiver<Inbound>> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("eval-parent-frames".to_owned())
        .spawn(move || read_frames(stdout, &sender))
        .map_err(|error| anyhow::anyhow!("starting the eval parent frame reader: {error}"))?;
    Ok(receiver)
}

/// The reader thread's body: one frame per LF, classified and forwarded.
fn read_frames(mut stdout: impl Read, sender: &std::sync::mpsc::Sender<Inbound>) {
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 8 * 1024];
    let mut saw_terminal = false;
    loop {
        let read = match stdout.read(&mut chunk) {
            Ok(0) => return,
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        buffer.extend_from_slice(&chunk[..read]);
        while let Some(newline) = buffer.iter().position(|byte| *byte == b'\n') {
            let frame: Vec<u8> = buffer.drain(..=newline).collect();
            let payload = &frame[..frame.len() - 1];
            // Nothing follows the terminal: a frame after it is a boundary fault
            // rather than a fact to fold, whatever family it claims.
            let inbound = if saw_terminal {
                Inbound::Malformed("a frame follows the session's terminal".to_owned())
            } else {
                classify(payload)
            };
            if matches!(inbound, Inbound::Terminal(_)) {
                saw_terminal = true;
            }
            if sender.send(inbound).is_err() {
                return;
            }
        }
        if buffer.len() + 1 > MAX_EVAL_RUN_EVENT_FRAME_BYTES {
            // The bound counts the frame's terminating LF, exactly as the
            // encoder reserves it and the contract's own reader counts it: a
            // partial frame that could not fit its newline is over the bound,
            // not a frame waiting for one more byte.
            let _ = sender.send(Inbound::Malformed(format!(
                "a frame exceeds its {MAX_EVAL_RUN_EVENT_FRAME_BYTES}-byte bound"
            )));
            return;
        }
    }
}

/// Classify one frame by its `event` discriminator.
///
/// The families are closed and disjoint, so a frame that decodes as none of them
/// is a boundary fault rather than a fact to guess at.
fn classify(payload: &[u8]) -> Inbound {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(payload) else {
        return Inbound::Malformed("a frame is not JSON".to_owned());
    };
    let Some(event) = value.get("event").and_then(serde_json::Value::as_str) else {
        return Inbound::Malformed("a frame carries no event discriminator".to_owned());
    };
    match event {
        "session_started" => decode_eval_run_session_started(payload)
            .map(|frame| Inbound::Session(SessionFrame::Started(Box::new(frame))))
            .unwrap_or_else(malformed),
        "preparation_phase" => decode_eval_run_preparation_phase(payload)
            .map(|frame| Inbound::Session(SessionFrame::Phase(Box::new(frame))))
            .unwrap_or_else(malformed),
        "preparation_progress" => decode_eval_run_preparation_progress(payload)
            .map(|frame| Inbound::Session(SessionFrame::Progress(Box::new(frame))))
            .unwrap_or_else(malformed),
        "planned" => decode_eval_run_planned(payload)
            .map(|frame| Inbound::Session(SessionFrame::Planned(Box::new(frame))))
            .unwrap_or_else(malformed),
        "completed" | "failed" => decode_eval_run_terminal(payload)
            .map(|terminal| Inbound::Terminal(Box::new(terminal)))
            .unwrap_or_else(malformed),
        _ => decode_eval_run_event(payload)
            .map(|event| {
                Inbound::Observation(
                    Box::new(event),
                    String::from_utf8_lossy(payload).into_owned(),
                )
            })
            .unwrap_or_else(malformed),
    }
}

/// A frame the reader could not decode into its declared family.
fn malformed(error: impl std::fmt::Display) -> Inbound {
    Inbound::Malformed(error.to_string())
}

/// Drain the child's stderr to the console: the full-screen view's log pane when
/// one owns the terminal, otherwise this process's stderr.
///
/// Stderr is diagnostics and is never parsed as state; it is drained
/// concurrently so a child that writes more than a pipe buffer cannot block on
/// its own logging.
struct StderrDrain {
    is_stopping: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl StderrDrain {
    /// Stop the drain and join it.
    fn finish(self) {
        self.is_stopping.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread {
            let _ = thread.join();
        }
    }
}

/// Start the child's stderr drain.
///
/// The bytes are framed into whole records before they reach the console: a
/// full-screen view (the eval dashboard) owns the terminal, and its log pane
/// decodes and parses each buffer it is handed, so a record split between reads
/// must be reassembled first.
fn spawn_stderr_drain(mut stderr: std::process::ChildStderr) -> StderrDrain {
    let is_stopping = Arc::new(AtomicBool::new(false));
    let thread = {
        let is_stopping = Arc::clone(&is_stopping);
        std::thread::Builder::new()
            .name("eval-parent-stderr".to_owned())
            .spawn(move || {
                let mut chunk = [0_u8; 8 * 1024];
                let mut framer = crate::logging::console::ConsoleFramer::default();
                loop {
                    match stderr.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(read) => {
                            if framer.extend(&chunk[..read]).is_err() {
                                return;
                            }
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                    if is_stopping.load(Ordering::SeqCst) {
                        break;
                    }
                }
                // The stream ended (or the drain is stopping): a record without
                // its newline is still a record.
                let _ = framer.finish();
            })
            .ok()
    };
    StderrDrain {
        is_stopping,
        thread,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The receipt comparison needs a real held-handle identity, which only the
    /// Unix arm can read; the rest of this module is platform-independent.
    #[cfg(unix)]
    mod receipt_identity {
        use super::*;
        use aiperf_eval::model::wire::eval_run::request::{
            EvalRunAgentKindV2, EvalRunAgentV2, EvalRunAuthoredSourceV2, EvalRunCapabilityMapV2,
            EvalRunDatasetV2, EvalRunExecutionFieldsV2, EvalRunFreshIntentV2, EvalRunIntentV2,
            EvalRunLimitsV2, EvalRunPresentationV2, EvalRunPresenterMetadataV2,
            EvalRunRootReceiptV2, EvalRunRouteV2, EvalRunSchemaV2, EvalRunSessionKindV2,
            EvalRunTokenV2, EvalRunUiV2, EvalRunVerifierV2,
        };
        use aiperf_eval::runs::scheduler::progress::EvalRunProgress;
        use std::sync::Arc;

        /// A presenter that renders nothing: the driver's fold is not what these
        /// cases are about.
        struct NullPresenter;

        impl EvalPresenter for NullPresenter {
            fn progress(&self) -> Option<Arc<dyn EvalRunProgress>> {
                None
            }

            fn run_dir(&self, _run_dir: &Path) {}

            fn phase(&self, _phase: ProgressPhase) {}
        }

        /// The request one fresh session submits, with its own run-root
        /// reference.
        fn request(run_dir_ref: EvalRunTokenV2) -> EvalRunRequestV2 {
            EvalRunRequestV2 {
                protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
                session_id: "session-parent".to_owned(),
                intent: EvalRunIntentV2::Run(EvalRunFreshIntentV2 {
                    source: EvalRunAuthoredSourceV2::Document,
                    execution: EvalRunExecutionFieldsV2 {
                        schema: EvalRunSchemaV2::V1,
                        dataset: EvalRunDatasetV2::Instruction,
                        endpoint_profiles: std::collections::BTreeMap::new(),
                        agent: EvalRunAgentV2 {
                            env: Vec::new(),
                            kind: EvalRunAgentKindV2::Native,
                            preset: None,
                            limits: EvalRunLimitsV2::default(),
                            sampling: None,
                            delegation: None,
                            provider: None,
                            has_version: false,
                        },
                        verifier: EvalRunVerifierV2::default(),
                        sandbox: None,
                        run: None,
                        capture: None,
                    },
                    task_environment: Vec::new(),
                    private_inputs: Vec::new(),
                }),
                run_dir_ref: Some(run_dir_ref),
                base_ref: Some(EvalRunTokenV2::new("base").unwrap()),
                presentation: EvalRunPresentationV2 {
                    ui: EvalRunUiV2::None,
                    is_explicit: false,
                },
                web: false,
            }
        }

        /// The advertised plan for one receipt and one frozen digest.
        fn planned(receipt: EvalRunRootReceiptV2, digest: String) -> EvalRunPlannedV2 {
            EvalRunPlannedV2 {
                protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
                event: EvalRunSessionKindV2::Planned,
                session_id: "session-parent".to_owned(),
                session_ordinal: 3,
                route: EvalRunRouteV2::Scheduled,
                eval_run_id: Some(format!("run-{digest}")),
                plan_digest: Some(digest),
                presenter: EvalRunPresenterMetadataV2::default(),
                capabilities: EvalRunCapabilityMapV2::default(),
                root_receipt: receipt,
            }
        }

        /// Write a minimal valid suite plan beneath `location` and return the
        /// digest the child would advertise for it.
        ///
        /// The parent reads this document through its own custody handle, so the
        /// fixture must be a plan the owning strict reader accepts.
        fn write_suite_plan(location: &Path) -> String {
            use aiperf_eval::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask};
            let config = serde_json::from_value(serde_json::json!({
                "schema": "aiperf.eval/1",
                "dataset": { "kind": "harbor", "lock": "/unused/lock.json", "max_source_bytes": 1048576, "max_source_entries": 100, "tasks": ["a"] },
                "endpoint_profiles": { "p": { "urls": ["http://127.0.0.1:9/v1"], "model": "fixture", "streaming": true } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 8, "wall_time_seconds": 600.0 }, "sampling": { "temperature": 0.0, "max_output_tokens": 64 } },
                "sandbox": { "verifier_egress": "none" }, "run": {}
            }))
            .unwrap();
            let plan = EvalRunPlanDocument {
                schema: "aiperf.eval/1".into(),
                kind: "scheduled".into(),
                config,
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                tasks: vec![PlannedTask {
                    name: "a".into(),
                    ordinal: 0,
                    harbor_sha256: "3".repeat(64),
                    source_digest: "4".repeat(64),
                    normalized_package_digest: "5".repeat(64),
                }],
                agent_definition_digest: "6".repeat(64),
                aiperf: "fixture".into(),
                image_ledger_sha256: None,
                verifier_version: None,
                comparability_key: "7".repeat(64),
                token_source: None,
                timing_comparability_key: None,
                environment: None,
                report_hash_key: "8".repeat(64),
                eligibility_task_timing: None,
                eligibility_program_timing: None,
            };
            let digest = plan.digest().unwrap();
            std::fs::write(
                location.join("plan.json"),
                serde_json::to_vec(&plan).unwrap(),
            )
            .unwrap();
            digest
        }

        /// The receipt the child would produce for `location`.
        fn receipt(
            run_dir_ref: &EvalRunTokenV2,
            location: &Path,
            disposition: EvalRunRootDispositionV2,
        ) -> EvalRunRootReceiptV2 {
            let held = open_run_location(location).unwrap();
            EvalRunRootReceiptV2 {
                run_dir_ref: run_dir_ref.clone(),
                disposition,
                identity: identity_of(&held).unwrap(),
            }
        }

        #[test]
        fn a_receipt_matching_the_parents_own_open_admits_the_plan() {
            let directory = tempfile::tempdir().unwrap();
            let run_dir_ref = EvalRunTokenV2::new("run-dir").unwrap();
            let digest = write_suite_plan(directory.path());
            let request = request(run_dir_ref.clone());
            let planned = planned(
                receipt(
                    &run_dir_ref,
                    directory.path(),
                    EvalRunRootDispositionV2::Fresh,
                ),
                digest,
            );
            let presenter = NullPresenter;
            let session = EvalChildSession {
                request: &request,
                private: &[],
                run_location: directory.path(),
                presenter: &presenter,
            };
            let (admission, held) = admit(&session, &planned, 0, &mut SessionOrdinals::new())
                .expect("a matching receipt admits");
            // The parent's own custody handle is what it verified the plan
            // beneath, and it is retained rather than dropped at the end of
            // admission.
            assert_eq!(
                identity_of(&held).unwrap(),
                planned.root_receipt.identity,
                "the retained handle is the root the parent acknowledged"
            );
            let EvalRunAdmissionV2::Admitted {
                planned_ordinal,
                plan_digest,
                ..
            } = &admission
            else {
                panic!("the parent must admit a matching plan");
            };
            assert_eq!(*planned_ordinal, planned.session_ordinal);
            assert_eq!(plan_digest, planned.plan_digest.as_ref().unwrap());
            // The child's own comparison is what actually authorizes execution, so
            // the frame the parent wrote must satisfy it.
            admission
                .authorizes(&planned)
                .expect("the parent's own acknowledgement authorizes the plan it answers");
        }

        /// A digest that does not match the plan the parent reads beneath its own
        /// custody handle is refused: the advertised identity is checked against
        /// the bytes, never taken on the child's word.
        #[test]
        fn a_digest_that_does_not_match_the_frozen_plan_is_refused() {
            let directory = tempfile::tempdir().unwrap();
            let run_dir_ref = EvalRunTokenV2::new("run-dir").unwrap();
            write_suite_plan(directory.path());
            let request = request(run_dir_ref.clone());
            let planned = planned(
                receipt(
                    &run_dir_ref,
                    directory.path(),
                    EvalRunRootDispositionV2::Fresh,
                ),
                "d".repeat(64),
            );
            let presenter = NullPresenter;
            let session = EvalChildSession {
                request: &request,
                private: &[],
                run_location: directory.path(),
                presenter: &presenter,
            };
            let refusal = admit(&session, &planned, 0, &mut SessionOrdinals::new())
                .expect_err("a digest the plan does not produce is refused");
            assert!(refusal.contains("digest"), "{refusal}");
        }

        /// A receipt whose held-handle identity is not the one the parent
        /// observes is refused: the substitution the fence exists to catch is
        /// not admitted on the reference alone.
        ///
        /// The identity is shifted by one rather than produced by replacing the
        /// directory, because a filesystem may hand the replacement the same
        /// inode — the fence must refuse a *different* identity, and this makes
        /// the difference deterministic.
        #[test]
        fn a_receipt_for_another_root_is_refused() {
            let directory = tempfile::tempdir().unwrap();
            let run_dir_ref = EvalRunTokenV2::new("run-dir").unwrap();
            let request = request(run_dir_ref.clone());
            let mut planned = planned(
                receipt(
                    &run_dir_ref,
                    directory.path(),
                    EvalRunRootDispositionV2::Fresh,
                ),
                "d".repeat(64),
            );
            planned.root_receipt.identity = match planned.root_receipt.identity {
                EvalRunRootIdentityV2::Unix { device, inode } => EvalRunRootIdentityV2::Unix {
                    device,
                    inode: inode.wrapping_add(1),
                },
                EvalRunRootIdentityV2::Windows { volume_serial, .. } => {
                    EvalRunRootIdentityV2::Windows {
                        volume_serial,
                        file_id: format!("{:032x}", 1),
                    }
                }
            };
            let presenter = NullPresenter;
            let session = EvalChildSession {
                request: &request,
                private: &[],
                run_location: directory.path(),
                presenter: &presenter,
            };
            let refusal = admit(&session, &planned, 0, &mut SessionOrdinals::new())
                .expect_err("another root is refused");
            assert!(refusal.contains("identity"), "{refusal}");
        }

        #[test]
        fn a_receipt_for_another_reference_or_disposition_is_refused() {
            let directory = tempfile::tempdir().unwrap();
            let run_dir_ref = EvalRunTokenV2::new("run-dir").unwrap();
            let other = EvalRunTokenV2::new("other-dir").unwrap();
            let request = request(run_dir_ref.clone());
            let presenter = NullPresenter;
            let session = EvalChildSession {
                request: &request,
                private: &[],
                run_location: directory.path(),
                presenter: &presenter,
            };
            let foreign = planned(
                receipt(&other, directory.path(), EvalRunRootDispositionV2::Fresh),
                "d".repeat(64),
            );
            assert!(
                admit(&session, &foreign, 0, &mut SessionOrdinals::new())
                    .expect_err("another reference is refused")
                    .contains("reference")
            );
            let retained = planned(
                receipt(
                    &run_dir_ref,
                    directory.path(),
                    EvalRunRootDispositionV2::Retained,
                ),
                "d".repeat(64),
            );
            assert!(
                admit(&session, &retained, 0, &mut SessionOrdinals::new())
                    .expect_err("a fresh operation cannot be answered as retained")
                    .contains("disposition")
            );
        }

        #[test]
        fn a_plan_without_a_digest_is_refused_rather_than_admitted() {
            let directory = tempfile::tempdir().unwrap();
            let run_dir_ref = EvalRunTokenV2::new("run-dir").unwrap();
            let request = request(run_dir_ref.clone());
            let mut planned = planned(
                receipt(
                    &run_dir_ref,
                    directory.path(),
                    EvalRunRootDispositionV2::Fresh,
                ),
                "d".repeat(64),
            );
            planned.plan_digest = None;
            let presenter = NullPresenter;
            let session = EvalChildSession {
                request: &request,
                private: &[],
                run_location: directory.path(),
                presenter: &presenter,
            };
            assert!(
                admit(&session, &planned, 0, &mut SessionOrdinals::new())
                    .expect_err("an absent digest authorizes nothing")
                    .contains("digest")
            );
        }
    }

    #[test]
    fn a_phase_maps_onto_the_presenters_own_vocabulary() {
        assert!(matches!(
            preparation_phase(EvalRunPreparationPhaseKindV2::Preflight),
            ProgressPhase::Preflight
        ));
        assert!(matches!(
            preparation_phase(EvalRunPreparationPhaseKindV2::Eligibility),
            ProgressPhase::Eligibility
        ));
    }

    /// The parent's reader and the contract's encoder agree on one LF-inclusive
    /// bound: a frame of exactly 1 MiB including its newline is delivered, and
    /// one byte over is a boundary fault rather than a frame still arriving.
    #[test]
    fn the_parent_reader_counts_the_framing_newline_like_the_encoder() {
        let limit = MAX_EVAL_RUN_EVENT_FRAME_BYTES;
        let over_bound = |stream: Vec<u8>| {
            let (sender, receiver) = std::sync::mpsc::channel();
            read_frames(std::io::Cursor::new(stream), &sender);
            drop(sender);
            let frames: Vec<Inbound> = receiver.iter().collect();
            assert_eq!(frames.len(), 1, "one classification per stream");
            match frames.into_iter().next().unwrap() {
                Inbound::Malformed(message) => message,
                _ => panic!("a non-JSON frame is malformed"),
            }
        };
        // `limit - 1` bytes of payload plus the framing LF is exactly the bound,
        // so the reader delivers the frame and the decoder — not the reader —
        // is what refuses it as non-JSON.
        let mut at_bound = vec![b' '; limit - 1];
        at_bound.push(b'\n');
        let message = over_bound(at_bound);
        assert!(
            !message.contains("exceeds its"),
            "a frame at the bound is not over it: {message}"
        );
        // One byte over: the reader refuses before the newline ever arrives.
        let mut over = vec![b' '; limit];
        over.push(b'\n');
        let message = over_bound(over);
        assert!(
            message.contains("exceeds its"),
            "one byte over the bound is refused: {message}"
        );
    }

    #[test]
    fn a_frame_without_an_event_discriminator_is_a_boundary_fault() {
        assert!(matches!(
            classify(b"{\"session_id\":\"s\"}"),
            Inbound::Malformed(_)
        ));
        assert!(matches!(classify(b"not json"), Inbound::Malformed(_)));
        // A closed-family member that does not decode into its declared shape
        // is a fault, never a guessed fact.
        assert!(matches!(
            classify(b"{\"event\":\"planned\"}"),
            Inbound::Malformed(_)
        ));
    }

    #[test]
    fn an_unknown_event_discriminator_is_not_admitted_as_an_observation() {
        assert!(matches!(
            classify(b"{\"event\":\"not_a_kind\"}"),
            Inbound::Malformed(_)
        ));
    }

    #[test]
    fn the_expected_disposition_follows_the_operation() {
        assert_eq!(
            expected_disposition(EvalRunOperationV2::Run),
            EvalRunRootDispositionV2::Fresh
        );
        assert_eq!(
            expected_disposition(EvalRunOperationV2::Resume),
            EvalRunRootDispositionV2::Retained
        );
        assert_eq!(
            expected_disposition(EvalRunOperationV2::Regrade),
            EvalRunRootDispositionV2::Retained
        );
    }

    /// A late cancel replaces only the child's generic interrupted refusal with
    /// the parent's signal-preserving shutdown; a completed 130 terminal keeps
    /// its retained output.
    #[test]
    fn late_cancel_keeps_a_completed_interrupted_terminal() {
        use aiperf_eval::model::wire::eval_run::terminal::{
            EvalRunCompletionKindV2, EvalRunFailureClassV2, EvalRunFailureStageV2,
            EvalRunTerminalCompletedV2, EvalRunTerminalFailureV2, EvalRunTerminalKindV2,
            EvalRunTerminalSummaryV2,
        };
        let failed = |class| {
            EvalRunTerminalV2::Failed(EvalRunTerminalFailureV2 {
                protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
                event: EvalRunTerminalKindV2::Failed,
                session_id: "session-parent".to_owned(),
                session_ordinal: 4,
                route: None,
                stage: EvalRunFailureStageV2::Execution,
                class,
                message: "interrupted".to_owned(),
                run_dir_ref: None,
                exit_code: 130,
            })
        };
        let interrupted = failed(EvalRunFailureClassV2::Interrupted);
        assert!(is_superseded_by_operator_shutdown(&interrupted, true));
        assert!(!is_superseded_by_operator_shutdown(&interrupted, false));
        assert!(!is_superseded_by_operator_shutdown(
            &failed(EvalRunFailureClassV2::Internal),
            true
        ));
        let retained = EvalRunTerminalV2::Completed(EvalRunTerminalCompletedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunTerminalKindV2::Completed,
            session_id: "session-parent".to_owned(),
            session_ordinal: 4,
            route: None,
            completion_kind: EvalRunCompletionKindV2::RetainedVerificationPass,
            outcome: None,
            summary: EvalRunTerminalSummaryV2::default(),
            exit_code: 130,
        });
        assert!(
            !is_superseded_by_operator_shutdown(&retained, true),
            "a completed 130 terminal carries output the parent must render"
        );
    }

    /// Nothing follows the terminal: a frame after it is a boundary fault rather
    /// than another fact to fold, whatever family it claims.
    #[test]
    fn a_frame_after_the_terminal_is_a_boundary_fault() {
        use aiperf_eval::model::wire::eval_run::terminal::{
            EvalRunFailureClassV2, EvalRunFailureStageV2, EvalRunTerminalFailureV2,
            EvalRunTerminalKindV2,
        };
        let terminal = EvalRunTerminalV2::Failed(EvalRunTerminalFailureV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunTerminalKindV2::Failed,
            session_id: "session-parent".to_owned(),
            session_ordinal: 4,
            route: None,
            stage: EvalRunFailureStageV2::Boundary,
            class: EvalRunFailureClassV2::Internal,
            message: "boundary fault".to_owned(),
            run_dir_ref: None,
            exit_code: 2,
        })
        .encode()
        .expect("encodes");
        let (sender, receiver) = std::sync::mpsc::channel();
        let mut stream = terminal.into_bytes();
        stream.push(b'\n');
        stream.extend_from_slice(b"{\"event\":\"progress\"}\n");
        read_frames(std::io::Cursor::new(stream), &sender);
        drop(sender);
        let frames: Vec<Inbound> = receiver.iter().collect();
        assert_eq!(frames.len(), 2, "the terminal and the frame after it");
        assert!(matches!(frames[0], Inbound::Terminal(_)));
        match &frames[1] {
            Inbound::Malformed(message) => assert!(message.contains("follows"), "{message}"),
            _ => panic!("a frame after the terminal is a boundary fault"),
        }
    }
}

#[cfg(all(test, unix))]
mod signal_forwarding_tests {
    #[test]
    fn forwards_the_received_signal_to_the_child_group() {
        use std::io::Read as _;
        use std::os::unix::process::CommandExt as _;
        struct ChildGuard(std::process::Child);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        for (signal, expected) in [
            (libc::SIGINT, 130),
            (libc::SIGTERM, 143),
            (libc::SIGHUP, 129),
        ] {
            let mut command = std::process::Command::new("sh");
            command.args(["-c", "trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP; printf R; while :; do :; done"])
                .process_group(0).stdout(std::process::Stdio::piped());
            let mut child = ChildGuard(command.spawn().unwrap());
            let mut ready = [0];
            child
                .0
                .stdout
                .take()
                .unwrap()
                .read_exact(&mut ready)
                .unwrap();
            assert_eq!(ready, [b'R']);
            super::forward_shutdown(child.0.id(), signal);
            assert_eq!(child.0.wait().unwrap().code(), Some(expected));
        }
    }
}
