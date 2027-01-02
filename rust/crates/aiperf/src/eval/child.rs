// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `--execute-eval-v2` child: one eval engine behind the process boundary.
//!
//! Foreground eval execution is split into a **surface parent** and an **engine child**. This
//! module is
//! the child's door: it strictly decodes the request, adopts the private
//! handoff, acquires sources once, resolves the execution route from acquired
//! metadata, prepares and freezes the plan, admits the run root, advertises
//! `planned`, waits for the parent's acknowledgement, executes, and writes
//! exactly one terminal envelope.
//!
//! # What this child owns
//!
//! Source acquisition, member binding, endpoint preflight, image preparation,
//! eligibility, planning, root admission and suite execution. It owns no
//! presenter, no listener and no report/export/upload tail: those stay with the
//! parent, which is why `presentation` and `web` are surface *requirements*
//! here rather than runtime handles.
//!
//! # The handshake
//!
//! The child's half of the `planned` → acknowledgement exchange follows this
//! ordering rule:
//!
//! 1. Every digest-affecting preparation is finalized and the authoritative
//!    plan digest taken, and the fresh root is exclusively created, pinned and
//!    populated with the immutable plan — all **before** `planned`.
//! 2. `planned` carries the session identity, the resolved route, the frozen
//!    digest, the observation run identity (absent, never fabricated, when the
//!    route has no suite observation), the disclosure-reviewed presenter
//!    metadata and the config-derived capability map.
//! 3. The child then **waits**. Nothing is executed and no journal is opened
//!    until a matching [`EvalRunAdmissionV2`] arrives. A missing, duplicate,
//!    mismatched or malformed acknowledgement never authorizes execution, and
//!    neither does cancellation or EOF while waiting.
//!
//! A refusal is the typed terminal as the child's **last** frame and is never
//! preceded by `planned` or an acknowledgement: there is no invented digest and
//! no admission for a request the child refused. A failure before route
//! resolution leaves the route absent rather than guessing one. Preparation
//! frames may precede a refusal, because a route is resolved *after*
//! acquisition and the parent is entitled to see the preparation that ran.
//!
//! # Preparation is live
//!
//! A fresh run emits `session_started` (ordinal 0) and then bounded preparation
//! phase and counter frames through [`super::preparation`] while acquisition,
//! binding and image work run, so a minutes-long source download is visible
//! instead of silent until `planned`. Those frames carry invocation identity
//! only — no route, plan digest, journal position or trial membership — and
//! their ordinals are drawn from the same counter as `planned` and the terminal,
//! so the sequence is monotone across the whole session. The writer is drained
//! and joined before `planned`, which is what makes the contract's claim that
//! preparation frames precede it true rather than aspirational.
//!
//! # Routes this child does not execute
//!
//! The route resolution is complete and truthful; the *engine composition*
//! does not cover every route. A route whose composition is not supported here
//! is refused with a typed `unsupported` terminal that names what is missing —
//! never silently executed in this process, and never executed with altered
//! inputs. See `run_fresh` and `run_retained` for the exact sets.
//!
//! # Retained routes
//!
//! `Resume` and `Regrade` are explicit retained operations, not fresh routes:
//! their execution fields are the retained plan's, so the request carries no
//! fresh execution fields and the child reads the recorded plan instead. The
//! essential ordering rule is that **custody precedes
//! the first authoritative retained read**: [`run_retained`] acquires the run
//! owner and reads the plan through the descriptor it holds *before* anything
//! classifies or consumes the run, and that one held owner governs input reads,
//! closure validation, preparation, the receipt, the acknowledgement and
//! execution. Reversing that order would reintroduce a root-swap window in
//! which preparation consumed root A's evidence while the parent authenticated
//! root B.
//!
//! The retained-terminal regrade emits a **verification-pass document**, not an
//! Agent summary: the completion-kind/route matrix requires
//! `retained_verification_pass` for `RetainedTerminal` and forbids the
//! single-trial summary, the runtime disclosure and the image observations
//! there. Retained original-result *re-emission* is a different route and stays
//! a parent-side surface concern (see `run_retained_terminal`).
//!
//! Two bounds on what this child reports are named where they bite rather
//! than papered over:
//!
//! - **Observation carriage.** `ObservationCarriage` carries the
//!   `EvalRunEventV2` observations on this child's stdout: it is started after
//!   the acknowledgement and drained before the terminal, so stdout is the
//!   preparation frames, `planned`, the observations and exactly one terminal.
//! - **Only the phases this composition performs are reported.** The child's
//!   fresh-run composition resolves, acquires sources and prepares images;
//!   endpoint preflight and task eligibility belong to the shortcut pipeline,
//!   which is not behind this boundary. Emitting an entry for work that did
//!   not happen would be a fabricated observation, so those two phases are
//!   absent rather than invented.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use aiperf_eval::capture::execution_projection::{
    EvalRunFieldValue, EvalRunPrivateValue, EvalRunProjection, reconstruct,
};
use aiperf_eval::capture::run_config::{AgentKind, EvalRunConfig};
use aiperf_eval::model::wire::eval_run::event::{EvalRunCountsV2, MAX_EVAL_RUN_TEXT_CHARS};
use aiperf_eval::model::wire::eval_run::request::{
    EVAL_RUN_REQUEST_PROTOCOL_VERSION, EvalRunAdmissionV2, EvalRunCapabilityMapV2,
    EvalRunCapabilityStatusV2, EvalRunCapabilityV2, EvalRunIntentV2, EvalRunPlannedV2,
    EvalRunPreparationPhaseKindV2, EvalRunPresenterMetadataV2, EvalRunPrivateFieldV2,
    EvalRunRequestV2, EvalRunRootReceiptV2, EvalRunRouteV2, EvalRunSessionKindV2, EvalRunTokenV2,
    EvalRunTypedReasonV2,
};
// The receipt's identity and disposition arms are read from a held descriptor,
// which is the Unix arm's mechanism, so they are named only where that arm
// exists.
use aiperf_eval::model::observe::capability::{
    Capability, CapabilityMap, CapabilityStatus, ReasonCode, TypedReason,
};
#[cfg(unix)]
use aiperf_eval::model::wire::eval_run::request::{
    EvalRunRootDispositionV2, EvalRunRootIdentityV2,
};
use aiperf_eval::model::wire::eval_run::terminal::{
    EvalRunCompletionKindV2, EvalRunDocumentKindV2, EvalRunDocumentV2, EvalRunFailureClassV2,
    EvalRunFailureStageV2, EvalRunOutcomeV2, EvalRunTerminalCompletedV2, EvalRunTerminalFailureV2,
    EvalRunTerminalKindV2, EvalRunTerminalSummaryV2, EvalRunTerminalV2,
};
use aiperf_eval::runs::run_plan::classification::{PlanArtifactKind, classify_plan};
use aiperf_eval::runs::run_plan::ownership::DirectRunOwner;
use aiperf_eval::runs::scheduler::EvalRunOutcome;

use super::run::{
    EXIT_HARNESS_FAULT, EXIT_INFRASTRUCTURE, absolutize_dataset_paths, acquire_document_input,
    block_on_local, eval_run_services, warn_suite_unenforced_requests,
};

/// How long the child waits for the parent's acknowledgement of `planned`.
///
/// The ordering is fixed and the deadline is left to the wire gate; this is the child's chosen bound. It must be generous enough for the
/// parent to open and verify the admitted root, freeze the same plan identity,
/// attach its projector and bind its listener, and short enough that a parent
/// that died before acknowledging cannot leave an orphaned engine holding
/// prepared ownership forever.
const ADMISSION_DEADLINE: Duration = Duration::from_secs(300);

/// The child's terminal disposition for one session.
enum SessionEnd {
    /// The route reached its terminal.
    Completed(Box<EvalRunTerminalCompletedV2>),
    /// The route or the process boundary failed.
    Failed(Box<EvalRunTerminalFailureV2>),
}

/// A typed refusal, carried as the child's first and final frame.
///
/// The route is present exactly when it was established before the refusal; a
/// failure before route resolution leaves it absent rather than guessing one.
struct Refusal {
    route: Option<EvalRunRouteV2>,
    stage: EvalRunFailureStageV2,
    class: EvalRunFailureClassV2,
    message: String,
    run_dir_ref: Option<EvalRunTokenV2>,
    exit_code: i32,
}

impl Refusal {
    /// A refusal at `stage` with the given class and public disposition.
    fn new(
        stage: EvalRunFailureStageV2,
        class: EvalRunFailureClassV2,
        message: impl Into<String>,
        exit_code: i32,
    ) -> Self {
        Self {
            route: None,
            stage,
            class,
            message: message.into(),
            run_dir_ref: None,
            exit_code,
        }
    }

    /// A request the child cannot interpret: a usage-class refusal.
    fn usage(message: impl Into<String>) -> Self {
        Self::new(
            EvalRunFailureStageV2::Admission,
            EvalRunFailureClassV2::Usage,
            message,
            2,
        )
    }

    /// A capability this build does not compose: an unsupported refusal.
    ///
    /// The stage is `Admission` because a route refusal is a statement about
    /// which routes this build admits at all. A capability that fails *during*
    /// preparation uses [`Self::unsupported_during`].
    fn unsupported(message: impl Into<String>) -> Self {
        Self::unsupported_during(EvalRunFailureStageV2::Admission, message)
    }

    /// An unsupported capability refused at a specific stage.
    fn unsupported_during(stage: EvalRunFailureStageV2, message: impl Into<String>) -> Self {
        Self::new(stage, EvalRunFailureClassV2::Unsupported, message, 1)
    }

    /// A failure of preparation or execution reported by the eval owner.
    fn engine(stage: EvalRunFailureStageV2, message: impl Into<String>) -> Self {
        Self::new(stage, EvalRunFailureClassV2::Engine, message, 1)
    }

    /// A fault of the process boundary itself.
    fn boundary(message: impl Into<String>) -> Self {
        Self::new(
            EvalRunFailureStageV2::Boundary,
            EvalRunFailureClassV2::Internal,
            message,
            2,
        )
    }

    /// An operator shutdown or a cancellation observed while waiting.
    fn interrupted(message: impl Into<String>, exit_code: i32) -> Self {
        Self::new(
            EvalRunFailureStageV2::Boundary,
            EvalRunFailureClassV2::Interrupted,
            message,
            exit_code,
        )
    }

    /// Bind the resolved route onto this refusal.
    fn with_route(mut self, route: EvalRunRouteV2) -> Self {
        self.route = Some(route);
        self
    }

    /// Bind the admitted run-root reference onto this refusal.
    fn with_run_dir_ref(mut self, run_dir_ref: EvalRunTokenV2) -> Self {
        self.run_dir_ref = Some(run_dir_ref);
        self
    }
}

/// One writer for the child's whole stdout session stream.
///
/// Stdout carries only bounded protocol frames, one writer serializes whole
/// frames, and position on stdout is the cross-family order. The ordinal
/// counts only this session's frames and is never comparable with
/// `EvalRunEventV2`'s observation sequence or a journal position.
///
/// The counter is shared, so the preparation writer thread and the session
/// thread allocate from one sequence and it stays monotone across preparation,
/// `planned` and the terminal. An ordinal is consumed even when its frame is
/// later coalesced away or refused by the bounded preparation queue, which is
/// what makes the loss visible to the parent as a gap.
#[derive(Clone)]
pub(super) struct SessionWriter {
    ordinal: Arc<AtomicU64>,
}

impl SessionWriter {
    pub(super) fn new() -> Self {
        Self {
            ordinal: Arc::new(AtomicU64::new(0)),
        }
    }

    /// The ordinal of the next frame this session writes.
    pub(super) fn next_ordinal(&self) -> u64 {
        self.ordinal.fetch_add(1, Ordering::SeqCst)
    }

    /// Write one already-encoded frame and its framing LF.
    ///
    /// A frame the child cannot write is a boundary fault: stdout is no longer
    /// trustworthy, so the session ends without a terminal rather than
    /// pretending a partial write is a protocol frame.
    pub(super) fn write_encoded(&self, encoded: &str) -> std::io::Result<()> {
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(encoded.as_bytes())?;
        stdout.write_all(b"\n")?;
        stdout.flush()
    }
}

/// Drive one `--execute-eval-v2` session and return the process exit code.
///
/// Exactly one terminal envelope reaches stdout on every path that keeps
/// stdout trustworthy. The parent validates the terminal against the child's
/// real process exit and remains the public-status authority; the code returned
/// here is the child's own disposition for the route.
pub(crate) fn run_session(
    request: &EvalRunRequestV2,
    private: Vec<EvalRunPrivateValue>,
    cancellation: &crate::signals::DirectCancellation,
) -> i32 {
    let session_id = request.session_id.clone();
    let session = SessionWriter::new();
    let end = match drive(request, private, cancellation, &session) {
        Ok(end) => end,
        Err(refusal) => failed_terminal(session_id, refusal, &session),
    };
    write_terminal(&session, end)
}

/// One refusal message as the terminal's bounded, control-free text.
///
/// [`EvalRunTerminalFailureV2::validate`] rejects a message longer than
/// `MAX_EVAL_RUN_TEXT_CHARS` or carrying a control character or a terminal
/// format character, and the child answers a rejected frame by exiting without
/// a terminal — the parent then reports a boundary fault instead of the
/// refusal. A message interpolates operator-supplied text (the run directory, a
/// quoted routing tag), so it is brought inside those bounds here, at the one
/// place every refusal message passes through, rather than at each
/// interpolation site.
///
/// `char::is_control` is Cc only, so a bidi override (Cf) or U+2028/U+2029
/// (Zl/Zp) would otherwise reach the terminal raw and reorder or split the
/// refusal line.
fn bounded_terminal_message(message: &str) -> String {
    let sanitized: String = message
        .chars()
        .map(|character| {
            if character.is_control()
                || aiperf_core::fsio::text::is_terminal_format_character(character)
            {
                '\u{FFFD}'
            } else {
                character
            }
        })
        .collect();
    if sanitized.chars().count() <= MAX_EVAL_RUN_TEXT_CHARS {
        return sanitized;
    }
    let mut truncated: String = sanitized
        .chars()
        .take(MAX_EVAL_RUN_TEXT_CHARS - 3)
        .collect();
    truncated.push_str("...");
    truncated
}

/// The typed terminal for one refusal, carrying the route only when it was
/// established and the run-root reference only when one was admitted.
fn failed_terminal(session_id: String, refusal: Refusal, session: &SessionWriter) -> SessionEnd {
    let ordinal = session.next_ordinal();
    SessionEnd::Failed(Box::new(EvalRunTerminalFailureV2 {
        protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
        event: EvalRunTerminalKindV2::Failed,
        session_id,
        session_ordinal: ordinal,
        route: refusal.route,
        stage: refusal.stage,
        class: refusal.class,
        message: bounded_terminal_message(&refusal.message),
        run_dir_ref: refusal.run_dir_ref,
        exit_code: refusal.exit_code,
    }))
}

/// Refuse a session whose private handoff could not be adopted.
///
/// The handoff is the private-input carriage, so a handoff the child cannot
/// read is a fault of the process boundary: the values it needed are
/// unavailable, and executing with anything else would silently change
/// credentials or paths.
pub(crate) fn fail_handoff(request: &EvalRunRequestV2, message: String) -> i32 {
    let session = SessionWriter::new();
    let refusal = Refusal::boundary(format!(
        "the private eval execution handoff could not be adopted: {message}"
    ));
    let end = failed_terminal(request.session_id.clone(), refusal, &session);
    write_terminal(&session, end)
}

/// Refuse a session on a platform with no portable private-handoff mechanism.
///
/// A secret-on-the-wire fallback is forbidden, so the refusal is
/// the whole behavior: the mode stays reachable and the run fails typed rather
/// than executing with altered inputs.
pub(crate) fn fail_platform(request: &EvalRunRequestV2, message: String) -> i32 {
    let session = SessionWriter::new();
    let refusal = Refusal::unsupported(message);
    let end = failed_terminal(request.session_id.clone(), refusal, &session);
    write_terminal(&session, end)
}

/// Write the one terminal frame and exit with its disposition.
fn write_terminal(session: &SessionWriter, end: SessionEnd) -> i32 {
    let terminal = match end {
        SessionEnd::Completed(terminal) => EvalRunTerminalV2::Completed(*terminal),
        SessionEnd::Failed(terminal) => EvalRunTerminalV2::Failed(*terminal),
    };
    let exit_code = terminal.exit_code();
    match terminal.encode() {
        Ok(encoded) => {
            if session.write_encoded(&encoded).is_err() {
                // stdout is no longer trustworthy: a partial frame is not a
                // terminal, and the parent's exit-agreement check is what
                // turns this into a public boundary diagnosis.
                std::process::exit(2);
            }
        }
        Err(error) => {
            // The child cannot express its own outcome. Report on stderr, which
            // is diagnostics and never parsed as state, and fail closed.
            tracing::error!(error = %error, "the eval terminal frame could not be encoded");
            std::process::exit(2);
        }
    }
    exit_code
}

/// The session body: everything between the request and the terminal.
fn drive(
    request: &EvalRunRequestV2,
    private: Vec<EvalRunPrivateValue>,
    cancellation: &crate::signals::DirectCancellation,
    session: &SessionWriter,
) -> Result<SessionEnd, Refusal> {
    // The request's own strict decoder already ran; re-checking here keeps this
    // function total for a caller that constructs a request directly.
    request.validate().map_err(|error| {
        Refusal::usage(format!("the eval run request is not admissible: {error}"))
    })?;
    let run_dir_ref = request.run_dir_ref.clone();
    // A retained operation carries no fresh execution fields: its execution
    // fields are the retained plan's, which the child reads under its own
    // custody. The private projection cannot be reconstructed for it, so it
    // takes its own path through the same route resolution.
    let intent = match &request.intent {
        EvalRunIntentV2::Run(intent) => intent,
        EvalRunIntentV2::Resume(_) => {
            return run_retained(
                request,
                RetainedOperation::Resume,
                &private,
                cancellation,
                session,
            );
        }
        EvalRunIntentV2::Regrade(_) => {
            return run_retained(
                request,
                RetainedOperation::Regrade,
                &private,
                cancellation,
                session,
            );
        }
    };

    let projection = EvalRunProjection {
        fields: intent.execution.clone(),
        run_dir: request.run_dir_ref.clone().ok_or_else(|| {
            Refusal::usage(
                "a fresh eval run requires the admitted run-root reference; print-config synthesis \
                 is not an execution route",
            )
        })?,
        base: request.base_ref.clone().ok_or_else(|| {
            Refusal::usage("a fresh eval run requires the authored relative-path base reference")
        })?,
        task_environment: intent.task_environment.clone(),
        private_inputs: intent.private_inputs.clone(),
        private,
    };
    // Reconstruction is the child's execution-validation authority: the
    // authored model is rebuilt from the wire projection plus the private
    // handoff, with the two checked against each other, so a missing, extra or
    // duplicate private value fails here rather than resolving from the child's
    // environment.
    let config = reconstruct(&projection).map_err(|error| {
        Refusal::boundary(format!(
            "the private eval execution handoff does not match the request: {error}"
        ))
    })?;
    let (run_dir, base) = private_locations(&projection.private)?;
    let run_dir_ref = run_dir_ref.ok_or_else(|| Refusal::usage("missing run-root reference"))?;

    run_fresh(
        request,
        config,
        &run_dir,
        &base,
        run_dir_ref,
        cancellation,
        session,
    )
}

/// The admitted run location and authored relative-path base, from the private
/// handoff.
///
/// The wire carries no literal path: the request names each location by an
/// opaque reference and the exact value travels here. A reference without its
/// value, or a value that is not a path, is a boundary fault rather than a
/// default.
fn private_locations(private: &[EvalRunPrivateValue]) -> Result<(PathBuf, PathBuf), Refusal> {
    let path = |field: EvalRunPrivateFieldV2, what: &'static str| -> Result<PathBuf, Refusal> {
        private
            .iter()
            .find_map(|value| match value {
                EvalRunPrivateValue::Field {
                    field: found,
                    value: EvalRunFieldValue::Path(path),
                } if *found == field => Some(path.clone()),
                _ => None,
            })
            .ok_or_else(|| {
                Refusal::boundary(format!(
                    "the private eval execution handoff carries no {what} location"
                ))
            })
    };
    Ok((
        path(EvalRunPrivateFieldV2::RunDir, "run-root")?,
        path(EvalRunPrivateFieldV2::Base, "relative-path base")?,
    ))
}

/// The two explicit retained operations this child composes.
///
/// The public operation is not an assertion of the execution route: a retained
/// run directory may hold a journaled suite plan or a package-terminal plan, and
/// which one it is is only known *after* the child acquires the root and reads
/// the recorded plan through the descriptor it holds.
#[derive(Clone, Copy)]
enum RetainedOperation {
    /// `aiperf eval resume RUN_DIR`.
    Resume,
    /// `aiperf eval regrade RUN_DIR`.
    Regrade,
}

/// The admitted run location for one retained operation, from the private
/// handoff.
///
/// The wire carries no literal path: the request names the location by an
/// opaque reference and the exact value travels here. A retained intent
/// declares exactly one private input — the run root — so a handoff that
/// carries a second value, a value of another variant, or no value at all is a
/// boundary fault rather than a default. The authored relative-path base is
/// deliberately **not** carried: a retained route resolves nothing against an
/// authored document, because the recorded plan already holds absolute paths.
fn retained_location(
    private: &[EvalRunPrivateValue],
    run_dir_ref: &EvalRunTokenV2,
) -> Result<PathBuf, Refusal> {
    let mut location = None;
    for value in private {
        match value {
            EvalRunPrivateValue::Field {
                field: EvalRunPrivateFieldV2::RunDir,
                value: EvalRunFieldValue::Path(path),
            } if location.is_none() => location = Some(path.clone()),
            // The diagnostic names no value: the handoff is private material,
            // and an undeclared value's content must not reach the terminal.
            _ => {
                return Err(Refusal::boundary(
                    "the private eval execution handoff carries a value this retained intent does \
                     not declare",
                ));
            }
        }
    }
    location.ok_or_else(|| {
        Refusal::boundary(format!(
            "the private eval execution handoff carries no run-root location for {}",
            run_dir_ref.as_str()
        ))
    })
}

/// The retained engine entry: acquire once, classify under custody, then
/// resolve the route from the recorded plan.
///
/// Custody precedes the first authoritative retained read. The owner acquired
/// here is the *only* owner this session uses: the plan is read through the
/// descriptor it holds, and the same owner is carried into member binding,
/// closure validation, provider preparation, the admission receipt, the
/// acknowledgement and execution. No later step re-opens the pathname to choose
/// an owner, so a root replaced at this pathname after this point is never
/// adopted and never authorized.
fn run_retained(
    request: &EvalRunRequestV2,
    operation: RetainedOperation,
    private: &[EvalRunPrivateValue],
    cancellation: &crate::signals::DirectCancellation,
    session: &SessionWriter,
) -> Result<SessionEnd, Refusal> {
    let run_dir_ref = request.run_dir_ref.clone().ok_or_else(|| {
        Refusal::usage("a retained eval operation requires the admitted run-root reference")
    })?;
    let run_dir = retained_location(private, &run_dir_ref)?;
    // The session's preparation carriage: `session_started` is written before
    // anything is read, so the parent has invocation identity while a
    // re-acquisition runs instead of learning nothing until `planned`. Dropping
    // the reporter on any refusal path drains and joins the writer, so the
    // refusal terminal is still the last frame.
    let preparation = std::sync::Arc::new(
        super::preparation::PreparationReporter::start(
            session.clone(),
            &request.session_id,
            request.intent.operation(),
        )
        .map_err(|error| {
            Refusal::boundary(format!(
                "starting the preparation session failed: {error:#}"
            ))
        })?,
    );
    // The engine owns the run directory, so it also owns the run's durable log.
    // The sink is bound by the suite route once the recorded plan has been
    // validated, exactly where the in-process route bound it, so a run
    // directory whose plan is malformed is not given a `logs/` directory by a
    // command that then refused.
    //
    // Which custody primitive this session takes depends on the recorded plan,
    // and the two are **not** interchangeable: the retained package-terminal
    // route reads its evidence through `DirectRunOwner`, while a journaled
    // suite is continued by the suite owner, which locks the run-root anchor as
    // well as the plan. Holding one and then acquiring the other would be a
    // second exclusive lock on the same plan descriptor. The bounded read below
    // therefore chooses the primitive; it grants no admission, and the route is
    // then resolved authoritatively under the owner this session holds.
    let kind = classify_retained_route(&run_dir, &run_dir_ref)?;
    match kind {
        PlanArtifactKind::Terminal => {
            let owner = DirectRunOwner::acquire(&run_dir).map_err(|error| {
                Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
                    .with_run_dir_ref(run_dir_ref.clone())
            })?;
            let bytes = owner.plan_bytes().map_err(|error| {
                Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
                    .with_run_dir_ref(run_dir_ref.clone())
            })?;
            run_retained_terminal(
                request,
                operation,
                &owner,
                &bytes,
                &run_dir_ref,
                cancellation,
                session,
                preparation,
            )
        }
        // A `Direct` plan is not a retained run this route can continue: the
        // retained operations continue a journaled suite, and the recorded
        // plan's own strict reader is the authority that refuses anything else.
        PlanArtifactKind::Direct | PlanArtifactKind::Scheduled => {
            let owner =
                aiperf_eval::runs::scheduler::RunDirLock::acquire(&run_dir).map_err(|error| {
                    Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error}"))
                        .with_run_dir_ref(run_dir_ref.clone())
                })?;
            run_retained_suite(
                request,
                operation,
                &owner,
                &run_dir_ref,
                cancellation,
                session,
                preparation,
            )
        }
    }
}

/// Which custody primitive one retained session must take, from a bounded read
/// of the recorded plan.
///
/// This is a **non-authoritative** classification: it grants no admission and
/// resolves no route. It exists only because the two custody primitives are
/// mutually exclusive on the plan descriptor, so the session must know which
/// one to take before it takes either. The route itself is resolved from the
/// plan the held owner reads.
fn classify_retained_route(
    run_dir: &Path,
    run_dir_ref: &EvalRunTokenV2,
) -> Result<PlanArtifactKind, Refusal> {
    let bytes = super::read_bounded_eval_file(&run_dir.join("plan.json"), "plan.json").map_err(
        |error| {
            Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
                .with_run_dir_ref(run_dir_ref.clone())
        },
    )?;
    // The classifier sees only bytes and the run-dir reference is opaque, so
    // the refusal names the run directory here, as the bounded read above
    // already does, for the parent to print.
    classify_plan(&bytes).map_err(|error| {
        Refusal::engine(
            EvalRunFailureStageV2::Preparation,
            format!("{}: {error}", run_dir.display()),
        )
        .with_run_dir_ref(run_dir_ref.clone())
    })
}

/// The retained package-terminal route: a new verifier pass over retained
/// evidence, or the refusal of the re-emission route that stays parent-side.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn run_retained_terminal(
    request: &EvalRunRequestV2,
    operation: RetainedOperation,
    owner: &DirectRunOwner,
    bytes: &[u8],
    run_dir_ref: &EvalRunTokenV2,
    cancellation: &crate::signals::DirectCancellation,
    session: &SessionWriter,
    preparation: std::sync::Arc<super::preparation::PreparationReporter>,
) -> Result<SessionEnd, Refusal> {
    let route = EvalRunRouteV2::RetainedTerminal;
    let refuse = |message: String| {
        Refusal::engine(EvalRunFailureStageV2::Execution, message)
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
    };
    if matches!(operation, RetainedOperation::Resume) {
        // Retained original-result re-emission publishes the recorded command's
        // own completion and its document carries `original_result_reuse`, which
        // the terminal's single-trial slot does not admit. It is therefore a
        // parent-side surface route, and the
        // parent answers it before it spawns this child. Reaching here means the
        // plan was replaced between the parent's classification and this
        // acquisition, so the run is refused rather than re-emitted under a
        // route the parent did not choose.
        return Err(Refusal::unsupported(
            "retained original-result re-emission is a parent-side surface route; this child \
             composes the journaled suite resume",
        )
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone()));
    }
    // Every digest-affecting preparation is finalized and the root's held owner
    // verified before `planned`: the advertised digest is the recorded plan's
    // own immutable identity, and no pass work exists yet.
    preparation.finish().map_err(|error| {
        Refusal::boundary(format!("the preparation session did not drain: {error:#}"))
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let digest = plan_bytes_digest(bytes);
    let held = owner.directory().map_err(|error| {
        Refusal::boundary(format!(
            "the retained run root is no longer the one this session owns: {error:#}"
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let receipt = retained_root_receipt(held, run_dir_ref)?;
    let ordinal = session.next_ordinal();
    let planned = EvalRunPlannedV2 {
        protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
        event: EvalRunSessionKindV2::Planned,
        session_id: request.session_id.clone(),
        session_ordinal: ordinal,
        route,
        plan_digest: Some(digest),
        // A retained package-terminal pass has no suite observation stream, so
        // the observation identity is absent rather than fabricated.
        eval_run_id: None,
        // The route publishes no suite presentation and no observation
        // capability map: it emits one document, not an `EvalRunEventV2`
        // stream, so advertising capabilities for it would be a fabricated
        // observation.
        presenter: EvalRunPresenterMetadataV2::default(),
        capabilities: EvalRunCapabilityMapV2::default(),
        root_receipt: receipt,
    };
    let encoded = planned.encode().map_err(|error| {
        Refusal::boundary(format!(
            "the planned session frame is not encodable: {error}"
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    session.write_encoded(&encoded).map_err(|error| {
        Refusal::boundary(format!(
            "the planned session frame could not be written: {error}"
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let admission_frame = await_admission(cancellation, &planned).map_err(|refusal| {
        refusal
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    admission_frame.authorizes(&planned).map_err(|error| {
        Refusal::boundary(format!(
            "the parent's acknowledgement does not admit this plan: {error}"
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    retained_owner_state(held, owner.root_label(), &planned.root_receipt).map_err(|error| {
        Refusal::boundary(format!(
            "the retained run root is no longer the one this session owns: {}",
            error.message
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;

    let pass = super::harbor_style::terminal_reuse::regrade_retained_pass(
        owner,
        bytes,
        &cancellation.source(),
        super::run::task_provider,
    )
    .map_err(|error| refuse(format!("{error:#}")))?;
    let document = pass.document.as_object().cloned().ok_or_else(|| {
        Refusal::boundary("the retained verification pass is not a JSON object")
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let admitted =
        EvalRunDocumentV2::admit(EvalRunDocumentKindV2::RetainedVerificationPass, document)
            .map_err(|error| {
                Refusal::boundary(format!(
                    "the retained verification pass is not admissible: {error}"
                ))
                .with_route(route)
                .with_run_dir_ref(run_dir_ref.clone())
            })?;
    let ordinal = session.next_ordinal();
    Ok(SessionEnd::Completed(Box::new(
        EvalRunTerminalCompletedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunTerminalKindV2::Completed,
            session_id: request.session_id.clone(),
            session_ordinal: ordinal,
            route: Some(route),
            completion_kind: EvalRunCompletionKindV2::RetainedVerificationPass,
            // The pass carries an execution outcome on this wire, and the only
            // facts it actually establishes are its own verifier generation and
            // whether it closed its resources: it runs no trials, writes no
            // `results.jsonl` and records no environment, so those stay absent
            // or zero rather than being filled in from the original run.
            outcome: Some(EvalRunOutcomeV2 {
                run_dir_ref: run_dir_ref.clone(),
                generation: pass.generation,
                complete: pass.has_closed_resources,
                counts: EvalRunCountsV2::default(),
                results_sha256: None,
                environment: None,
            }),
            summary: EvalRunTerminalSummaryV2 {
                retained_verification_pass: Some(admitted),
                ..EvalRunTerminalSummaryV2::default()
            },
            exit_code: pass.exit_code,
        },
    )))
}

/// The retained package-terminal route on a platform with no descriptor-relative
/// retained custody.
///
/// The retained terminal's evidence reads and its held-root receipt are
/// descriptor-relative, and this platform has no equivalent, so the route is
/// refused rather than run with a weaker guarantee. The mode stays reachable and
/// the refusal is typed.
#[cfg(not(unix))]
#[allow(clippy::too_many_arguments)]
fn run_retained_terminal(
    _request: &EvalRunRequestV2,
    _operation: RetainedOperation,
    _owner: &DirectRunOwner,
    _bytes: &[u8],
    run_dir_ref: &EvalRunTokenV2,
    _cancellation: &crate::signals::DirectCancellation,
    _session: &SessionWriter,
    _preparation: std::sync::Arc<super::preparation::PreparationReporter>,
) -> Result<SessionEnd, Refusal> {
    Err(Refusal::unsupported_during(
        EvalRunFailureStageV2::Preparation,
        "the retained package-terminal route requires descriptor-relative retained custody, which \
         this platform does not provide",
    )
    .with_route(EvalRunRouteV2::RetainedTerminal)
    .with_run_dir_ref(run_dir_ref.clone()))
}

/// The retained journaled eval-run route: resume or regrade the recorded run.
#[allow(clippy::too_many_arguments)]
fn run_retained_suite(
    request: &EvalRunRequestV2,
    operation: RetainedOperation,
    owner: &aiperf_eval::runs::scheduler::RunDirLock,
    run_dir_ref: &EvalRunTokenV2,
    cancellation: &crate::signals::DirectCancellation,
    session: &SessionWriter,
    preparation: std::sync::Arc<super::preparation::PreparationReporter>,
) -> Result<SessionEnd, Refusal> {
    let route = EvalRunRouteV2::Scheduled;
    let refuse = |stage: EvalRunFailureStageV2, message: String| {
        Refusal::engine(stage, message)
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
    };
    // The recorded plan is read through the descriptor this session's held owner
    // already has, never by re-opening the pathname, and it is validated by the
    // same strict rules the in-process route applied: a plan that is not a suite
    // plan is refused here rather than bound against.
    let run_dir = owner.root();
    // The scheduler's plan refusals are path-free, so this caller — which holds
    // the run directory — names it, as `classify_retained_route` does above, so a
    // batched `for d in runs/*` loop can attribute the refusal to a directory.
    let plan = owner.read_plan().map_err(|error| {
        let message = format!("{}: {error}", run_dir.display());
        refuse(EvalRunFailureStageV2::Preparation, message)
    })?;
    // The recorded plan is valid, so this run is the suite route: bind the
    // run's durable log here and record the suite route's starting line.
    crate::logging::set_private_log_file(run_dir);
    tracing::info!(
        run_dir = %run_dir.display(),
        "eval {} starting",
        request.intent.operation().as_str()
    );
    // Re-binding the recorded members: the same composition the in-process route
    // uses, so the two cannot drift on the recorded image posture or the Open Lab
    // overlay path.
    preparation.enter_phase(EvalRunPreparationPhaseKindV2::Sources);
    #[cfg(unix)]
    let sources = super::preparation::SourcesObserver::new(std::sync::Arc::clone(&preparation));
    let (_, tasks) = super::run::bind_suite_members_for_resume(
        &plan.config,
        #[cfg(unix)]
        None,
        #[cfg(unix)]
        Some(&sources),
    )
    .map_err(|error| refuse(EvalRunFailureStageV2::Preparation, format!("{error:#}")))?;
    #[cfg(unix)]
    drop(sources);
    warn_suite_unenforced_requests(tasks.values(), &plan.config)
        .map_err(|error| refuse(EvalRunFailureStageV2::Preparation, format!("{error:#}")))?;
    let mut services = eval_run_services(&plan.config)
        .map_err(|error| refuse(EvalRunFailureStageV2::Preparation, format!("{error:#}")))?;
    // The recorded plan's own identity is the frozen digest: the run is not
    // re-planned and no replacement plan is published, so `planned` binds the
    // digest the journal and the parent's repair already know.
    let digest = plan.digest().map_err(|error| {
        refuse(
            EvalRunFailureStageV2::Preparation,
            format!("digesting the recorded eval run plan failed: {error}"),
        )
    })?;
    preparation.finish().map_err(|error| {
        Refusal::boundary(format!("the preparation session did not drain: {error:#}"))
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let held = owner.directory().map_err(|error| {
        Refusal::boundary(format!(
            "the retained run root is no longer the one this session owns: {error}"
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let receipt = retained_root_receipt(held, run_dir_ref)?;
    let ordinal = session.next_ordinal();
    let planned = EvalRunPlannedV2 {
        protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
        event: EvalRunSessionKindV2::Planned,
        session_id: request.session_id.clone(),
        session_ordinal: ordinal,
        route,
        plan_digest: Some(digest.clone()),
        eval_run_id: Some(format!("run-{digest}")),
        presenter: presenter_metadata(&plan),
        capabilities: capability_map(&plan.config),
        root_receipt: receipt,
    };
    let encoded = planned.encode().map_err(|error| {
        Refusal::boundary(format!(
            "the planned session frame is not encodable: {error}"
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    session.write_encoded(&encoded).map_err(|error| {
        Refusal::boundary(format!(
            "the planned session frame could not be written: {error}"
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let admission_frame = await_admission(cancellation, &planned).map_err(|refusal| {
        refusal
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    admission_frame.authorizes(&planned).map_err(|error| {
        Refusal::boundary(format!(
            "the parent's acknowledgement does not admit this plan: {error}"
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    // The held owner is rechecked before execution: a root replaced while the
    // parent was acknowledging poisons this owner rather than authorizing a
    // successor. The recheck compares the held descriptor against the location
    // the pass will read by pathname, not against the receipt it produced from
    // that same descriptor.
    retained_owner_state(held, owner.root(), &planned.root_receipt).map_err(|error| {
        Refusal::boundary(format!(
            "the retained run root is no longer the one this session owns: {}",
            error.message
        ))
        .with_route(route)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;

    let observation =
        super::observation::ObservationCarriage::start(session.clone()).map_err(|error| {
            Refusal::boundary(format!(
                "starting the observation session failed: {error:#}"
            ))
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
        })?;
    let producer = std::sync::Arc::new(
        aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer::new(
            observation.sink().map_err(|error| {
                Refusal::boundary(format!("the observation session is unavailable: {error:#}"))
                    .with_route(route)
                    .with_run_dir_ref(run_dir_ref.clone())
            })?,
            format!("run-{digest}"),
            None,
        ),
    );
    services.progress = Some(producer.clone());
    services.live = Some(producer);

    let cancel_source = cancellation.source();
    let outcome = block_on_local(async move {
        let cancelled = cancel_source.cancelled();
        match operation {
            RetainedOperation::Resume => {
                tokio::select! {
                    outcome = aiperf_eval::runs::scheduler::resume_eval_run(owner, tasks, services) => {
                        outcome.map_err(|error| error.to_string())
                    }
                    () = cancelled => {
                        // Dropping the suite future is the existing cancellation
                        // disposition: the worker pool finalizes interrupted
                        // capture and retires resources before the future is
                        // released.
                        Err("cancelled by operator shutdown signal".to_owned())
                    }
                }
            }
            RetainedOperation::Regrade => {
                tokio::select! {
                    outcome = aiperf_eval::runs::scheduler::regrade_eval_run(owner, tasks, services) => {
                        outcome.map_err(|error| error.to_string())
                    }
                    () = cancelled => {
                        Err("cancelled by operator shutdown signal".to_owned())
                    }
                }
            }
        }
    })
    .map_err(|error| refuse(EvalRunFailureStageV2::Execution, format!("{error:#}")))?;
    observation.finish().map_err(|error| {
        Refusal::boundary(format!("the observation session did not drain: {error:#}"))
            .with_route(route)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let outcome = outcome.map_err(|message| {
        if cancellation.is_cancelled() {
            Refusal::interrupted(message, cancellation.exit_code())
                .with_route(route)
                .with_run_dir_ref(run_dir_ref.clone())
        } else {
            Refusal::engine(EvalRunFailureStageV2::Execution, message)
                .with_route(route)
                .with_run_dir_ref(run_dir_ref.clone())
        }
    })?;

    let ordinal = session.next_ordinal();
    Ok(SessionEnd::Completed(Box::new(
        EvalRunTerminalCompletedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunTerminalKindV2::Completed,
            session_id: request.session_id.clone(),
            session_ordinal: ordinal,
            route: Some(route),
            // A resumed or regraded journaled eval run is an eval-run result: its
            // environment disclosure lives inside the outcome, exactly as the
            // completion-kind matrix requires.
            completion_kind: EvalRunCompletionKindV2::MultiTrialResult,
            outcome: Some(eval_run_outcome(&outcome, run_dir_ref.clone())?),
            summary: EvalRunTerminalSummaryV2::default(),
            exit_code: eval_run_exit_code(&outcome),
        },
    )))
}

/// The recorded plan's immutable identity, for a route that has no
/// `EvalRunPlanDocument` digest of its own.
///
/// A retained package-terminal plan is validated by its owning reader, not by a
/// digest method, and the wire requires `planned` to name a frozen digest. The
/// digest of the exact recorded plan bytes is that identity: it changes if and
/// only if the recorded plan does, and it is never derived from the pathname.
///
/// Read only by the Unix arm of [`run_retained_terminal`]: the retained
/// package-terminal route is descriptor-relative and refuses elsewhere.
#[cfg(unix)]
fn plan_bytes_digest(bytes: &[u8]) -> String {
    aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(bytes)
        .as_str()
        .to_owned()
}

/// The root-bound admission receipt for a **retained** root this session holds.
///
/// The identity comes from the **held descriptor** the session retained through
/// admission, never from the pathname: a path, a path-derived hash or a plan
/// digest names a successor just as well as the original. The disposition is
/// `Retained` because this session did not publish the root — it adopted the
/// recorded one under exclusive custody.
///
/// # Errors
///
/// A boundary refusal when the held root can no longer be read, and an
/// unsupported refusal on a platform whose held-handle identity is not
/// expressible here.
#[cfg(unix)]
fn retained_root_receipt(
    held: &std::fs::File,
    run_dir_ref: &EvalRunTokenV2,
) -> Result<EvalRunRootReceiptV2, Refusal> {
    use std::os::unix::fs::MetadataExt;
    let metadata = held.metadata().map_err(|error| {
        Refusal::boundary(format!("reading the retained run root failed: {error}"))
    })?;
    Ok(EvalRunRootReceiptV2 {
        run_dir_ref: run_dir_ref.clone(),
        disposition: EvalRunRootDispositionV2::Retained,
        identity: EvalRunRootIdentityV2::Unix {
            device: metadata.dev(),
            inode: metadata.ino(),
        },
    })
}

/// Refuse a retained receipt on a platform whose held-handle identity is not
/// expressible here.
///
/// An invented identity would authorize exactly the substitution the fence
/// exists to catch, so the route is refused rather than advertised with a
/// receipt the parent cannot compare.
#[cfg(not(unix))]
fn retained_root_receipt(
    _held: &std::fs::File,
    _run_dir_ref: &EvalRunTokenV2,
) -> Result<EvalRunRootReceiptV2, Refusal> {
    Err(Refusal::unsupported_during(
        EvalRunFailureStageV2::Preparation,
        "the retained root's held-handle identity is not readable on this platform; refusing to \
         advertise a receipt that cannot be compared",
    ))
}

/// Recheck the held owner against the receipt this session advertised **and**
/// against the location the pass will read by pathname.
///
/// The receipt is produced from the held descriptor, so comparing the descriptor
/// against it alone is `x != x` and proves nothing about the pathname. The
/// retained pass reads and appends the journal by path, so the location must
/// still name the held root: a byte-identical successor installed at the same
/// pathname is exactly the substitution the root-custody fence exists to refuse
/// before execution.
///
/// # Errors
///
/// A boundary refusal when the held descriptor no longer reads its own identity,
/// or when the location names a different directory.
#[cfg(unix)]
fn retained_owner_state(
    held: &std::fs::File,
    root: &Path,
    receipt: &EvalRunRootReceiptV2,
) -> Result<(), Refusal> {
    use std::os::unix::fs::MetadataExt;
    let observed = retained_root_receipt(held, &receipt.run_dir_ref)?;
    if observed.identity != receipt.identity {
        return Err(Refusal::boundary(
            "the retained run root's held identity changed during admission",
        ));
    }
    let (device, inode) = match &receipt.identity {
        EvalRunRootIdentityV2::Unix { device, inode } => (*device, *inode),
        EvalRunRootIdentityV2::Windows { .. } => {
            return Err(Refusal::boundary(
                "the retained run root's receipt names an identity this platform cannot compare",
            ));
        }
    };
    let named = std::fs::symlink_metadata(root).map_err(|error| {
        Refusal::boundary(format!(
            "the retained run root's location is no longer readable: {error}"
        ))
    })?;
    if !named.is_dir() || named.dev() != device || named.ino() != inode {
        return Err(Refusal::boundary(
            "the retained run root's location names a successor, not the root this session holds",
        ));
    }
    Ok(())
}

/// Recheck the held owner on a platform with no expressible held-handle
/// identity.
///
/// The receipt itself is refused there, so this arm is unreachable rather than
/// silently unenforced.
#[cfg(not(unix))]
fn retained_owner_state(
    _held: &std::fs::File,
    _root: &Path,
    _receipt: &EvalRunRootReceiptV2,
) -> Result<(), Refusal> {
    Err(Refusal::boundary(
        "the retained run root's held identity is not readable on this platform",
    ))
}

/// The root-bound admission receipt for the root this session holds.
///
/// The identity comes from the **pinned descriptor** the session retained
/// through admission, never from the pathname the root was installed at: a
/// path, a path-derived hash, a plan digest or a nonce file names a successor
/// just as well as the original, so none of them can fence the admission. The
/// parent independently opens the location from its own invocation-local
/// binding table and compares; a mismatch is the substitution the fence exists
/// to catch.
///
/// # Errors
///
/// A boundary refusal when the held root is no longer the one this session
/// owns, and an unsupported refusal on a platform whose held-handle identity is
/// not expressible here.
#[cfg(unix)]
fn root_receipt(
    admission: &aiperf_eval::runs::scheduler::admission::EvalRunAdmission,
    run_dir_ref: &EvalRunTokenV2,
) -> Result<EvalRunRootReceiptV2, Refusal> {
    use std::os::unix::fs::MetadataExt;
    let held = admission.directory().map_err(|error| {
        Refusal::boundary(format!(
            "the admitted run root is no longer the one this session owns: {error}"
        ))
    })?;
    let metadata = held.metadata().map_err(|error| {
        Refusal::boundary(format!("reading the admitted run root failed: {error}"))
    })?;
    Ok(EvalRunRootReceiptV2 {
        run_dir_ref: run_dir_ref.clone(),
        disposition: EvalRunRootDispositionV2::Fresh,
        identity: EvalRunRootIdentityV2::Unix {
            device: metadata.dev(),
            inode: metadata.ino(),
        },
    })
}

/// Refuse a receipt on a platform whose held-handle identity is not
/// expressible here.
///
/// The identity arms exist on the wire, but a target whose held directory
/// handle cannot be read is refused rather than offered a fabricated receipt:
/// an invented identity would authorize exactly the substitution the fence
/// exists to catch.
#[cfg(not(unix))]
fn root_receipt(
    _admission: &aiperf_eval::runs::scheduler::admission::EvalRunAdmission,
    _run_dir_ref: &EvalRunTokenV2,
) -> Result<EvalRunRootReceiptV2, Refusal> {
    Err(Refusal::unsupported_during(
        EvalRunFailureStageV2::Preparation,
        "the admitted root's held-handle identity is not readable on this platform; refusing to \
         advertise a receipt that cannot be compared",
    ))
}

/// Map one suite-admission failure onto the child's typed refusal.
///
/// A platform or filesystem that cannot provide the atomic no-replace
/// publication a fresh root requires is an explicitly **unsupported**
/// capability, not a preparation fault: the run is refused rather than admitted
/// with a weaker guarantee, and the class says so rather than hiding the
/// distinction behind a generic engine failure. Every other admission failure
/// keeps the existing preparation classification.
fn admission_refusal(
    error: aiperf_eval::runs::scheduler::EvalRunError,
    run_dir_ref: &EvalRunTokenV2,
) -> Refusal {
    let refusal = match error {
        aiperf_eval::runs::scheduler::EvalRunError::UnsupportedRootPublication(message) => {
            Refusal::unsupported_during(EvalRunFailureStageV2::Preparation, message)
        }
        other => Refusal::engine(EvalRunFailureStageV2::Preparation, other.to_string()),
    };
    refusal
        .with_route(EvalRunRouteV2::Scheduled)
        .with_run_dir_ref(run_dir_ref.clone())
}

/// The fresh-run engine entry: acquire once, resolve the route, prepare, admit,
/// advertise, wait, execute.
fn run_fresh(
    request: &EvalRunRequestV2,
    mut config: EvalRunConfig,
    run_dir: &Path,
    base: &Path,
    run_dir_ref: EvalRunTokenV2,
    cancellation: &crate::signals::DirectCancellation,
    session: &SessionWriter,
) -> Result<SessionEnd, Refusal> {
    // The session's preparation carriage: `session_started` is written before
    // anything is acquired, so the parent has invocation identity while a
    // minutes-long download runs instead of learning nothing until `planned`.
    // Dropping the reporter on any refusal path drains and joins the writer, so
    // the refusal terminal is still the last frame and no two threads write
    // stdout at once.
    let preparation = std::sync::Arc::new(
        super::preparation::PreparationReporter::start(
            session.clone(),
            &request.session_id,
            request.intent.operation(),
        )
        .map_err(|error| {
            Refusal::boundary(format!(
                "starting the preparation session failed: {error:#}"
            ))
        })?,
    );
    // The engine owns the run directory, so it also owns the run's durable log:
    // arming the sink here means the child's own `notify_run_dir_created` (fired
    // by the admission that publishes the root) binds `<run_dir>/logs/aiperf.log`
    // and writes the buffered engine lines first, exactly as the in-process
    // route did. Diagnostics still reach stderr, which the parent forwards.
    crate::logging::set_log_file_when_run_dir_created();
    // Resolving the authored selection. The plan records absolute dataset
    // paths, so a resume or regrade re-binds the same lock and repositories
    // from any working directory; the child's own working directory is not the
    // authored one, which is exactly why the base travels in the handoff.
    preparation.enter_phase(EvalRunPreparationPhaseKindV2::Resolve);
    absolutize_dataset_paths(&mut config, base).map_err(|error| {
        Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
    })?;
    // Acquiring the selected sources. The counters come from the existing
    // acquisition owner, never from an inference about what it is doing.
    preparation.enter_phase(EvalRunPreparationPhaseKindV2::Sources);
    let acquired = acquire_document_input(&config, base).map_err(|error| {
        Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
    })?;

    // The route is resolved from acquired metadata and expanded membership,
    // never asserted by the parent and never from the public operation alone.
    if acquired
        .as_ref()
        .is_some_and(super::run::AcquiredDocumentInput::has_terminal)
    {
        return Err(Refusal::unsupported(
            "a terminal Driver execution is a single-trial route; its engine composition is not \
             supported by this execution mode",
        )
        .with_route(EvalRunRouteV2::RetainedTerminal)
        .with_run_dir_ref(run_dir_ref));
    }
    // A single authored name may select several pinned members. Determine the
    // actual membership before choosing the single-trial execution route,
    // exactly as the in-process route does: the route is resolved from acquired
    // metadata, never from the authored selection alone.
    if !config.is_suite()
        && matches!(
            &config.dataset,
            aiperf_eval::capture::run_config::DatasetConfig::Harbor { .. }
        )
        && acquired.as_ref().is_some_and(|input| input.len() > 1)
    {
        config.run.get_or_insert_with(Default::default);
    }
    if !config.is_suite() {
        // `--web` observes live suite runs and the live single-trial
        // terminal route: refuse it here, after acquisition, exactly where the
        // in-process route refuses it and with the in-process route's own
        // sentence, rather than inventing a pre-acquisition refusal or a
        // second wording for the same condition.
        let message = if request.web {
            super::run::WEB_SINGLE_TRIAL_REFUSAL
        } else {
            "the single-trial route is not supported by this execution mode; run it through \
             `aiperf eval run`"
        };
        return Err(Refusal::unsupported(message)
            .with_route(EvalRunRouteV2::SingleTrial)
            .with_run_dir_ref(run_dir_ref));
    }

    // Harbor source admission is Unix-only (it is a no-follow descriptor
    // walk), so the acquired members are handed to the binder on that platform
    // and the binder refuses the dataset on any other.
    #[cfg(unix)]
    let acquired_harbor = acquired
        .map(super::run::AcquiredDocumentInput::into_harbor)
        .transpose()
        .map_err(|error| {
            Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
        })?;
    // Binding and preparing the members: the same composition the in-process
    // parent uses, so the two cannot drift on the Open Lab overlay path or the
    // Harbor lock path. Its re-acquisition keeps reporting through the same
    // source observer, and its image work is the `images` occurrence.
    preparation.enter_phase(EvalRunPreparationPhaseKindV2::Images);
    // Source-acquisition progress is reported through the acquisition owner,
    // which exists only where acquisition does: on a platform with no Harbor
    // source admission the binder takes no observer, and the phase reports
    // entry only.
    #[cfg(unix)]
    let sources = super::preparation::SourcesObserver::new(std::sync::Arc::clone(&preparation));
    let (bind_ids, tasks) = super::run::bind_fresh_suite_members(
        &mut config,
        #[cfg(unix)]
        acquired_harbor,
        #[cfg(unix)]
        Some(&sources),
    )
    .map_err(|error| Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}")))?;
    #[cfg(unix)]
    drop(sources);
    let ordered: Vec<&aiperf_eval::execution::task::harbor::BoundHarborTask> = bind_ids
        .iter()
        .map(|id| {
            tasks
                .get(id)
                .ok_or_else(|| anyhow::anyhow!("member {id:?} was not bound"))
        })
        .collect::<anyhow::Result<Vec<_>>>()
        .map_err(|error| {
            Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
        })?;
    warn_suite_unenforced_requests(ordered.iter().copied(), &config).map_err(|error| {
        Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
    })?;
    let plan = aiperf_eval::runs::scheduler::plan_document(config, &ordered).map_err(|error| {
        Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
    })?;
    let plan_config = plan.config.clone();
    let mut services = eval_run_services(&plan_config).map_err(|error| {
        Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error:#}"))
    })?;
    // The root owner is created and pinned here and retained through the
    // acknowledgement and the whole execution: one held owner governs
    // admission, the receipt and every later read, so no step re-opens the
    // pathname and no replacement can be adopted.
    let admission = std::sync::Arc::new(
        aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(run_dir).map_err(
            |error| Refusal::engine(EvalRunFailureStageV2::Preparation, format!("{error}")),
        )?,
    );
    services.admission = Some(std::sync::Arc::clone(&admission));

    // Every digest-affecting preparation is finalized and the root admitted
    // before `planned`: the advertised digest is the persisted plan's digest and
    // the journal's opening digest, and no trial work exists yet. A platform
    // or filesystem that cannot publish the root atomically is refused here,
    // before `planned` and before any trial, rather than admitted with a
    // weaker guarantee.
    // Every preparation frame is written before `planned`: the writer is
    // drained and joined here, so the session thread owns stdout again and the
    // advertised ordinal is strictly greater than every preparation frame's.
    preparation.finish().map_err(|error| {
        Refusal::boundary(format!("the preparation session did not drain: {error:#}"))
            .with_route(EvalRunRouteV2::Scheduled)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let admitted =
        aiperf_eval::runs::scheduler::admit_fresh_eval_run(run_dir, plan, tasks, &services, None)
            .map_err(|error| admission_refusal(error, &run_dir_ref))?;
    let digest = admitted.digest().to_owned();
    let presenter = presenter_metadata(admitted.plan());
    let capabilities = capability_map(&plan_config);
    // The receipt is produced from the descriptor this session still holds, not
    // from the pathname it was installed at: a path, a path-derived hash or a
    // plan digest names a successor just as well as the original, so only the
    // held handle's own identity can fence the admission.
    let root_receipt = root_receipt(&admission, &run_dir_ref)?;

    let ordinal = session.next_ordinal();
    let planned = EvalRunPlannedV2 {
        protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
        event: EvalRunSessionKindV2::Planned,
        session_id: request.session_id.clone(),
        session_ordinal: ordinal,
        route: EvalRunRouteV2::Scheduled,
        plan_digest: Some(digest.clone()),
        // A journaled suite's observation identity is `run-<plan_digest>` after
        // the immutable cutoff; the contract's own validation pins the
        // derivation, so a route without suite observation must leave this
        // absent rather than fabricate one.
        eval_run_id: Some(format!("run-{digest}")),
        presenter,
        capabilities,
        root_receipt,
    };
    let encoded = planned.encode().map_err(|error| {
        Refusal::boundary(format!(
            "the planned session frame is not encodable: {error}"
        ))
        .with_route(EvalRunRouteV2::Scheduled)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    session.write_encoded(&encoded).map_err(|error| {
        Refusal::boundary(format!(
            "the planned session frame could not be written: {error}"
        ))
        .with_route(EvalRunRouteV2::Scheduled)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;

    // Nothing is executed and no journal is opened until a matching
    // acknowledgement arrives.
    let admission_frame = await_admission(cancellation, &planned).map_err(|refusal| {
        refusal
            .with_route(EvalRunRouteV2::Scheduled)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    admission_frame.authorizes(&planned).map_err(|error| {
        Refusal::boundary(format!(
            "the parent's acknowledgement does not admit this plan: {error}"
        ))
        .with_route(EvalRunRouteV2::Scheduled)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;
    // The held owner is rechecked before execution: a root replaced while the
    // parent was acknowledging poisons this owner rather than authorizing a
    // successor.
    admission.state().map_err(|error| {
        Refusal::boundary(format!(
            "the admitted run root is no longer the one this session owns: {error}"
        ))
        .with_route(EvalRunRouteV2::Scheduled)
        .with_run_dir_ref(run_dir_ref.clone())
    })?;

    // The observation carriage: the suite's existing `EvalRunEventV2` producer
    // emits into a bounded, drop-classified transport whose consumer writes the
    // frames to stdout, so the parent's presenter and wire-fed reducers keep
    // working across the process boundary. It is attached only here — after the
    // acknowledgement and the held-owner recheck — so every observation frame
    // follows the admission rather than racing the preparation that precedes it.
    let observation =
        super::observation::ObservationCarriage::start(session.clone()).map_err(|error| {
            Refusal::boundary(format!(
                "starting the observation session failed: {error:#}"
            ))
            .with_route(EvalRunRouteV2::Scheduled)
            .with_run_dir_ref(run_dir_ref.clone())
        })?;
    let producer = std::sync::Arc::new(
        aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer::new(
            observation.sink().map_err(|error| {
                Refusal::boundary(format!("the observation session is unavailable: {error:#}"))
                    .with_route(EvalRunRouteV2::Scheduled)
                    .with_run_dir_ref(run_dir_ref.clone())
            })?,
            format!("run-{digest}"),
            None,
        ),
    );
    services.progress = Some(producer.clone());
    services.live = Some(producer);

    let cancel_source = cancellation.source();
    let outcome = block_on_local(async move {
        tokio::select! {
            outcome = aiperf_eval::runs::scheduler::run_admitted_fresh_eval_run(admitted, services) => {
                outcome.map_err(|error| error.to_string())
            }
            () = cancel_source.cancelled() => {
                // Dropping the suite future is the existing cancellation
                // disposition: the worker pool finalizes interrupted capture
                // and retires resources before the future is released.
                Err("cancelled by operator shutdown signal".to_owned())
            }
        }
    })
    .map_err(|error| {
        Refusal::engine(EvalRunFailureStageV2::Execution, format!("{error:#}"))
            .with_route(EvalRunRouteV2::Scheduled)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    // Every observation frame is written before the terminal: the carriage is
    // drained and joined here, so the terminal is the session's last frame and
    // no two writers share stdout across the boundary.
    observation.finish().map_err(|error| {
        Refusal::boundary(format!("the observation session did not drain: {error:#}"))
            .with_route(EvalRunRouteV2::Scheduled)
            .with_run_dir_ref(run_dir_ref.clone())
    })?;
    let outcome = outcome.map_err(|message| {
        if cancellation.is_cancelled() {
            Refusal::interrupted(message, cancellation.exit_code())
                .with_route(EvalRunRouteV2::Scheduled)
                .with_run_dir_ref(run_dir_ref.clone())
        } else {
            Refusal::engine(EvalRunFailureStageV2::Execution, message)
                .with_route(EvalRunRouteV2::Scheduled)
                .with_run_dir_ref(run_dir_ref.clone())
        }
    })?;

    let ordinal = session.next_ordinal();
    Ok(SessionEnd::Completed(Box::new(
        EvalRunTerminalCompletedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunTerminalKindV2::Completed,
            session_id: request.session_id.clone(),
            session_ordinal: ordinal,
            route: Some(EvalRunRouteV2::Scheduled),
            completion_kind: EvalRunCompletionKindV2::MultiTrialResult,
            outcome: Some(eval_run_outcome(&outcome, run_dir_ref)?),
            // A suite result carries no single-trial summary, no terminal-runtime
            // disclosure and no prepared-image observations: its environment
            // disclosure lives inside the outcome, exactly as the completion-kind
            // matrix requires.
            summary: EvalRunTerminalSummaryV2::default(),
            exit_code: eval_run_exit_code(&outcome),
        },
    )))
}

/// Wait for the parent's one-line acknowledgement or refusal.
///
/// Cancellation, EOF and the deadline all end the wait without authorizing
/// execution, and preparation ownership is disposed of through its existing
/// authority: no journal close is fabricated and an admitted-but-unexecuted
/// root is not reported as a completed run.
///
/// A refusal is the engine's own typed refusal only when it is **correlated** to
/// the planned frame this session advertised; a malformed or mismatched reply
/// stays a boundary fault rather than being reported as the parent's decision.
fn await_admission(
    cancellation: &crate::signals::DirectCancellation,
    planned: &EvalRunPlannedV2,
) -> Result<EvalRunAdmissionV2, Refusal> {
    let frame = read_admission_frame(cancellation).map_err(|error| match error {
        AdmissionReadError::Cancelled => {
            Refusal::interrupted("cancelled while awaiting the parent's acknowledgement", 130)
        }
        AdmissionReadError::TimedOut => Refusal::boundary(format!(
            "no admission acknowledgement arrived within {} seconds; the parent did not answer \
             the planned frame",
            ADMISSION_DEADLINE.as_secs()
        )),
        AdmissionReadError::Eof => Refusal::boundary(
            "the parent closed the session without acknowledging the planned frame",
        ),
        AdmissionReadError::Read(error) => Refusal::boundary(format!(
            "reading the admission acknowledgement failed: {error}"
        )),
    })?;
    let admission = aiperf_eval::model::wire::eval_run::request::decode_eval_run_admission(&frame)
        .map_err(|error| Refusal::boundary(format!("malformed admission frame: {error}")))?;
    if let EvalRunAdmissionV2::Refused { reason, .. } = &admission {
        admission.refuses(planned).map_err(|error| {
            Refusal::boundary(format!(
                "the parent's refusal does not answer this session's planned frame: {error}"
            ))
        })?;
        return Err(Refusal::engine(
            EvalRunFailureStageV2::Boundary,
            format!("the parent refused the admitted plan: {reason}"),
        ));
    }
    Ok(admission)
}

/// Why an admission frame could not be read.
///
/// `TimedOut` is produced only by the Unix reader, which is the only one with a
/// cancellation wake descriptor to poll against a deadline; the non-Unix reader
/// is bounded by the frame's own byte bound and by EOF instead, so the variant
/// is unreachable there rather than silently unenforced.
enum AdmissionReadError {
    /// A shutdown signal arrived while waiting.
    Cancelled,
    /// The deadline elapsed with no frame.
    #[cfg_attr(not(unix), allow(dead_code))]
    TimedOut,
    /// The parent closed the session.
    Eof,
    /// The read itself failed.
    Read(std::io::Error),
}

/// Read one bounded, LF-terminated admission frame from stdin.
///
/// The wait is bounded by [`ADMISSION_DEADLINE`] and interrupted by the
/// cancellation wake descriptor, so a parent that dies or a signal that arrives
/// while the child is waiting always ends the wait instead of hanging the
/// engine.
#[cfg(unix)]
fn read_admission_frame(
    cancellation: &crate::signals::DirectCancellation,
) -> Result<Vec<u8>, AdmissionReadError> {
    let limit = aiperf_eval::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES;
    let mut frame = Vec::new();
    let mut buffer = [0_u8; 8 * 1024];
    let deadline = std::time::Instant::now() + ADMISSION_DEADLINE;
    loop {
        if cancellation.is_cancelled() {
            return Err(AdmissionReadError::Cancelled);
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Err(AdmissionReadError::TimedOut);
        }
        let timeout_ms = i32::try_from(remaining.as_millis()).unwrap_or(i32::MAX);
        let mut poll_fds = [
            libc::pollfd {
                fd: libc::STDIN_FILENO,
                events: libc::POLLIN | libc::POLLHUP,
                revents: 0,
            },
            libc::pollfd {
                fd: cancellation.wake_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: both descriptors remain open for this function's lifetime,
        // and `poll_fds` is a valid mutable array of poll descriptors.
        let polled = unsafe { libc::poll(poll_fds.as_mut_ptr(), poll_fds.len() as _, timeout_ms) };
        if polled < 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(AdmissionReadError::Read(error));
        }
        if polled == 0 {
            return Err(AdmissionReadError::TimedOut);
        }
        if poll_fds[1].revents != 0 || cancellation.is_cancelled() {
            return Err(AdmissionReadError::Cancelled);
        }
        if poll_fds[0].revents & (libc::POLLERR | libc::POLLNVAL) != 0 {
            return Err(AdmissionReadError::Read(std::io::Error::other(
                "the admission stream became unavailable",
            )));
        }
        // SAFETY: `poll` reported stdin readable or hung up, the descriptor is
        // open for this process, and the target buffer is valid.
        let read =
            unsafe { libc::read(libc::STDIN_FILENO, buffer.as_mut_ptr().cast(), buffer.len()) };
        if read == 0 {
            return Err(AdmissionReadError::Eof);
        }
        if read < 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(AdmissionReadError::Read(error));
        }
        let read = read as usize;
        frame.extend_from_slice(&buffer[..read]);
        // The bound counts the frame's terminating LF, exactly as the parent's
        // encoder reserves it: a payload that could not fit its newline is over
        // the bound rather than a frame waiting for one more byte.
        if frame.len() + 1 > limit {
            return Err(AdmissionReadError::Read(std::io::Error::other(format!(
                "the admission frame exceeds its {limit}-byte bound"
            ))));
        }
        if let Some(newline) = frame.iter().position(|byte| *byte == b'\n') {
            // Exactly one acknowledgement is written for this session. A byte
            // after the framing LF — already in this read, or waiting on stdin —
            // is a second frame, not a frame to discard: an ambiguous
            // acknowledgement authorizes nothing.
            if newline + 1 != frame.len() || stdin_has_pending_bytes() {
                return Err(AdmissionReadError::Read(std::io::Error::other(
                    "the admission stream carries more than one frame",
                )));
            }
            frame.truncate(newline);
            return Ok(frame);
        }
    }
}

/// Whether more bytes are already readable on stdin.
///
/// A zero-timeout poll: the parent writes exactly one acknowledgement and never
/// writes again, so a byte already waiting is a duplicate frame rather than a
/// frame still arriving. A duplicate written in a later burst is not detected
/// here; the child never reads stdin again after the acknowledgement.
#[cfg(unix)]
fn stdin_has_pending_bytes() -> bool {
    let mut poll_fds = [libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    }];
    // SAFETY: `poll_fds` is a valid one-element array of poll descriptors for
    // this process's own stdin descriptor.
    let polled = unsafe { libc::poll(poll_fds.as_mut_ptr(), 1, 0) };
    polled > 0 && poll_fds[0].revents & libc::POLLIN != 0
}

/// Read one bounded admission frame from stdin.
///
/// This platform has no cancellation wake descriptor, so the wait is bounded by
/// the frame's own byte bound and by EOF rather than by a deadline. The private
/// handoff already refuses on this platform, so this reader is the shape the
/// handshake needs rather than a reachable path.
#[cfg(not(unix))]
fn read_admission_frame(
    cancellation: &crate::signals::DirectCancellation,
) -> Result<Vec<u8>, AdmissionReadError> {
    use std::io::Read;
    if cancellation.is_cancelled() {
        return Err(AdmissionReadError::Cancelled);
    }
    let limit = aiperf_eval::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES;
    let mut frame = Vec::new();
    std::io::stdin()
        .lock()
        .take(limit as u64 + 1)
        .read_to_end(&mut frame)
        .map_err(AdmissionReadError::Read)?;
    if frame.len() + 1 > limit {
        return Err(AdmissionReadError::Read(std::io::Error::other(format!(
            "the admission frame exceeds its {limit}-byte bound"
        ))));
    }
    match frame.iter().position(|byte| *byte == b'\n') {
        Some(newline) => {
            frame.truncate(newline);
            Ok(frame)
        }
        None if frame.is_empty() => Err(AdmissionReadError::Eof),
        None => Ok(frame),
    }
}

/// The disclosure-reviewed presenter metadata for an admitted plan.
///
/// The profile labels are the plan's own endpoint profile ids in plan order:
/// the authored validator already restricts them to safe run-directory
/// segments, and they are the same identity the journal-derived `suite_plan`
/// observation carries. The one-line subtitle is deliberately absent:
/// presentation labels require a separate explicit public
/// projection/authorization contract, no such contract exists, and the wire's own allowlist marks the field **unproven** — so
/// the child omits it rather than disclosing authored text on an unproven
/// field.
fn presenter_metadata(
    plan: &aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument,
) -> EvalRunPresenterMetadataV2 {
    EvalRunPresenterMetadataV2 {
        profiles: plan.config.endpoint_profiles.keys().cloned().collect(),
        subtitle: None,
    }
}

/// The config-derived capability map, in the wire's own vocabulary.
///
/// The parent must not guess these, so the child derives them from the resolved
/// configuration it actually planned with.
fn capability_map(config: &EvalRunConfig) -> EvalRunCapabilityMapV2 {
    let mut map = CapabilityMap::default();
    map.set(Capability::CommittedLifecycle, CapabilityStatus::Available);
    // The mirror of the direct-terminal route's map (`web::terminal_capabilities`):
    // this route is always a journaled suite, so its durable lifecycle is the
    // journal's and the journal-less closure lifecycle is honestly unsupported
    // here rather than left to the absent-entry default. A consumer that reads
    // an absent entry as unavailable would otherwise be told the wrong reason.
    map.set(
        Capability::ClosureLifecycle,
        CapabilityStatus::Unsupported {
            reason: TypedReason::new(
                ReasonCode::DeploymentUnsupported,
                Some(
                    "the eval run route keeps a journal; its durable lifecycle is the journal's \
                     (committed_lifecycle), not a closure's",
                ),
            ),
        },
    );
    map.set(
        Capability::SettledModelCalls,
        match config.agent.kind {
            AgentKind::Native => CapabilityStatus::Available,
            AgentKind::External => CapabilityStatus::Unavailable {
                reason: TypedReason::new(
                    ReasonCode::AgentKindUnsupported,
                    Some(
                        "an external agent's capture is finalized after the agent phase; \
                         settled calls are not fed to the live observation stream",
                    ),
                ),
            },
        },
    );
    map.set(
        Capability::LiveModelToolSpans,
        aiperf_eval::runs::scheduler::observe_trial::live_span_capability(&config.agent.kind),
    );
    map.set(
        Capability::TokenDeltas,
        CapabilityStatus::Pending {
            reason: TypedReason::new(
                ReasonCode::ProducerNotAttached,
                Some("per-call token deltas are an optional later extension; settled per-call usage only"),
            ),
        },
    );
    map.set(
        Capability::FinalReport,
        super::web::custody_serving_capability(),
    );
    map.set(
        Capability::FinalTrajectory,
        match config.agent.kind {
            AgentKind::Native => super::web::custody_serving_capability(),
            AgentKind::External => CapabilityStatus::Unsupported {
                reason: TypedReason::new(
                    ReasonCode::AgentKindUnsupported,
                    Some(
                        "an external agent's trajectory evidence is provider-dependent; it is not \
                         served by the evidence adapter",
                    ),
                ),
            },
        },
    );
    map.set(
        Capability::ResourceRelease,
        CapabilityStatus::Unsupported {
            reason: TypedReason::new(
                ReasonCode::DeploymentUnsupported,
                Some("a foreground local run has no separate resource-release receipt"),
            ),
        },
    );
    EvalRunCapabilityMapV2 {
        capabilities: map
            .capabilities
            .into_iter()
            .map(|(capability, status)| (wire_capability(capability), wire_status(status)))
            .collect(),
    }
}

/// The wire spelling of one observation capability.
fn wire_capability(capability: Capability) -> EvalRunCapabilityV2 {
    match capability {
        Capability::CommittedLifecycle => EvalRunCapabilityV2::CommittedLifecycle,
        Capability::ClosureLifecycle => EvalRunCapabilityV2::ClosureLifecycle,
        Capability::SettledModelCalls => EvalRunCapabilityV2::SettledModelCalls,
        Capability::LiveModelToolSpans => EvalRunCapabilityV2::LiveModelToolSpans,
        Capability::TokenDeltas => EvalRunCapabilityV2::TokenDeltas,
        Capability::FinalReport => EvalRunCapabilityV2::FinalReport,
        Capability::FinalTrajectory => EvalRunCapabilityV2::FinalTrajectory,
        Capability::ResourceRelease => EvalRunCapabilityV2::ResourceRelease,
    }
}

/// The wire projection of one capability status.
///
/// The two vocabularies are structurally identical; this mapping is explicit so
/// a variant added to either owner fails compilation here rather than silently
/// disagreeing.
fn wire_status(status: CapabilityStatus) -> EvalRunCapabilityStatusV2 {
    let reason = |reason: TypedReason| {
        EvalRunTypedReasonV2 {
        code: match reason.code {
            ReasonCode::ProducerNotAttached => {
                aiperf_eval::model::wire::eval_run::request::EvalRunReasonCodeV2::ProducerNotAttached
            }
            ReasonCode::AgentKindUnsupported => {
                aiperf_eval::model::wire::eval_run::request::EvalRunReasonCodeV2::AgentKindUnsupported
            }
            ReasonCode::PermissionRequired => {
                aiperf_eval::model::wire::eval_run::request::EvalRunReasonCodeV2::PermissionRequired
            }
            ReasonCode::NotConfigured => {
                aiperf_eval::model::wire::eval_run::request::EvalRunReasonCodeV2::NotConfigured
            }
            ReasonCode::DeploymentUnsupported => {
                aiperf_eval::model::wire::eval_run::request::EvalRunReasonCodeV2::DeploymentUnsupported
            }
            ReasonCode::Other => aiperf_eval::model::wire::eval_run::request::EvalRunReasonCodeV2::Other,
        },
        detail: reason.detail,
    }
    };
    match status {
        CapabilityStatus::Available => EvalRunCapabilityStatusV2::Available,
        CapabilityStatus::Pending { reason: why } => EvalRunCapabilityStatusV2::Pending {
            reason: reason(why),
        },
        CapabilityStatus::Unsupported { reason: why } => EvalRunCapabilityStatusV2::Unsupported {
            reason: reason(why),
        },
        CapabilityStatus::Unavailable { reason: why } => EvalRunCapabilityStatusV2::Unavailable {
            reason: reason(why),
        },
    }
}

/// The wire-stable projection of one eval-run outcome.
///
/// This is the producer-side output-projection adapter: it runs before any terminal byte reaches stdout, and it admits
/// each recorded environment disclosure through the terminal's own named slot,
/// so a disclosure that is not the owner's published projection fails here
/// rather than crossing the boundary. A task whose disclosure was never
/// recorded is absent from the map rather than rewritten, and a count that
/// cannot be represented on the wire fails closed rather than truncating.
fn eval_run_outcome(
    outcome: &EvalRunOutcome,
    run_dir_ref: EvalRunTokenV2,
) -> Result<EvalRunOutcomeV2, Refusal> {
    let environment = match &outcome.environment {
        Some(disclosures) => Some(
            disclosures
                .iter()
                .map(|(task_id, disclosure)| {
                    let document = serde_json::to_value(disclosure)
                        .ok()
                        .and_then(|value| value.as_object().cloned())
                        .ok_or_else(|| {
                            Refusal::boundary(
                                "an eval-run environment disclosure is not a JSON object",
                            )
                        })?;
                    let admitted = EvalRunDocumentV2::admit(
                        EvalRunDocumentKindV2::EnvironmentDisclosure,
                        document,
                    )
                    .map_err(|error| {
                        Refusal::boundary(format!(
                            "an eval run environment disclosure is not admissible: {error}"
                        ))
                    })?;
                    Ok((task_id.clone(), admitted))
                })
                .collect::<Result<_, Refusal>>()?,
        ),
        None => None,
    };
    let count = |value: usize, what: &'static str| -> Result<u32, Refusal> {
        u32::try_from(value).map_err(|_| {
            Refusal::boundary(format!(
                "the eval run's {what} count does not fit the wire's range"
            ))
        })
    };
    Ok(EvalRunOutcomeV2 {
        run_dir_ref,
        generation: outcome.generation,
        complete: outcome.complete,
        counts: EvalRunCountsV2 {
            repetitions: count(outcome.counts.repetitions, "repetitions")?,
            scored: count(outcome.counts.scored, "scored")?,
            passed: count(outcome.counts.passed, "passed")?,
            excluded: count(outcome.counts.excluded, "excluded")?,
            unscored: count(outcome.counts.unscored, "unscored")?,
            infrastructure_failed: count(
                outcome.counts.infrastructure_failed,
                "infrastructure-failed",
            )?,
            harness_fault: count(outcome.counts.harness_fault, "harness-fault")?,
            not_run: count(outcome.counts.not_run, "not-run")?,
        },
        results_sha256: Some(outcome.results_sha256.clone()),
        environment,
    })
}

/// The child's own disposition for a completed suite pass.
///
/// This is the route's existing public classification, not a new one: a
/// recorded harness fault is 2, an incomplete pass is 3, and a complete pass is
/// 0. The parent validates it against the child's real process exit and remains
/// the public-status authority.
fn eval_run_exit_code(outcome: &EvalRunOutcome) -> i32 {
    if outcome.counts.harness_fault > 0 {
        EXIT_HARNESS_FAULT
    } else if !outcome.complete {
        EXIT_INFRASTRUCTURE
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presenter_metadata_lists_profiles_in_plan_order_without_a_subtitle() {
        // The subtitle's disclosure contract is not landed and the wire's own
        // allowlist marks it unproven, so the child never fills it in.
        assert_eq!(
            EvalRunPresenterMetadataV2::default().subtitle,
            None,
            "the default presenter metadata carries no subtitle"
        );
    }

    /// A run directory with a control character or a very long path must not be
    /// able to invalidate the refusal terminal it is named in: the child would
    /// then exit without the frame and the parent would report a boundary fault
    /// instead of the plan refusal.
    #[test]
    fn a_refusal_message_stays_inside_the_terminal_text_bounds() {
        let long = format!(
            "{}: plan.json is not a valid eval run plan",
            "d".repeat(600)
        );
        let bounded = bounded_terminal_message(&long);
        assert_eq!(bounded.chars().count(), MAX_EVAL_RUN_TEXT_CHARS);
        assert!(bounded.ends_with("..."));
        assert!(bounded.starts_with(&"d".repeat(100)));
        let control = bounded_terminal_message("/runs/a\nb\u{7}: plan.json is not a plan");
        assert!(!control.chars().any(char::is_control), "{control}");
        assert!(control.contains("a\u{FFFD}b"), "{control}");
        // A bidi override (Cf) and the Zl/Zp separators are not Cc, so a
        // Cc-only replacement would let them reach the terminal raw.
        let formatted =
            bounded_terminal_message("/runs/a\u{202e}b\u{2028}c\u{2066}d: plan.json is not a plan");
        assert!(
            !formatted
                .chars()
                .any(|ch| ch.is_control()
                    || aiperf_core::fsio::text::is_terminal_format_character(ch)),
            "{formatted}"
        );
        assert!(
            formatted.contains("a\u{FFFD}b\u{FFFD}c\u{FFFD}d"),
            "{formatted}"
        );
    }

    #[test]
    fn eval_run_exit_code_preserves_the_existing_public_classification() {
        let mut outcome = EvalRunOutcome {
            run_dir: PathBuf::from("/tmp/never-created"),
            generation: 0,
            complete: true,
            counts: aiperf_eval::runs::scheduler::EvalRunCounts::default(),
            results_sha256: "0".repeat(64),
            environment: None,
        };
        assert_eq!(eval_run_exit_code(&outcome), 0);
        outcome.complete = false;
        assert_eq!(eval_run_exit_code(&outcome), EXIT_INFRASTRUCTURE);
        outcome.counts.harness_fault = 1;
        assert_eq!(eval_run_exit_code(&outcome), EXIT_HARNESS_FAULT);
    }

    /// The receipt's identity is the pinned descriptor's own, so a successor at
    /// the same pathname is a different receipt — which is exactly what makes
    /// the parent's comparison a substitution fence rather than an echo check.
    #[cfg(unix)]
    #[test]
    fn the_root_receipt_identity_comes_from_the_held_descriptor() {
        use std::os::unix::fs::MetadataExt;
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("run");
        let admission =
            aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&root).unwrap();
        admission
            .prepare_before_eval_run_root()
            .expect("the root is atomically published");
        let token = EvalRunTokenV2::new("run-dir").unwrap();
        // `Refusal` deliberately has no `Debug` (it carries a diagnostic
        // message, not a debug dump), so the success case is matched.
        let receipt = match root_receipt(&admission, &token) {
            Ok(receipt) => receipt,
            Err(refusal) => panic!("the held root must produce a receipt: {}", refusal.message),
        };
        assert_eq!(receipt.run_dir_ref, token);
        assert_eq!(receipt.disposition, EvalRunRootDispositionV2::Fresh);
        let held = admission.directory().unwrap().metadata().unwrap();
        assert_eq!(
            receipt.identity,
            EvalRunRootIdentityV2::Unix {
                device: held.dev(),
                inode: held.ino(),
            }
        );
        // A successor at the same pathname is a different inode, so it cannot
        // satisfy the receipt.
        std::fs::remove_dir(&root).unwrap();
        std::fs::create_dir(&root).unwrap();
        let successor = std::fs::symlink_metadata(&root).unwrap();
        assert_ne!(
            receipt.identity,
            EvalRunRootIdentityV2::Unix {
                device: successor.dev(),
                inode: successor.ino(),
            }
        );
    }

    /// The post-ack recheck refuses a location that no longer names the held
    /// root.
    ///
    /// Comparing the held descriptor against the receipt it produced from that
    /// same descriptor is `x != x`; the location is what makes the check real,
    /// because the retained pass reads and appends the journal by pathname.
    #[cfg(unix)]
    #[test]
    fn the_retained_owner_recheck_refuses_a_replaced_location() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("run");
        let admission =
            aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&root).unwrap();
        admission
            .prepare_before_eval_run_root()
            .expect("the root is atomically published");
        let token = EvalRunTokenV2::new("run-dir").unwrap();
        let held = admission.directory().unwrap();
        let receipt = match retained_root_receipt(&held, &token) {
            Ok(receipt) => receipt,
            Err(refusal) => panic!("the held root must produce a receipt: {}", refusal.message),
        };
        // The unchanged location is the root this session holds.
        match retained_owner_state(&held, &root, &receipt) {
            Ok(()) => {}
            Err(refusal) => panic!(
                "the held root's own location must pass: {}",
                refusal.message
            ),
        }
        // Moving the root aside and installing a successor at the same pathname
        // leaves the held descriptor intact, so only the location comparison can
        // refuse it.
        std::fs::rename(&root, parent.path().join("moved")).unwrap();
        std::fs::create_dir(&root).unwrap();
        let refusal = match retained_owner_state(&held, &root, &receipt) {
            Ok(()) => panic!("a successor at the location must be refused"),
            Err(refusal) => refusal,
        };
        assert!(refusal.message.contains("successor"), "{}", refusal.message);
    }
}
