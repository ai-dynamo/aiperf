// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `EvalRunTerminalV2`: the eval execution terminal, the last frame a
//! foreground `aiperf eval run|resume|regrade` child writes to stdout.
//!
//! Stdout carries only bounded protocol frames: the existing
//! [`EvalRunEventV2`](crate::model::wire::eval_run::event) observations, the session
//! admission frames, and exactly one terminal envelope. Nothing follows the
//! terminal, and a crash or partial frame may prevent one — EOF or exit zero
//! alone is not success, so the parent validates terminal identity and
//! process-exit agreement before it claims completed execution.
//!
//! The terminal is not proof that the parent-owned report, export, upload,
//! cleanup or observation-closure work succeeded: those stay distinct facts
//! the parent owns after it accepts this frame.
//!
//! # What it carries
//!
//! - [`EvalRunTerminalCompletedV2`] carries the wire-stable projection of the
//!   route's outcome ([`EvalRunOutcomeV2`]) plus the inputs the parent needs to
//!   assemble its summary, report, export and upload tail
//!   ([`EvalRunTerminalSummaryV2`]).
//! - [`EvalRunTerminalFailureV2`] carries a typed failure for admission,
//!   preparation, execution or process-boundary faults, preserving the public
//!   failure classification instead of reducing it to stderr text or one
//!   generic status.
//!
//! Leases, providers and other live runtime handles are never serialized to
//! reach completeness; a route that has none leaves the corresponding field
//! absent, and absence stays absence.
//!
//! # Report documents
//!
//! The single-trial summary, eval run environment disclosure, terminal runtime
//! disclosure and prepared-image observations keep their owning document
//! contracts in `aiperf-eval-trial`, `aiperf-eval-scheduler::plan`, terminal
//! identity and `aiperf-eval-trial`'s `images`. They are carried here in bounded,
//! explicitly named [`EvalRunDocumentV2`] slots rather than re-typed, because
//! re-typing a published document in this crate would create a second source
//! of truth for it.
//!
//! **Being present in an owner-private run directory is not permission to put
//! content on the protocol.** The run directory is private artifact storage
//! with its own owner-only, no-follow and descriptor-relative custody rules;
//! the wire goes to a parent that forwards diagnostics and serves a browser
//! projection, which is a different trust boundary with a different audience
//! and no equivalent custody rules. So a slot is not a passthrough: each one is
//! **admitted** through [`EvalRunDocumentV2::admit`], which refuses anything
//! that is not the owning contract's admitted output projection.
//!
//! The envelope owner enforces what it can prove mechanically:
//!
//! - a closed slot vocabulary ([`EvalRunDocumentKindV2`]), so an unknown or
//!   misspelled slot is refused;
//! - a closed **top-level key set** per slot, so the slot cannot become an open
//!   catch-all payload that smuggles a sensitive leaf through an otherwise
//!   strict envelope;
//! - the owning contract's schema marker, so an unknown document schema is a
//!   typed failure rather than an empty fallback;
//! - byte, key-count and nesting bounds, and the route-required presence rules
//!   on the terminal;
//! - the whole-frame bound, which a slot's own bound never overrides.
//!
//! What the envelope owner cannot prove is the *inside* of a document whose
//! schema it does not own: nested values remain the producing/consuming
//! adapter's responsibility, validated through the canonical owner and pinned
//! to the published product projection. Secret-bearing original material must
//! never be projected into a slot at all — it belongs to the private handoff.
//! A document that cannot be expressed as its owner's admitted projection must
//! not cross this boundary; there is no fallback slot for it.
//!
//! # Strictness and bounds
//!
//! Every struct is `deny_unknown_fields`, the `event` discriminator is a
//! closed vocabulary, `protocol_version` is checked before the payload, and
//! the frame obeys
//! [`MAX_EVAL_RUN_EVENT_FRAME_BYTES`](crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES)
//! — the same bound the observation frames use, reused rather than re-derived.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::model::wire::eval_run::event::{
    EvalRunCountsV2, MAX_EVAL_RUN_ID_CHARS, MAX_EVAL_RUN_TEXT_CHARS,
};
use crate::model::wire::eval_run::request::{
    EVAL_RUN_REQUEST_PROTOCOL_VERSION, EvalRunRouteV2, EvalRunTokenV2, MAX_EVAL_RUN_DOCUMENT_BYTES,
    MAX_EVAL_RUN_DOCUMENT_DEPTH, MAX_EVAL_RUN_PATH_CHARS,
};

/// Whether `character` is unsafe in terminal-bound text: a control character
/// or a terminal format character (Cf/Zl/Zp).
///
/// `char::is_control` is Cc only, so it would let a bidi override (U+202E and
/// the rest of Cf) reorder the rendered line, and U+2028/U+2029 (Zl/Zp) split
/// it for a line-oriented reader, without either being rejected here.
fn is_terminal_unsafe(character: char) -> bool {
    character.is_control() || aiperf_core::fsio::text::is_terminal_format_character(character)
}

/// Validate one session-frame identity string's documented bound.
fn validate_session_name(what: &'static str, value: &str) -> Result<(), EvalRunTerminalError> {
    if value.is_empty()
        || value.chars().count() > MAX_EVAL_RUN_ID_CHARS
        || value.chars().any(is_terminal_unsafe)
    {
        return Err(EvalRunTerminalError::InvalidText { what });
    }
    Ok(())
}

/// The closed `event` vocabulary of the eval terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunTerminalKindV2 {
    /// The route reached its terminal.
    Completed,
    /// The route failed, or the process boundary did.
    Failed,
}

/// The eval execution terminal: exactly one per session, last on stdout.
///
/// Every variant struct is individually strictly decodable (`Deserialize` with
/// `deny_unknown_fields`), but this union stays encode-only: untagged
/// deserialization would try variants in order rather than honor the
/// discriminator, so a reader dispatches on the envelope's `event` kind first
/// and then decodes the one matching struct with [`decode_eval_run_terminal`].
/// One run's terminal frame. A completed terminal carries the whole outcome
/// and summary projection while a failure carries a classification; boxing
/// would spread an allocation through every decode of a frame that is read
/// exactly once per session.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum EvalRunTerminalV2 {
    /// The route reached its terminal.
    Completed(EvalRunTerminalCompletedV2),
    /// The route or the process boundary failed.
    Failed(EvalRunTerminalFailureV2),
}

impl EvalRunTerminalV2 {
    /// The terminal's closed kind discriminator.
    #[must_use]
    pub const fn kind(&self) -> EvalRunTerminalKindV2 {
        match self {
            Self::Completed(terminal) => terminal.event,
            Self::Failed(terminal) => terminal.event,
        }
    }

    /// The frame's declared protocol version.
    #[must_use]
    pub const fn protocol_version(&self) -> u32 {
        match self {
            Self::Completed(terminal) => terminal.protocol_version,
            Self::Failed(terminal) => terminal.protocol_version,
        }
    }

    /// This frame's ordinal in the child-to-parent session stream.
    #[must_use]
    pub const fn session_ordinal(&self) -> u64 {
        match self {
            Self::Completed(terminal) => terminal.session_ordinal,
            Self::Failed(terminal) => terminal.session_ordinal,
        }
    }

    /// The invocation identity this session echoes from its request.
    #[must_use]
    pub fn session_id(&self) -> &str {
        match self {
            Self::Completed(terminal) => &terminal.session_id,
            Self::Failed(terminal) => &terminal.session_id,
        }
    }

    /// The resolved route, when one was established before the terminal.
    ///
    /// Absent for a nonexecuting synthesis or prepare-only completion, which
    /// resolves no execution route, and for a failure that occurred before
    /// route resolution.
    #[must_use]
    pub const fn route(&self) -> Option<EvalRunRouteV2> {
        match self {
            Self::Completed(terminal) => terminal.route,
            Self::Failed(terminal) => terminal.route,
        }
    }

    /// The child's own exit disposition for this route.
    ///
    /// The parent validates this against the child's real process exit and
    /// remains the public-status authority; a disagreement never authorizes a
    /// completed claim.
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Completed(terminal) => terminal.exit_code,
            Self::Failed(terminal) => terminal.exit_code,
        }
    }

    /// Validate this terminal's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunTerminalError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunTerminalError> {
        if self.protocol_version() != EVAL_RUN_REQUEST_PROTOCOL_VERSION {
            return Err(EvalRunTerminalError::UnsupportedVersion {
                found: Some(u64::from(self.protocol_version())),
            });
        }
        match self {
            Self::Completed(terminal) => terminal.validate(),
            Self::Failed(terminal) => terminal.validate(),
        }
    }

    /// Serialize this terminal as one bounded `EvalRunTerminalV2` frame.
    ///
    /// # Errors
    ///
    /// [`EvalRunTerminalError`] when the frame violates its rules or exceeds
    /// [`MAX_EVAL_RUN_EVENT_FRAME_BYTES`](crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES).
    pub fn encode(&self) -> Result<String, EvalRunTerminalError> {
        self.validate()?;
        let encoded = serde_json::to_string(self)?;
        // The bound counts the single framing LF the writer appends, exactly as
        // the bounded reader does, so an encoding that only fits without its
        // newline is refused here rather than at the reader.
        let limit = crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES;
        if encoded.len() + 1 > limit {
            return Err(EvalRunTerminalError::Oversize {
                limit,
                actual: encoded.len() + 1,
            });
        }
        Ok(encoded)
    }
}

/// The closed completion-kind discriminator of a completed terminal.
///
/// Route alone cannot distinguish a retained verifier pass from retained
/// original-result re-emission, so the terminal names its completion kind and
/// the required-slot rules follow from it. Failure is the failed-terminal arm,
/// never a successful completion kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunCompletionKindV2 {
    /// A journaled suite's result, fresh, resumed or suite-regraded.
    MultiTrialResult,
    /// One ordinary single trial's result.
    SingleTrialResult,
    /// A package-terminal result, including retained original-result
    /// re-emission.
    PackageTerminalResult,
    /// A retained verifier pass over retained evidence: no Agent work.
    RetainedVerificationPass,
    /// A nonexecuting print-config synthesis completion.
    Synthesis,
    /// A prepare-only completion.
    PreparedOnly,
}

impl EvalRunCompletionKindV2 {
    /// Every completion kind, in vocabulary order.
    pub const ALL: [Self; 6] = [
        Self::MultiTrialResult,
        Self::SingleTrialResult,
        Self::PackageTerminalResult,
        Self::RetainedVerificationPass,
        Self::Synthesis,
        Self::PreparedOnly,
    ];

    /// The exact wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MultiTrialResult => "multi_trial_result",
            Self::SingleTrialResult => "single_trial_result",
            Self::PackageTerminalResult => "package_terminal_result",
            Self::RetainedVerificationPass => "retained_verification_pass",
            Self::Synthesis => "synthesis",
            Self::PreparedOnly => "prepared_only",
        }
    }

    /// Resolve a wire spelling, or `None` for an unknown kind.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == value)
    }

    /// Whether this kind carries an execution outcome at all.
    #[must_use]
    pub const fn carries_execution_outcome(self) -> bool {
        matches!(
            self,
            Self::MultiTrialResult
                | Self::SingleTrialResult
                | Self::PackageTerminalResult
                | Self::RetainedVerificationPass
        )
    }
}

/// The completed terminal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTerminalCompletedV2 {
    /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    pub protocol_version: u32,
    /// Always [`EvalRunTerminalKindV2::Completed`].
    pub event: EvalRunTerminalKindV2,
    /// The invocation identity this session echoes from its request.
    pub session_id: String,
    /// This frame's ordinal in the child-to-parent session stream; the
    /// terminal is the last. Distinct from `EvalRunEventV2`'s observation
    /// sequence and from any journal position.
    pub session_ordinal: u64,
    /// The route that completed, absent exactly for a nonexecuting
    /// [`EvalRunCompletionKindV2::Synthesis`] or
    /// [`EvalRunCompletionKindV2::PreparedOnly`] completion.
    ///
    /// An absent route selects only the explicitly requested nonexecuting
    /// synthesis or preparation result handler. It never means any route, a
    /// default suite, permission to run, or permission to assemble execution
    /// reports, and no pseudo-execution route is invented for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<EvalRunRouteV2>,
    /// What kind of result this completion carries.
    pub completion_kind: EvalRunCompletionKindV2,
    /// The wire-stable projection of the route's outcome.
    ///
    /// Present exactly for the kinds that carry an execution outcome; a
    /// nonexecuting synthesis or prepare-only completion carries none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<EvalRunOutcomeV2>,
    /// The inputs the parent needs for its summary/report/export/upload tail.
    pub summary: EvalRunTerminalSummaryV2,
    /// The child's own exit disposition for this route.
    pub exit_code: i32,
}

impl EvalRunTerminalCompletedV2 {
    /// Validate this terminal's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunTerminalError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunTerminalError> {
        if self.event != EvalRunTerminalKindV2::Completed {
            return Err(EvalRunTerminalError::KindMismatch {
                expected: "completed",
            });
        }
        validate_session_name("session id", &self.session_id)?;
        if let Some(outcome) = &self.outcome {
            outcome.validate()?;
        }
        self.summary.validate()?;
        self.validate_completion_slots()
    }

    /// Enforce the completion-kind slot matrix.
    ///
    /// The rules follow the completion kind, not the route alone: a retained
    /// verifier pass carries its own document and no Agent summary, while a
    /// package-terminal result carries the summary, the runtime disclosure and
    /// the image observations. Unknown or incompatible combinations fail
    /// closed.
    fn validate_completion_slots(&self) -> Result<(), EvalRunTerminalError> {
        let kind = self.completion_kind.as_str();
        let single_trial = self.summary.single_trial.is_some();
        let runtime = self.summary.runtime_disclosure.is_some();
        let images = self.summary.prepared_image_observations.is_some();
        let retained_pass = self.summary.retained_verification_pass.is_some();
        let environment = self
            .outcome
            .as_ref()
            .is_some_and(|outcome| outcome.environment.is_some());
        let wall_time = self.summary.external_wall_time_ns.is_some();
        let refuse = |slot: &'static str| EvalRunTerminalError::RefusedSlot { kind, slot };
        let require = |slot: &'static str| EvalRunTerminalError::MissingRequiredSlot { kind, slot };

        if self.completion_kind.carries_execution_outcome() != self.outcome.is_some() {
            return Err(if self.outcome.is_some() {
                refuse("outcome")
            } else {
                require("outcome")
            });
        }
        // The route and the completion kind are two statements about the same
        // result, so a pairing the contract's table does not admit fails closed
        // rather than leaving the parent to reconcile them. A nonexecuting
        // completion carries no route at all: an absent route selects only the
        // requested synthesis or preparation result handler, so a present one
        // would invite the parent to dispatch an execution result instead.
        let admitted_routes: &[EvalRunRouteV2] = match self.completion_kind {
            EvalRunCompletionKindV2::MultiTrialResult => &[EvalRunRouteV2::Scheduled],
            EvalRunCompletionKindV2::SingleTrialResult => &[EvalRunRouteV2::SingleTrial],
            EvalRunCompletionKindV2::PackageTerminalResult => &[
                EvalRunRouteV2::SingleTrial,
                EvalRunRouteV2::RetainedTerminal,
            ],
            EvalRunCompletionKindV2::RetainedVerificationPass => {
                &[EvalRunRouteV2::RetainedTerminal]
            }
            EvalRunCompletionKindV2::Synthesis | EvalRunCompletionKindV2::PreparedOnly => &[],
        };
        match (admitted_routes.is_empty(), self.route) {
            // A nonexecuting completion must leave the route absent.
            (true, Some(route)) => {
                return Err(EvalRunTerminalError::CompletionRouteMismatch {
                    kind,
                    route: route.as_str(),
                });
            }
            (true, None) => {}
            // An executing completion must name the route it produced.
            (false, None) => {
                return Err(EvalRunTerminalError::MissingRequiredSlot {
                    kind,
                    slot: "route",
                });
            }
            (false, Some(route)) if !admitted_routes.contains(&route) => {
                return Err(EvalRunTerminalError::CompletionRouteMismatch {
                    kind,
                    route: route.as_str(),
                });
            }
            (false, Some(_)) => {}
        }
        match self.completion_kind {
            EvalRunCompletionKindV2::MultiTrialResult => {
                if single_trial {
                    return Err(refuse(EvalRunDocumentKindV2::SingleTrialSummary.as_str()));
                }
                if runtime {
                    return Err(refuse(
                        EvalRunDocumentKindV2::TerminalRuntimeDisclosure.as_str(),
                    ));
                }
                if images {
                    return Err(refuse(
                        EvalRunDocumentKindV2::PreparedImageObservations.as_str(),
                    ));
                }
                if retained_pass {
                    return Err(refuse(
                        EvalRunDocumentKindV2::RetainedVerificationPass.as_str(),
                    ));
                }
                Ok(())
            }
            EvalRunCompletionKindV2::SingleTrialResult => {
                if !single_trial {
                    return Err(require(EvalRunDocumentKindV2::SingleTrialSummary.as_str()));
                }
                for (present, slot) in [
                    (environment, "outcome.environment"),
                    (
                        runtime,
                        EvalRunDocumentKindV2::TerminalRuntimeDisclosure.as_str(),
                    ),
                    (
                        images,
                        EvalRunDocumentKindV2::PreparedImageObservations.as_str(),
                    ),
                    (
                        retained_pass,
                        EvalRunDocumentKindV2::RetainedVerificationPass.as_str(),
                    ),
                ] {
                    if present {
                        return Err(refuse(slot));
                    }
                }
                Ok(())
            }
            EvalRunCompletionKindV2::PackageTerminalResult => {
                if !single_trial {
                    return Err(require(EvalRunDocumentKindV2::SingleTrialSummary.as_str()));
                }
                if !runtime {
                    return Err(require(
                        EvalRunDocumentKindV2::TerminalRuntimeDisclosure.as_str(),
                    ));
                }
                if !images {
                    return Err(require(
                        EvalRunDocumentKindV2::PreparedImageObservations.as_str(),
                    ));
                }
                for (present, slot) in [
                    (environment, "outcome.environment"),
                    (
                        retained_pass,
                        EvalRunDocumentKindV2::RetainedVerificationPass.as_str(),
                    ),
                ] {
                    if present {
                        return Err(refuse(slot));
                    }
                }
                Ok(())
            }
            EvalRunCompletionKindV2::RetainedVerificationPass => {
                if !retained_pass {
                    return Err(require(
                        EvalRunDocumentKindV2::RetainedVerificationPass.as_str(),
                    ));
                }
                // No single-trial summary is required or fabricated here, and
                // the pass performs no Agent work.
                for (present, slot) in [
                    (
                        single_trial,
                        EvalRunDocumentKindV2::SingleTrialSummary.as_str(),
                    ),
                    (environment, "outcome.environment"),
                    (
                        runtime,
                        EvalRunDocumentKindV2::TerminalRuntimeDisclosure.as_str(),
                    ),
                    (
                        images,
                        EvalRunDocumentKindV2::PreparedImageObservations.as_str(),
                    ),
                    (wall_time, "summary.external_wall_time_ns"),
                ] {
                    if present {
                        return Err(refuse(slot));
                    }
                }
                Ok(())
            }
            EvalRunCompletionKindV2::Synthesis | EvalRunCompletionKindV2::PreparedOnly => {
                for (present, slot) in [
                    (
                        single_trial,
                        EvalRunDocumentKindV2::SingleTrialSummary.as_str(),
                    ),
                    (environment, "outcome.environment"),
                    (
                        runtime,
                        EvalRunDocumentKindV2::TerminalRuntimeDisclosure.as_str(),
                    ),
                    (
                        images,
                        EvalRunDocumentKindV2::PreparedImageObservations.as_str(),
                    ),
                    (
                        retained_pass,
                        EvalRunDocumentKindV2::RetainedVerificationPass.as_str(),
                    ),
                    (wall_time, "summary.external_wall_time_ns"),
                ] {
                    if present {
                        return Err(refuse(slot));
                    }
                }
                Ok(())
            }
        }
    }
}

/// The wire-stable projection of a route's outcome.
///
/// A suite route projects its `EvalRunOutcome`; an admitted single trial
/// projects the corresponding completion. Absent fields stay absent — an early
/// failure or a route that publishes no `results.jsonl` leaves
/// `results_sha256` absent rather than zero-filled, and an unrecorded
/// environment disclosure stays unrecorded rather than rewritten.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunOutcomeV2 {
    /// The opaque private-binding reference to the run directory.
    ///
    /// Never a path: the parent already holds the location from its own
    /// invocation-local binding table, and no filesystem path is on the
    /// secret-free allowlist.
    pub run_dir_ref: EvalRunTokenV2,
    /// The journal generation this pass wrote.
    pub generation: u32,
    /// Whether every trial reached a non-infrastructure terminal.
    pub complete: bool,
    /// The aggregated counts, in the journal's own buckets.
    pub counts: EvalRunCountsV2,
    /// Lowercase hex SHA-256 of `results.jsonl`, when the route wrote one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results_sha256: Option<String>,
    /// Recorded per-task networks and unenforced requests, when recorded.
    ///
    /// Each value is one task's admitted environment disclosure; a task whose
    /// disclosure was never recorded is absent rather than rewritten.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<BTreeMap<String, EvalRunDocumentV2>>,
}

impl EvalRunOutcomeV2 {
    /// Validate this outcome's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunTerminalError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunTerminalError> {
        if self.run_dir_ref.as_str().is_empty()
            || self.run_dir_ref.as_str().chars().count() > MAX_EVAL_RUN_PATH_CHARS
            || self.run_dir_ref.as_str().chars().any(char::is_control)
        {
            return Err(EvalRunTerminalError::InvalidPath {
                what: "run_dir_ref",
            });
        }
        if let Some(digest) = &self.results_sha256
            && !crate::model::wire::image::is_sha256_hex(digest)
        {
            return Err(EvalRunTerminalError::InvalidDigest {
                what: "results_sha256",
            });
        }
        if let Some(environment) = &self.environment {
            for (task_id, disclosure) in environment {
                if task_id.is_empty()
                    || task_id.chars().count() > MAX_EVAL_RUN_ID_CHARS
                    || task_id.chars().any(char::is_control)
                {
                    return Err(EvalRunTerminalError::InvalidDocumentKey);
                }
                require_slot(
                    EvalRunDocumentKindV2::EnvironmentDisclosure,
                    "outcome.environment",
                    disclosure,
                )?;
            }
        }
        Ok(())
    }
}

/// Require a document to have been admitted for `kind`'s slot.
fn require_slot(
    kind: EvalRunDocumentKindV2,
    slot: &'static str,
    document: &EvalRunDocumentV2,
) -> Result<(), EvalRunTerminalError> {
    if document.kind != kind {
        return Err(EvalRunTerminalError::SlotKindMismatch {
            slot,
            kind: document.kind.as_str(),
        });
    }
    document.validate()
}

/// The inputs the parent needs for its summary, report, export and upload tail.
///
/// Every field is the document the child also publishes into the run
/// directory; a route that produces none leaves it absent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTerminalSummaryV2 {
    /// The single trial's `aiperf.eval.run-summary/1` summary document, when the
    /// route was an ordinary single trial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_trial: Option<EvalRunDocumentV2>,
    /// The terminal runtime disclosure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_disclosure: Option<EvalRunDocumentV2>,
    /// The prepared-image observations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_image_observations: Option<EvalRunDocumentV2>,
    /// The retained verifier pass's own output document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_verification_pass: Option<EvalRunDocumentV2>,
    /// Observed external command wall time, when only external wall time is
    /// known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_wall_time_ns: Option<u64>,
}

impl EvalRunTerminalSummaryV2 {
    /// Validate this summary's bounds.
    ///
    /// # Errors
    ///
    /// [`EvalRunTerminalError`] naming the violated bound.
    pub fn validate(&self) -> Result<(), EvalRunTerminalError> {
        for (kind, slot, document) in [
            (
                EvalRunDocumentKindV2::SingleTrialSummary,
                "summary.single_trial",
                self.single_trial.as_ref(),
            ),
            (
                EvalRunDocumentKindV2::TerminalRuntimeDisclosure,
                "summary.runtime_disclosure",
                self.runtime_disclosure.as_ref(),
            ),
            (
                EvalRunDocumentKindV2::PreparedImageObservations,
                "summary.prepared_image_observations",
                self.prepared_image_observations.as_ref(),
            ),
            (
                EvalRunDocumentKindV2::RetainedVerificationPass,
                "summary.retained_verification_pass",
                self.retained_verification_pass.as_ref(),
            ),
        ] {
            if let Some(document) = document {
                require_slot(kind, slot, document)?;
            }
        }
        Ok(())
    }
}

/// The closed vocabulary of admitted report-document slots.
///
/// Each slot names one owning contract's published output projection. The
/// vocabulary is closed so an unknown or misspelled slot is refused, and each
/// kind declares the owning contract's admitted top-level keys and schema
/// marker so the slot cannot become an open catch-all payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunDocumentKindV2 {
    /// The single trial's `aiperf.eval.run-summary/1` summary document.
    SingleTrialSummary,
    /// One task's suite-plan environment disclosure.
    EnvironmentDisclosure,
    /// The terminal runtime disclosure.
    TerminalRuntimeDisclosure,
    /// The prepared-image observations.
    PreparedImageObservations,
    /// The retained verifier pass's own output document.
    RetainedVerificationPass,
}

impl EvalRunDocumentKindV2 {
    /// Every slot kind, in vocabulary order.
    pub const ALL: [Self; 5] = [
        Self::SingleTrialSummary,
        Self::EnvironmentDisclosure,
        Self::TerminalRuntimeDisclosure,
        Self::PreparedImageObservations,
        Self::RetainedVerificationPass,
    ];

    /// The exact wire spelling of this slot.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleTrialSummary => "single_trial_summary",
            Self::EnvironmentDisclosure => "environment_disclosure",
            Self::TerminalRuntimeDisclosure => "terminal_runtime_disclosure",
            Self::PreparedImageObservations => "prepared_image_observations",
            Self::RetainedVerificationPass => "retained_verification_pass",
        }
    }

    /// Resolve a wire spelling, or `None` for an unknown slot.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == value)
    }

    /// The owning contract's admitted top-level keys.
    ///
    /// A key outside this set is refused: the slot is the owner's published
    /// projection, not a place to add fields.
    #[must_use]
    pub const fn admitted_keys(self) -> &'static [&'static str] {
        match self {
            // The union of the two producers of this document:
            // `finish_task_summary` in the native CLI eval run module and
            // `::external_summary_document` (external). A native trial emits
            // `records_written` and `session_retire_errors` and no
            // `agent_kind`/`external_agent`/`capture`/`model_metrics`; an
            // external trial emits the reverse. Both must be admitted.
            Self::SingleTrialSummary => &[
                "schema_version",
                "scope",
                "run_dir",
                "stop",
                "records_written",
                "session_retire_errors",
                "agent_kind",
                "external_agent",
                "capture",
                "model_metrics",
                "environment",
                "external_terminal",
                "reward",
                "verification",
                // Both producers carry the run's recorded
                // `aiperf.eval.terminal-completion/1` record, the same one
                // `trial.json` holds.
                "completion",
            ],
            // `crate::runs::scheduler::plan::EnvironmentDisclosure`.
            Self::EnvironmentDisclosure => &[
                "network",
                "verifier_network",
                "unenforced_requests",
                "emulation",
                "verifier_emulation",
                "verifier_compose_cache_observation",
                "runtime",
            ],
            // `crate::execution::contracts::terminal_identity::TerminalRuntimeV1`.
            Self::TerminalRuntimeDisclosure => &[
                "version",
                "mechanism",
                "budgets",
                "implementation_package_version",
            ],
            // The image ledger's observation projection.
            Self::PreparedImageObservations => &["status", "agent", "verifier"],
            // the binary's `harbor_style` terminal-reuse `try_regrade`.
            Self::RetainedVerificationPass => &[
                "verification_pass",
                "private_inputs",
                "effective_private_input_equality",
                "agent_execution",
                "grading_inputs",
            ],
        }
    }

    /// The payload's own marker, when the owning contract declares one.
    ///
    /// Only the single-trial summary has a schema-string constant of its own.
    /// The other three have none, so the wrapper version plus the closed slot
    /// kind is their identity and the adapter validates their shape through the
    /// owning crate; a repeated numeric or vocabulary marker here would be a
    /// shape guard, not schema identity.
    #[must_use]
    pub const fn payload_marker(self) -> Option<EvalRunDocumentMarkerV2> {
        match self {
            Self::SingleTrialSummary => Some(EvalRunDocumentMarkerV2::Text {
                key: "schema_version",
                value: "aiperf.eval.run-summary/1",
            }),
            Self::EnvironmentDisclosure
            | Self::TerminalRuntimeDisclosure
            | Self::PreparedImageObservations
            | Self::RetainedVerificationPass => None,
        }
    }

    /// The shape guard this slot's payload must satisfy, if any.
    ///
    /// A shape guard is not identity: it only keeps an obviously wrong payload
    /// out of a slot the wrapper has already identified.
    #[must_use]
    pub const fn shape_guard(self) -> Option<EvalRunDocumentMarkerV2> {
        match self {
            Self::PreparedImageObservations => Some(EvalRunDocumentMarkerV2::OneOf {
                key: "status",
                admitted: &["recorded_prepared_images", "unrecorded"],
            }),
            Self::EnvironmentDisclosure => Some(EvalRunDocumentMarkerV2::OneOf {
                key: "network",
                admitted: &["public", "no-network"],
            }),
            Self::SingleTrialSummary => Some(EvalRunDocumentMarkerV2::Text {
                key: "scope",
                value: "single_trial",
            }),
            Self::TerminalRuntimeDisclosure | Self::RetainedVerificationPass => None,
        }
    }
}

/// The owning contract's schema marker for one slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EvalRunDocumentMarkerV2 {
    /// A string-valued key whose admitted value is fixed.
    Text {
        /// The marker key.
        key: &'static str,
        /// The admitted value.
        value: &'static str,
    },
    /// A numeric key whose admitted value is fixed.
    Number {
        /// The marker key.
        key: &'static str,
        /// The admitted value.
        value: u64,
    },
    /// A string-valued key drawn from a closed vocabulary.
    OneOf {
        /// The marker key.
        key: &'static str,
        /// The admitted values.
        admitted: &'static [&'static str],
    },
}

/// The only `slot_version` this execution wire decodes for a document slot.
pub const EVAL_RUN_DOCUMENT_SLOT_VERSION: u32 = 1;

/// One admitted report document in a named terminal slot.
///
/// [`Self::admit`] is the only constructor: the fields are private, so no
/// caller can assemble an unadmitted slot and the doc's claim is true rather
/// than aspirational. Admission refuses anything that is not the owning
/// contract's admitted output projection — an unknown top-level key, a missing
/// or unrecognized payload marker, an empty object, an over-bound key, an
/// over-bound document or an unknown wrapper version. The slot is therefore a
/// closed projection, never a passthrough of whatever happens to be on disk.
///
/// The wrapper version identifies **this wire projection**, not the payload:
/// three of the four payloads below have no schema-string constant of their
/// own, so the version plus the closed slot kind is their identity and the
/// producing/consuming adapter validates their shape through the owning crate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunDocumentV2 {
    /// The wrapper's slot version, always [`EVAL_RUN_DOCUMENT_SLOT_VERSION`].
    slot_version: u32,
    /// Which admitted slot this document fills.
    kind: EvalRunDocumentKindV2,
    /// The owning contract's published projection.
    document: Map<String, Value>,
}

impl EvalRunDocumentV2 {
    /// Admit one document into `kind`'s slot.
    ///
    /// The caller must pass the owning contract's published output projection,
    /// never original or private material: sensitive original material belongs
    /// to the private handoff and has no slot here.
    ///
    /// # Errors
    ///
    /// [`EvalRunTerminalError`] naming the violated rule.
    pub fn admit(
        kind: EvalRunDocumentKindV2,
        document: Map<String, Value>,
    ) -> Result<Self, EvalRunTerminalError> {
        let admitted = Self {
            slot_version: EVAL_RUN_DOCUMENT_SLOT_VERSION,
            kind,
            document,
        };
        admitted.validate()?;
        Ok(admitted)
    }

    /// The slot kind this document fills.
    #[must_use]
    pub const fn kind(&self) -> EvalRunDocumentKindV2 {
        self.kind
    }

    /// The owning contract's published projection.
    #[must_use]
    pub const fn document(&self) -> &Map<String, Value> {
        &self.document
    }

    /// Validate this document against its slot's admitted projection.
    ///
    /// # Errors
    ///
    /// [`EvalRunTerminalError`] naming the violated rule.
    pub fn validate(&self) -> Result<(), EvalRunTerminalError> {
        if self.slot_version != EVAL_RUN_DOCUMENT_SLOT_VERSION {
            return Err(EvalRunTerminalError::UnknownDocumentVersion {
                kind: self.kind.as_str(),
                found: self.slot_version,
            });
        }
        if self.document.is_empty() {
            return Err(EvalRunTerminalError::EmptyDocument);
        }
        for key in self.document.keys() {
            if key.is_empty()
                || key.chars().count() > MAX_EVAL_RUN_ID_CHARS
                || key.chars().any(char::is_control)
            {
                return Err(EvalRunTerminalError::InvalidDocumentKey);
            }
            if !self.kind.admitted_keys().contains(&key.as_str()) {
                return Err(EvalRunTerminalError::UnadmittedDocumentKey {
                    kind: self.kind.as_str(),
                    key: key.clone(),
                });
            }
        }
        self.validate_marker()?;
        let encoded = serde_json::to_vec(&self.document)?;
        if encoded.len() > MAX_EVAL_RUN_DOCUMENT_BYTES {
            return Err(EvalRunTerminalError::DocumentOversize {
                limit: MAX_EVAL_RUN_DOCUMENT_BYTES,
                actual: encoded.len(),
            });
        }
        let depth = document_depth(&self.document);
        if depth > MAX_EVAL_RUN_DOCUMENT_DEPTH {
            return Err(EvalRunTerminalError::DocumentTooDeep {
                limit: MAX_EVAL_RUN_DOCUMENT_DEPTH,
                actual: depth,
            });
        }
        Ok(())
    }

    /// Require the payload marker and the shape guard, when either exists.
    fn validate_marker(&self) -> Result<(), EvalRunTerminalError> {
        if let Some(marker) = self.kind.payload_marker() {
            self.require_marker(marker)?;
        }
        if let Some(guard) = self.kind.shape_guard() {
            self.require_marker(guard)?;
        }
        Ok(())
    }

    /// Require one marker's admitted value.
    fn require_marker(&self, marker: EvalRunDocumentMarkerV2) -> Result<(), EvalRunTerminalError> {
        let admitted = match marker {
            EvalRunDocumentMarkerV2::Text { key, value } => {
                self.document.get(key).and_then(Value::as_str) == Some(value)
            }
            EvalRunDocumentMarkerV2::Number { key, value } => {
                self.document.get(key).and_then(Value::as_u64) == Some(value)
            }
            EvalRunDocumentMarkerV2::OneOf { key, admitted } => self
                .document
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|found| admitted.contains(&found)),
        };
        if admitted {
            return Ok(());
        }
        let key = match marker {
            EvalRunDocumentMarkerV2::Text { key, .. }
            | EvalRunDocumentMarkerV2::Number { key, .. }
            | EvalRunDocumentMarkerV2::OneOf { key, .. } => key,
        };
        Err(EvalRunTerminalError::UnknownDocumentSchema {
            kind: self.kind.as_str(),
            key,
        })
    }
}

/// The nesting depth of one report document, counting the outermost object as
/// one.
fn document_depth(document: &Map<String, Value>) -> usize {
    1 + document.values().map(value_depth).max().unwrap_or_default()
}

/// The nesting depth of one JSON value, counting its own container as one.
fn value_depth(value: &Value) -> usize {
    match value {
        Value::Object(map) => 1 + map.values().map(value_depth).max().unwrap_or_default(),
        Value::Array(items) => 1 + items.iter().map(value_depth).max().unwrap_or_default(),
        _ => 0,
    }
}

/// The stage a failure reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunFailureStageV2 {
    /// Public admission, bounded authoring ingress, intent lowering or
    /// private-input separation.
    Admission,
    /// Source acquisition, member binding, image preparation or planning.
    Preparation,
    /// Suite or trial execution.
    Execution,
    /// The process boundary itself: strict decode, the private handoff, the
    /// admission handshake, or a frame the child could not write.
    Boundary,
}

/// The public failure classification a terminal preserves.
///
/// The vocabulary is the classification the public surface already exposes;
/// the terminal carries it so the parent can reproduce the existing text,
/// codes and exit policy rather than collapsing every failure into one
/// generic status or into stderr text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunFailureClassV2 {
    /// A public usage or argument error.
    Usage,
    /// An authored or requested option this build does not support.
    Unsupported,
    /// An authored condition the run cannot enforce; the run is labelled
    /// honestly rather than claimed as enforced.
    Unenforced,
    /// An operator shutdown or cancellation.
    Interrupted,
    /// An engine failure after admission.
    Engine,
    /// An internal fault: a panic, abort or invariant break.
    Internal,
}

/// The failed terminal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTerminalFailureV2 {
    /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    pub protocol_version: u32,
    /// Always [`EvalRunTerminalKindV2::Failed`].
    pub event: EvalRunTerminalKindV2,
    /// The invocation identity this session echoes from its request.
    pub session_id: String,
    /// This frame's ordinal in the child-to-parent session stream; the
    /// terminal is the last. Distinct from `EvalRunEventV2`'s observation
    /// sequence and from any journal position.
    pub session_ordinal: u64,
    /// The resolved route, when one was established before the failure.
    ///
    /// A failure before route resolution leaves this absent rather than
    /// guessing a route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<EvalRunRouteV2>,
    /// The stage the failure reached.
    pub stage: EvalRunFailureStageV2,
    /// The public failure classification.
    pub class: EvalRunFailureClassV2,
    /// A bounded, redaction-safe message.
    pub message: String,
    /// The opaque private-binding reference to the run directory, when one was
    /// admitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_dir_ref: Option<EvalRunTokenV2>,
    /// The child's own exit disposition for this failure.
    pub exit_code: i32,
}

impl EvalRunTerminalFailureV2 {
    /// Validate this terminal's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunTerminalError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunTerminalError> {
        if self.event != EvalRunTerminalKindV2::Failed {
            return Err(EvalRunTerminalError::KindMismatch { expected: "failed" });
        }
        validate_session_name("session id", &self.session_id)?;
        if self.message.is_empty()
            || self.message.chars().count() > MAX_EVAL_RUN_TEXT_CHARS
            || self.message.chars().any(is_terminal_unsafe)
        {
            return Err(EvalRunTerminalError::InvalidText { what: "message" });
        }
        if let Some(run_dir_ref) = &self.run_dir_ref
            && (run_dir_ref.as_str().is_empty()
                || run_dir_ref.as_str().chars().count() > MAX_EVAL_RUN_PATH_CHARS
                || run_dir_ref.as_str().chars().any(char::is_control))
        {
            return Err(EvalRunTerminalError::InvalidPath {
                what: "run_dir_ref",
            });
        }
        Ok(())
    }
}

/// A terminal frame that is not a well-formed, admissible `EvalRunTerminalV2`.
#[derive(Debug, thiserror::Error)]
pub enum EvalRunTerminalError {
    /// The frame exceeds its byte bound; refused before parsing.
    #[error("eval run terminal frame is {actual} bytes, over the {limit}-byte bound")]
    Oversize {
        /// The enforced bound.
        limit: usize,
        /// The observed size.
        actual: usize,
    },
    /// The frame is not a well-formed envelope or payload.
    #[error("malformed eval run terminal frame: {0}")]
    Malformed(#[from] serde_json::Error),
    /// The frame declares a protocol version other than
    /// [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    #[error("unsupported eval run terminal protocol version {found:?}")]
    UnsupportedVersion {
        /// The declared version.
        found: Option<u64>,
    },
    /// The frame declares no `event` discriminator.
    #[error("eval run terminal frame lacks an event kind")]
    MissingKind,
    /// The frame declares an unknown `event` discriminator.
    #[error("unknown eval run terminal kind {kind:?}")]
    UnknownKind {
        /// The declared kind.
        kind: String,
    },
    /// A variant's `event` field disagrees with the variant it decoded as.
    #[error("eval run terminal variant must declare event {expected:?}")]
    KindMismatch {
        /// The event the variant requires.
        expected: &'static str,
    },
    /// A path-like field is empty, oversized or holds control characters.
    #[error("eval run terminal {what} is empty, oversized, or contains control characters")]
    InvalidPath {
        /// The offending field.
        what: &'static str,
    },
    /// A free-text field is empty, oversized or holds control characters.
    #[error("eval run terminal {what} is empty, oversized, or contains control characters")]
    InvalidText {
        /// The offending field.
        what: &'static str,
    },
    /// A digest is not 64 lowercase hex characters.
    #[error("eval run terminal {what} is not a lowercase hex SHA-256")]
    InvalidDigest {
        /// The offending field.
        what: &'static str,
    },
    /// A report document is an empty object.
    #[error("eval run terminal report document is empty")]
    EmptyDocument,
    /// A report document has an empty, oversized or control-bearing key.
    #[error("eval run terminal report document has an empty, oversized, or control-bearing key")]
    InvalidDocumentKey,
    /// A report document carries a key outside its slot's admitted projection.
    #[error("eval run terminal {kind:?} document carries unadmitted key {key:?}")]
    UnadmittedDocumentKey {
        /// The slot kind.
        kind: &'static str,
        /// The refused key.
        key: String,
    },
    /// A report document declares an unknown wrapper version.
    #[error("eval run terminal {kind:?} document declares wrapper version {found}")]
    UnknownDocumentVersion {
        /// The slot kind.
        kind: &'static str,
        /// The declared version.
        found: u32,
    },
    /// A report document's payload marker is missing or unrecognized.
    #[error("eval run terminal {kind:?} document has no admitted {key:?} payload marker")]
    UnknownDocumentSchema {
        /// The slot kind.
        kind: &'static str,
        /// The marker key.
        key: &'static str,
    },
    /// A report document nests deeper than its bound.
    #[error("eval run terminal report document nests {actual} deep, over the {limit} bound")]
    DocumentTooDeep {
        /// The enforced bound.
        limit: usize,
        /// The observed depth.
        actual: usize,
    },
    /// A report document exceeds its byte bound.
    #[error("eval run terminal report document is {actual} bytes, over the {limit}-byte bound")]
    DocumentOversize {
        /// The enforced bound.
        limit: usize,
        /// The observed size.
        actual: usize,
    },
    /// A slot carries a document admitted for a different slot.
    #[error("eval run terminal {slot:?} slot carries a {kind:?} document")]
    SlotKindMismatch {
        /// The slot's field name.
        slot: &'static str,
        /// The document's declared kind.
        kind: &'static str,
    },
    /// A completion-kind-required slot is absent.
    #[error("eval run terminal {kind:?} completion requires the {slot:?} slot")]
    MissingRequiredSlot {
        /// The completion kind.
        kind: &'static str,
        /// The required slot.
        slot: &'static str,
    },
    /// A slot is present for a completion kind that cannot produce it.
    #[error("eval run terminal {kind:?} completion cannot carry the {slot:?} slot")]
    RefusedSlot {
        /// The completion kind.
        kind: &'static str,
        /// The refused slot.
        slot: &'static str,
    },
    /// A completion kind is incompatible with the route it names.
    #[error("eval run terminal {kind:?} completion is incompatible with route {route:?}")]
    CompletionRouteMismatch {
        /// The completion kind.
        kind: &'static str,
        /// The route.
        route: &'static str,
    },
}

/// Bounded, fail-closed decode of one `EvalRunTerminalV2` frame.
///
/// The byte bound is checked before parsing, the protocol version and the
/// `event` discriminator before the payload, and the terminal's own bounds
/// after it. The bound counts the frame's terminating LF, exactly as the
/// terminal encoder reserves it and as the bounded reader delivers it.
///
/// # Errors
///
/// [`EvalRunTerminalError`] naming the violated bound or rule.
pub fn decode_eval_run_terminal(frame: &[u8]) -> Result<EvalRunTerminalV2, EvalRunTerminalError> {
    let limit = crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES;
    if frame.len() + 1 > limit {
        return Err(EvalRunTerminalError::Oversize {
            limit,
            actual: frame.len() + 1,
        });
    }
    let envelope: EvalRunTerminalEnvelope<'_> = serde_json::from_slice(frame)?;
    if envelope.protocol_version != Some(u64::from(EVAL_RUN_REQUEST_PROTOCOL_VERSION)) {
        return Err(EvalRunTerminalError::UnsupportedVersion {
            found: envelope.protocol_version,
        });
    }
    let kind_text = envelope
        .event
        .as_deref()
        .ok_or(EvalRunTerminalError::MissingKind)?;
    let terminal = match kind_text {
        "completed" => EvalRunTerminalV2::Completed(serde_json::from_slice(frame)?),
        "failed" => EvalRunTerminalV2::Failed(serde_json::from_slice(frame)?),
        other => {
            return Err(EvalRunTerminalError::UnknownKind {
                kind: other.to_owned(),
            });
        }
    };
    terminal.validate()?;
    Ok(terminal)
}

/// The fields every terminal frame carries, read before the strict decode.
#[derive(Deserialize)]
struct EvalRunTerminalEnvelope<'a> {
    protocol_version: Option<u64>,
    #[serde(borrow)]
    event: Option<std::borrow::Cow<'a, str>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SESSION: &str = "session-7f3a";

    /// One admitted terminal runtime disclosure.
    fn runtime_disclosure() -> EvalRunDocumentV2 {
        admitted(
            EvalRunDocumentKindV2::TerminalRuntimeDisclosure,
            json!({
                "version": 1,
                "mechanism": {"backend": "docker"},
                "budgets": {"policy": "ready_v2"},
                "implementation_package_version": "aiperf test"
            }),
        )
    }

    /// One admitted single-trial summary.
    fn single_trial_summary() -> EvalRunDocumentV2 {
        admitted(
            EvalRunDocumentKindV2::SingleTrialSummary,
            json!({
                "schema_version": "aiperf.eval.run-summary/1",
                "scope": "single_trial",
                "run_dir": "eval-run",
                "agent_kind": "external",
                "stop": "submitted"
            }),
        )
    }

    #[test]
    fn single_trial_summary_refuses_missing_or_multi_trial_scope() {
        let summary = single_trial_summary();
        for scope in [None, Some(json!("multi_trial"))] {
            let mut document = summary.document().clone();
            document.remove("scope");
            if let Some(scope) = scope {
                document.insert("scope".to_owned(), scope);
            }
            assert!(
                EvalRunDocumentV2::admit(EvalRunDocumentKindV2::SingleTrialSummary, document,)
                    .is_err()
            );
        }
    }

    /// One admitted environment disclosure.
    fn environment_disclosure() -> EvalRunDocumentV2 {
        admitted(
            EvalRunDocumentKindV2::EnvironmentDisclosure,
            json!({
                "network": "public",
                "unenforced_requests": {}
            }),
        )
    }

    /// One admitted prepared-image observation.
    fn prepared_image_observations() -> EvalRunDocumentV2 {
        admitted(
            EvalRunDocumentKindV2::PreparedImageObservations,
            json!({
                "status": "unrecorded"
            }),
        )
    }

    fn admitted(kind: EvalRunDocumentKindV2, document: serde_json::Value) -> EvalRunDocumentV2 {
        EvalRunDocumentV2::admit(
            kind,
            serde_json::from_value(document).expect("document object"),
        )
        .expect("admitted")
    }

    fn completed() -> EvalRunTerminalV2 {
        EvalRunTerminalV2::Completed(EvalRunTerminalCompletedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunTerminalKindV2::Completed,
            session_id: SESSION.to_owned(),
            session_ordinal: 42,
            route: Some(EvalRunRouteV2::Scheduled),
            completion_kind: EvalRunCompletionKindV2::MultiTrialResult,
            outcome: Some(EvalRunOutcomeV2 {
                run_dir_ref: EvalRunTokenV2::new("run-dir").expect("a valid token"),
                generation: 0,
                complete: true,
                counts: EvalRunCountsV2 {
                    repetitions: 2,
                    scored: 2,
                    passed: 1,
                    ..EvalRunCountsV2::default()
                },
                results_sha256: Some("c".repeat(64)),
                environment: None,
            }),
            summary: EvalRunTerminalSummaryV2 {
                single_trial: None,
                runtime_disclosure: None,
                prepared_image_observations: None,
                retained_verification_pass: None,
                external_wall_time_ns: Some(1_500_000_000),
            },
            exit_code: 0,
        })
    }

    /// One completed package-terminal result: the kind that carries the
    /// single-trial summary, the runtime disclosure and the image
    /// observations together.
    fn package_terminal() -> EvalRunTerminalV2 {
        EvalRunTerminalV2::Completed(EvalRunTerminalCompletedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunTerminalKindV2::Completed,
            session_id: SESSION.to_owned(),
            session_ordinal: 43,
            route: Some(EvalRunRouteV2::SingleTrial),
            completion_kind: EvalRunCompletionKindV2::PackageTerminalResult,
            outcome: Some(EvalRunOutcomeV2 {
                run_dir_ref: EvalRunTokenV2::new("run-dir").expect("a valid token"),
                generation: 0,
                complete: true,
                counts: EvalRunCountsV2::default(),
                results_sha256: Some("c".repeat(64)),
                environment: None,
            }),
            summary: EvalRunTerminalSummaryV2 {
                single_trial: Some(single_trial_summary()),
                runtime_disclosure: Some(runtime_disclosure()),
                prepared_image_observations: Some(prepared_image_observations()),
                retained_verification_pass: None,
                external_wall_time_ns: Some(1_500_000_000),
            },
            exit_code: 0,
        })
    }

    fn failed() -> EvalRunTerminalV2 {
        EvalRunTerminalV2::Failed(EvalRunTerminalFailureV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunTerminalKindV2::Failed,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            route: Some(EvalRunRouteV2::SingleTrial),
            stage: EvalRunFailureStageV2::Admission,
            class: EvalRunFailureClassV2::Unsupported,
            message: "--web observes suite runs".to_owned(),
            run_dir_ref: Some(EvalRunTokenV2::new("run-dir").expect("a valid token")),
            exit_code: 2,
        })
    }

    #[test]
    fn every_terminal_round_trips_through_its_encoded_frame() {
        for terminal in [completed(), package_terminal(), failed()] {
            let encoded = terminal.encode().expect("encodes");
            let frame: Value = serde_json::from_str(&encoded).expect("valid json");
            assert_eq!(frame["protocol_version"], 2);
            assert_eq!(
                frame["event"],
                match terminal.kind() {
                    EvalRunTerminalKindV2::Completed => "completed",
                    EvalRunTerminalKindV2::Failed => "failed",
                }
            );
            let decoded = decode_eval_run_terminal(encoded.as_bytes()).expect("decodes");
            assert_eq!(decoded, terminal, "{encoded}");
        }
    }

    #[test]
    fn a_failure_before_route_resolution_leaves_the_route_absent() {
        let EvalRunTerminalV2::Failed(mut terminal) = failed() else {
            panic!("failed")
        };
        terminal.route = None;
        terminal.run_dir_ref = None;
        let encoded = EvalRunTerminalV2::Failed(terminal)
            .encode()
            .expect("encodes");
        let frame: Value = serde_json::from_str(&encoded).expect("valid json");
        assert!(frame.get("route").is_none(), "{frame}");
        assert!(frame.get("run_dir_ref").is_none(), "{frame}");
    }

    #[test]
    fn an_absent_summary_input_stays_absent_on_the_wire() {
        let encoded = completed().encode().expect("encodes");
        let frame: Value = serde_json::from_str(&encoded).expect("valid json");
        assert!(frame["summary"].get("single_trial").is_none(), "{frame}");
        assert!(
            frame["summary"]
                .get("prepared_image_observations")
                .is_none(),
            "{frame}"
        );
        assert!(frame["outcome"].get("environment").is_none(), "{frame}");
        assert!(
            frame["summary"].get("runtime_disclosure").is_none(),
            "{frame}"
        );
    }

    #[test]
    fn a_completion_kind_the_route_cannot_produce_is_refused() {
        // A suite route cannot report a package-terminal result.
        let mut terminal = completed();
        let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
            panic!("completed")
        };
        terminal.completion_kind = EvalRunCompletionKindV2::PackageTerminalResult;
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::CompletionRouteMismatch {
                kind: "package_terminal_result",
                route: "scheduled"
            })
        ));

        // A single-trial route cannot report a suite result.
        let mut terminal = completed();
        let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
            panic!("completed")
        };
        terminal.route = Some(EvalRunRouteV2::SingleTrial);
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::CompletionRouteMismatch {
                kind: "multi_trial_result",
                route: "single_trial"
            })
        ));

        // A retained pass belongs to the retained-terminal route only.
        let mut terminal = package_terminal();
        let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
            panic!("completed")
        };
        terminal.completion_kind = EvalRunCompletionKindV2::RetainedVerificationPass;
        terminal.summary.single_trial = None;
        terminal.summary.runtime_disclosure = None;
        terminal.summary.prepared_image_observations = None;
        terminal.summary.retained_verification_pass = Some(admitted(
            EvalRunDocumentKindV2::RetainedVerificationPass,
            json!({
                "verification_pass": {"passed": true},
                "private_inputs": {},
                "effective_private_input_equality": true,
                "agent_execution": {"executed": false},
                "grading_inputs": {}
            }),
        ));
        // The pass performs no Agent work, so no Agent wall time is recorded.
        terminal.summary.external_wall_time_ns = None;
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::CompletionRouteMismatch {
                kind: "retained_verification_pass",
                route: "single_trial"
            })
        ));
        terminal.route = Some(EvalRunRouteV2::RetainedTerminal);
        terminal
            .validate()
            .expect("a retained pass on its own route is admitted");
    }

    #[test]
    fn a_nonexecuting_completion_carries_no_route() {
        // A synthesis or prepare-only completion resolves no execution route,
        // so an absent route is the only admitted shape, and a present one is
        // refused rather than read as permission to dispatch an execution
        // result.
        for kind in [
            EvalRunCompletionKindV2::Synthesis,
            EvalRunCompletionKindV2::PreparedOnly,
        ] {
            let mut terminal = completed();
            let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
                panic!("completed")
            };
            terminal.completion_kind = kind;
            terminal.outcome = None;
            terminal.route = None;
            // A nonexecuting completion records no Agent wall time either.
            terminal.summary.external_wall_time_ns = None;
            terminal
                .validate()
                .expect("a nonexecuting completion without a route is admitted");

            terminal.route = Some(EvalRunRouteV2::Scheduled);
            assert!(matches!(
                terminal.validate(),
                Err(EvalRunTerminalError::CompletionRouteMismatch { .. })
            ));
        }

        // An executing completion must name its route.
        let mut terminal = completed();
        let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
            panic!("completed")
        };
        terminal.route = None;
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::MissingRequiredSlot {
                kind: "multi_trial_result",
                slot: "route"
            })
        ));
    }

    #[test]
    fn unknown_fields_and_unknown_kinds_are_refused() {
        let encoded = completed().encode().expect("encodes");
        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["unexpected"] = json!("x");
        assert!(matches!(
            decode_eval_run_terminal(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunTerminalError::Malformed(_))
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["event"] = json!("finished");
        assert!(matches!(
            decode_eval_run_terminal(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunTerminalError::UnknownKind { kind }) if kind == "finished"
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame.as_object_mut().expect("object").remove("event");
        assert!(matches!(
            decode_eval_run_terminal(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunTerminalError::MissingKind)
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["route"] = json!("fallback");
        assert!(matches!(
            decode_eval_run_terminal(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunTerminalError::Malformed(_))
        ));

        let failed = failed().encode().expect("encodes");
        let mut failed_frame: Value = serde_json::from_str(&failed).expect("valid json");
        failed_frame["stage"] = json!("provisioning");
        assert!(matches!(
            decode_eval_run_terminal(&serde_json::to_vec(&failed_frame).expect("re-encodes")),
            Err(EvalRunTerminalError::Malformed(_))
        ));
    }

    #[test]
    fn unknown_schema_versions_are_refused() {
        let encoded = completed().encode().expect("encodes");
        for version in [json!(1), json!(3), json!(null)] {
            let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
            frame["protocol_version"] = version.clone();
            assert!(
                matches!(
                    decode_eval_run_terminal(&serde_json::to_vec(&frame).expect("re-encodes")),
                    Err(EvalRunTerminalError::UnsupportedVersion { .. })
                ),
                "{version} must be refused"
            );
        }
    }

    #[test]
    fn duplicate_fields_are_refused() {
        let encoded = completed().encode().expect("encodes");
        let duplicated = encoded.replacen("\"exit_code\":0", "\"exit_code\":0,\"exit_code\":1", 1);
        assert!(matches!(
            decode_eval_run_terminal(duplicated.as_bytes()),
            Err(EvalRunTerminalError::Malformed(_))
        ));
        let duplicated = encoded.replacen(
            "\"complete\":true",
            "\"complete\":true,\"complete\":false",
            1,
        );
        assert!(matches!(
            decode_eval_run_terminal(duplicated.as_bytes()),
            Err(EvalRunTerminalError::Malformed(_))
        ));
    }

    #[test]
    fn malformed_and_oversized_input_fail_closed() {
        assert!(matches!(
            decode_eval_run_terminal(b"not json"),
            Err(EvalRunTerminalError::Malformed(_))
        ));
        let frame =
            vec![b' '; crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES + 1];
        assert!(matches!(
            decode_eval_run_terminal(&frame),
            Err(EvalRunTerminalError::Oversize { .. })
        ));
    }

    #[test]
    fn an_unadmitted_report_document_is_refused() {
        // An empty object is not a document.
        assert!(matches!(
            EvalRunDocumentV2::admit(EvalRunDocumentKindV2::TerminalRuntimeDisclosure, Map::new()),
            Err(EvalRunTerminalError::EmptyDocument)
        ));

        // A key outside the slot's admitted projection is refused: the slot is
        // the owner's published projection, not a place to add fields.
        assert!(matches!(
            EvalRunDocumentV2::admit(
                EvalRunDocumentKindV2::TerminalRuntimeDisclosure,
                serde_json::from_value(json!({
                    "version": 1,
                    "mechanism": {},
                    "budgets": {},
                    "implementation_package_version": "x",
                    "endpoint_urls": ["https://user:token@example.invalid/v1"]
                }))
                .expect("object")
            ),
            Err(EvalRunTerminalError::UnadmittedDocumentKey { key, .. })
                if key == "endpoint_urls"
        ));

        // A missing or unrecognized schema marker is a typed failure, not an
        // empty fallback.
        assert!(matches!(
            EvalRunDocumentV2::admit(
                EvalRunDocumentKindV2::SingleTrialSummary,
                serde_json::from_value(json!({"run_dir": "eval-run"})).expect("object")
            ),
            Err(EvalRunTerminalError::UnknownDocumentSchema {
                key: "schema_version",
                ..
            })
        ));
        assert!(matches!(
            EvalRunDocumentV2::admit(
                EvalRunDocumentKindV2::SingleTrialSummary,
                serde_json::from_value(json!({
                    "schema_version": "aiperf.eval.run/2",
                    "run_dir": "eval-run"
                }))
                .expect("object")
            ),
            Err(EvalRunTerminalError::UnknownDocumentSchema { .. })
        ));
        assert!(matches!(
            EvalRunDocumentV2::admit(
                EvalRunDocumentKindV2::PreparedImageObservations,
                serde_json::from_value(json!({"status": "something_else"})).expect("object")
            ),
            Err(EvalRunTerminalError::UnknownDocumentSchema { key: "status", .. })
        ));
        assert!(matches!(
            EvalRunDocumentV2::admit(
                EvalRunDocumentKindV2::EnvironmentDisclosure,
                serde_json::from_value(json!({"network": "private"})).expect("object")
            ),
            Err(EvalRunTerminalError::UnknownDocumentSchema { key: "network", .. })
        ));

        // An over-bound document is refused.
        assert!(matches!(
            EvalRunDocumentV2::admit(
                EvalRunDocumentKindV2::TerminalRuntimeDisclosure,
                serde_json::from_value(json!({
                    "version": 1,
                    "mechanism": {},
                    "budgets": {},
                    "implementation_package_version":
                        "x".repeat(MAX_EVAL_RUN_DOCUMENT_BYTES + 1)
                }))
                .expect("object")
            ),
            Err(EvalRunTerminalError::DocumentOversize { .. })
        ));

        // An over-nested document is refused.
        let mut nested = Value::Object(Map::new());
        for _ in 0..=MAX_EVAL_RUN_DOCUMENT_DEPTH {
            nested = Value::Array(vec![nested]);
        }
        assert!(matches!(
            EvalRunDocumentV2::admit(
                EvalRunDocumentKindV2::TerminalRuntimeDisclosure,
                serde_json::from_value(json!({
                    "version": 1,
                    "mechanism": nested,
                    "budgets": {},
                    "implementation_package_version": "x"
                }))
                .expect("object")
            ),
            Err(EvalRunTerminalError::DocumentTooDeep { .. })
        ));
    }

    #[test]
    fn a_decoded_document_is_revalidated_against_its_slot() {
        let encoded = package_terminal().encode().expect("encodes");
        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["summary"]["runtime_disclosure"]["document"]["endpoint_urls"] =
            json!(["https://user:token@example.invalid/v1"]);
        assert!(matches!(
            decode_eval_run_terminal(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunTerminalError::UnadmittedDocumentKey { .. })
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["summary"]["runtime_disclosure"]["kind"] = json!("single_trial_summary");
        assert!(matches!(
            decode_eval_run_terminal(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunTerminalError::SlotKindMismatch {
                slot: "summary.runtime_disclosure",
                ..
            })
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["summary"]["runtime_disclosure"]["kind"] = json!("runtime_disclosure");
        assert!(matches!(
            decode_eval_run_terminal(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunTerminalError::Malformed(_))
        ));
    }

    #[test]
    fn a_route_cannot_carry_a_slot_it_cannot_produce() {
        // A suite route publishes no single-trial summary.
        let mut terminal = completed();
        let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
            panic!("completed")
        };
        terminal.summary.single_trial = Some(single_trial_summary());
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::RefusedSlot {
                kind: "multi_trial_result",
                slot: "single_trial_summary"
            })
        ));

        // A single-trial route requires that summary and refuses the suite
        // plan's environment disclosure.
        let mut terminal = completed();
        let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
            panic!("completed")
        };
        terminal.route = Some(EvalRunRouteV2::SingleTrial);
        terminal.completion_kind = EvalRunCompletionKindV2::SingleTrialResult;
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::MissingRequiredSlot {
                kind: "single_trial_result",
                slot: "single_trial_summary"
            })
        ));
        terminal.summary.single_trial = Some(single_trial_summary());
        terminal
            .validate()
            .expect("a single trial with its summary is admitted");
        terminal.outcome.as_mut().expect("an outcome").environment = Some(BTreeMap::from([(
            "alpha".to_owned(),
            environment_disclosure(),
        )]));
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::RefusedSlot {
                kind: "single_trial_result",
                slot: "outcome.environment"
            })
        ));

        // A suite route admits the per-task environment disclosure.
        let mut terminal = completed();
        let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
            panic!("completed")
        };
        terminal.outcome.as_mut().expect("an outcome").environment = Some(BTreeMap::from([(
            "alpha".to_owned(),
            environment_disclosure(),
        )]));
        terminal
            .validate()
            .expect("a suite with its recorded environment disclosure is admitted");
    }

    #[test]
    fn an_empty_message_or_unsafe_path_is_refused() {
        let mut terminal = failed();
        let EvalRunTerminalV2::Failed(terminal) = &mut terminal else {
            panic!("failed")
        };
        terminal.message = String::new();
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::InvalidText { what: "message" })
        ));

        // A bidi override (Cf) and U+2028 (Zl) are not Cc, so a Cc-only check
        // would admit a message that reorders or splits the terminal line.
        for unsafe_message in ["bad\u{202e}value", "bad\u{2028}value", "bad\u{2066}value"] {
            let mut terminal = failed();
            let EvalRunTerminalV2::Failed(terminal) = &mut terminal else {
                panic!("failed")
            };
            terminal.message = unsafe_message.to_string();
            assert!(
                matches!(
                    terminal.validate(),
                    Err(EvalRunTerminalError::InvalidText { what: "message" })
                ),
                "{unsafe_message:?} must be refused"
            );
        }

        let mut terminal = failed();
        let EvalRunTerminalV2::Failed(terminal) = &mut terminal else {
            panic!("failed")
        };
        // A token is validated when it is minted, so an unsafe one can only
        // arrive by decoding; the terminal re-checks it rather than trusting
        // the decoder that let it through.
        terminal.run_dir_ref =
            Some(serde_json::from_str("\"bad\\u0001value\"").expect("a decodable token"));
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::InvalidPath {
                what: "run_dir_ref"
            })
        ));
    }

    #[test]
    fn a_variant_declaring_the_other_event_is_refused() {
        let mut terminal = completed();
        let EvalRunTerminalV2::Completed(terminal) = &mut terminal else {
            panic!("completed")
        };
        terminal.event = EvalRunTerminalKindV2::Failed;
        assert!(matches!(
            terminal.validate(),
            Err(EvalRunTerminalError::KindMismatch {
                expected: "completed"
            })
        ));
    }
}
