// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Strict Playback Bundle v1 DTOs and closed contracts.
//!
//! The bundle is a controller-owned, redacted, terminal projection of one
//! completed recorded-agent replay or a canonical shared native eval trial. It is a
//! report, not an evidence store: every field is bounded, and raw prompts,
//! responses, reasoning, tool bytes, credentials, endpoint addresses, and cache
//! namespace values have no field in this contract.

use serde::{Deserialize, Serialize};

/// Fixed bundle schema version accepted by this crate.
pub const SCHEMA_VERSION: u32 = 1;

/// Fixed manifest, ledger, and artifact filenames inside a bundle directory.
pub const MANIFEST_FILE: &str = "manifest.json";
pub const LEDGER_FILE: &str = "ledger.jsonl";
pub const ARTIFACTS_FILE: &str = "artifacts.json";

/// Maximum bytes for one identifier, digest, or bounded public string.
pub const MAX_IDENTIFIER_BYTES: usize = 256;

/// Maximum bytes for one canonical JSONL ledger row.
pub const MAX_ROW_BYTES: usize = 16 * 1024;

/// Maximum number of events in one ledger.
pub const MAX_EVENT_COUNT: usize = 1_000_000;

/// Maximum number of parent references on one event.
pub const MAX_PARENT_COUNT: usize = 64;

/// Maximum bytes across all manifest-selected bundle files.
pub const MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum bytes for the `ledger.jsonl` file.
pub const MAX_LEDGER_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum bytes for the `manifest.json` file.
pub const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;

/// Maximum bytes for the `artifacts.json` file.
pub const MAX_ARTIFACTS_BYTES: u64 = 1024 * 1024;

/// Closed set of playback event kinds.
///
/// Serialized as `snake_case`; unknown or unrecognized values fail closed during
/// decoding. Adding a public kind requires a v2 bundle.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    ExecutionStarted,
    ExecutionTerminal,
    ModelCallStarted,
    ModelCallTerminal,
    AgentDecision,
    ToolStarted,
    ToolTerminal,
    SandboxTransition,
    ArtifactFrozen,
    VerifierTerminal,
    ScoreSelected,
    Warning,
}

/// Independent failure of an optional playback artifact, never a playback outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaybackArtifactFailure {
    /// No original capture was available for the selected artifact.
    CaptureUnavailable,
    /// The original event ledger could not be captured or finalized.
    CaptureFailed,
    /// The terminal bundle could not be published.
    PublicationFailed,
}

/// Terminal result/integrity/comparability axes carried by playback boundary events.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct PlaybackOutcomeAxes {
    /// Frozen result state class (e.g. `succeeded`, `failed`, `incomplete`).
    pub result_state: String,
    /// Frozen integrity state class (e.g. `verified`, `unverified`).
    pub integrity_state: String,
    /// Whether the execution is comparable.
    pub comparability: bool,
}

/// Bounded, redacted detail for one `model_call_*` event.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct ModelCallDetail {
    /// Trace/node identity.
    pub trace_id: String,
    /// Optional request digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_digest: Option<String>,
    /// Optional response digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_digest: Option<String>,
    /// Timing component in nanoseconds, when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ns: Option<u64>,
    /// Input token count when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u64>,
    /// Output token count when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    /// Retry accounting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<RetryAccounting>,
    /// Status class (e.g. `completed`, `failed`, `cancelled`).
    pub status_class: String,
}

/// Accounted retry facts for one measured model call.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RetryAccounting {
    /// Maximum physical tries for this call.
    pub maximum_attempts: u8,
    /// Physical tries actually used.
    pub attempts_used: u8,
}

/// Bounded, redacted detail for one `agent_decision` event.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct AgentDecisionDetail {
    /// Declared transition kind.
    pub transition_kind: String,
    /// Digest-only input identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_digest: Option<String>,
    /// Digest-only output identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_digest: Option<String>,
}

/// Bounded, redacted detail for one `tool_*` event.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct ToolDetail {
    /// Tool category/name class.
    pub tool_class: String,
    /// Elapsed time in nanoseconds, when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ns: Option<u64>,
    /// Status class.
    pub status_class: String,
    /// Command/output digest only when the producer may expose an identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_digest: Option<String>,
}

/// Bounded, redacted detail for one `sandbox_transition` event.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SandboxDetail {
    /// Lifecycle state (e.g. `created`, `started`, `stopped`, `removed`).
    pub lifecycle_state: String,
    /// Network-policy/result class.
    pub network_policy_class: String,
    /// Image digest identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_digest: Option<String>,
    /// Artifact digest identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_digest: Option<String>,
}

/// Bounded, redacted detail for one `verifier_terminal` / `score_selected` event.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct VerifierDetail {
    /// Verifier identity.
    pub verifier_id: String,
    /// Score name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_name: Option<String>,
    /// Score value only when finite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_value: Option<f64>,
    /// Score version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_version: Option<String>,
    /// Evidence digests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_digests: Vec<String>,
}

/// Bounded, redacted detail for one `warning` event.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct WarningDetail {
    /// Stable AIPerf warning code.
    pub code: String,
    /// Bounded public parameter values.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parameters: Vec<String>,
}

/// Closed, versioned detail variant for one playback event.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(
    rename_all = "snake_case",
    tag = "kind",
    content = "detail",
    deny_unknown_fields
)]
pub enum EventDetail {
    ExecutionStarted {
        /// Source kind (e.g. `recorded_agent_replay`, `native_agent`).
        source_kind: String,
        /// Frozen result/integrity/comparability axes.
        axes: PlaybackOutcomeAxes,
    },
    ExecutionTerminal {
        /// Source kind.
        source_kind: String,
        /// Frozen result/integrity/comparability axes.
        axes: PlaybackOutcomeAxes,
        /// Terminal reason class.
        terminal_reason: String,
    },
    ModelCallStarted(ModelCallDetail),
    ModelCallTerminal(ModelCallDetail),
    AgentDecision(AgentDecisionDetail),
    ToolStarted(ToolDetail),
    ToolTerminal(ToolDetail),
    SandboxTransition(SandboxDetail),
    ArtifactFrozen {
        /// Declared role.
        role: String,
        /// BLAKE3 digest.
        digest: String,
        /// Byte length.
        length: u64,
    },
    VerifierTerminal(VerifierDetail),
    ScoreSelected(VerifierDetail),
    Warning(WarningDetail),
}

impl EventDetail {
    /// The closed event kind for this detail variant.
    #[must_use]
    pub fn kind(&self) -> EventKind {
        match self {
            Self::ExecutionStarted { .. } => EventKind::ExecutionStarted,
            Self::ExecutionTerminal { .. } => EventKind::ExecutionTerminal,
            Self::ModelCallStarted(_) => EventKind::ModelCallStarted,
            Self::ModelCallTerminal(_) => EventKind::ModelCallTerminal,
            Self::AgentDecision(_) => EventKind::AgentDecision,
            Self::ToolStarted(_) => EventKind::ToolStarted,
            Self::ToolTerminal(_) => EventKind::ToolTerminal,
            Self::SandboxTransition(_) => EventKind::SandboxTransition,
            Self::ArtifactFrozen { .. } => EventKind::ArtifactFrozen,
            Self::VerifierTerminal(_) => EventKind::VerifierTerminal,
            Self::ScoreSelected(_) => EventKind::ScoreSelected,
            Self::Warning(_) => EventKind::Warning,
        }
    }
}

/// One strict, versioned `PlaybackEventV1` ledger row.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct PlaybackEventV1 {
    /// Stable event identifier.
    pub event_id: String,
    /// Zero-based contiguous sequence.
    pub sequence: u64,
    /// Nanoseconds from the execution monotonic origin.
    pub offset_ns: u64,
    /// Causal parent event identifiers, lexicographically ordered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_event_ids: Vec<String>,
    /// Closed detail variant.
    #[serde(flatten)]
    pub detail: EventDetail,
}

/// One declared, sorted artifact descriptor.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct ArtifactDescriptor {
    /// BLAKE3 digest.
    pub digest: String,
    /// Byte length.
    pub length: u64,
    /// Declared role.
    pub role: String,
}

/// Strict `PlaybackBundleV1` manifest.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct Manifest {
    /// Fixed schema version.
    pub schema_version: u32,
    /// Bundle identity.
    pub bundle_id: String,
    /// Controller-owned execution identity.
    pub execution_id: String,
    /// Trial digest.
    pub source_definition_digest: String,
    /// Source kind.
    pub source_kind: String,
    /// Frozen result state class.
    pub result_state: String,
    /// Frozen integrity state class.
    pub integrity_state: String,
    /// Whether the execution is comparable.
    pub comparability: bool,
    /// Applied redaction policy name.
    pub redaction_policy: String,
    /// BLAKE3 digest and byte length of each selected file.
    pub files: Vec<FileDigest>,
    /// Total event count.
    pub event_count: u64,
    /// Terminal ledger identity (canonical BLAKE3 over the exact rows).
    pub ledger_identity: String,
}

/// Digest and byte length of one manifest-selected file.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct FileDigest {
    /// File path relative to the bundle root.
    pub path: String,
    /// BLAKE3 digest.
    pub digest: String,
    /// Byte length.
    pub length: u64,
}

/// The complete validated bundle: manifest plus its decoded rows and artifacts.
#[derive(Clone, Debug, PartialEq)]
pub struct Bundle {
    /// Strict manifest.
    pub manifest: Manifest,
    /// Canonical redacted ledger rows in sequence order.
    pub events: Vec<PlaybackEventV1>,
    /// Sorted artifact descriptors.
    pub artifacts: Vec<ArtifactDescriptor>,
}

/// Validate a bounded identifier, digest, or public string.
///
/// Blank and over-long values fail closed. Characters are deliberately not
/// restricted (unlike Open Lab call-audit validation); display surfaces escape
/// control and format characters instead. This is the single point every
/// public string passes through.
pub fn validate_identity(field: &str, value: &str) -> Result<(), BundleError> {
    if value.trim().is_empty() || value.len() > MAX_IDENTIFIER_BYTES {
        return Err(BundleError::InvalidIdentity(field.to_owned()));
    }
    Ok(())
}

/// Validate a BLAKE3 digest string: 64 lowercase hex characters.
pub fn validate_digest(field: &str, value: &str) -> Result<(), BundleError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(BundleError::InvalidDigest(field.to_owned()));
    }
    Ok(())
}

/// Validate every bounded identity, digest, and finite numeric value in a detail.
///
/// This is the producer-side redaction-before-retention gate: it runs before an
/// event enters the capture buffer, so a value that fails here can never reach a
/// manifest, ledger, JSON output, or rendered page.
pub fn validate_detail(detail: &EventDetail) -> Result<(), BundleError> {
    match detail {
        EventDetail::ExecutionStarted { source_kind, axes } => {
            validate_identity("source_kind", source_kind)?;
            validate_axes(axes)?;
        }
        EventDetail::ExecutionTerminal {
            source_kind,
            axes,
            terminal_reason,
        } => {
            validate_identity("source_kind", source_kind)?;
            validate_axes(axes)?;
            validate_identity("terminal_reason", terminal_reason)?;
        }
        EventDetail::ModelCallStarted(detail) | EventDetail::ModelCallTerminal(detail) => {
            validate_model_call(detail)?;
        }
        EventDetail::AgentDecision(detail) => {
            validate_identity("transition_kind", &detail.transition_kind)?;
            if let Some(digest) = &detail.input_digest {
                validate_digest("input_digest", digest)?;
            }
            if let Some(digest) = &detail.output_digest {
                validate_digest("output_digest", digest)?;
            }
        }
        EventDetail::ToolStarted(detail) | EventDetail::ToolTerminal(detail) => {
            validate_identity("tool_class", &detail.tool_class)?;
            validate_identity("status_class", &detail.status_class)?;
            if let Some(digest) = &detail.command_digest {
                validate_digest("command_digest", digest)?;
            }
            if let Some(digest) = &detail.output_digest {
                validate_digest("output_digest", digest)?;
            }
        }
        EventDetail::SandboxTransition(detail) => {
            validate_identity("lifecycle_state", &detail.lifecycle_state)?;
            validate_identity("network_policy_class", &detail.network_policy_class)?;
            if let Some(digest) = &detail.image_digest {
                validate_digest("image_digest", digest)?;
            }
            if let Some(digest) = &detail.artifact_digest {
                validate_digest("artifact_digest", digest)?;
            }
        }
        EventDetail::ArtifactFrozen {
            role,
            digest,
            length: _,
        } => {
            validate_identity("role", role)?;
            validate_digest("digest", digest)?;
        }
        EventDetail::VerifierTerminal(detail) | EventDetail::ScoreSelected(detail) => {
            validate_identity("verifier_id", &detail.verifier_id)?;
            if let Some(score_name) = &detail.score_name {
                validate_identity("score_name", score_name)?;
            }
            if let Some(score_value) = detail.score_value
                && !score_value.is_finite()
            {
                return Err(BundleError::NonFinite("score_value".to_owned()));
            }
            if let Some(score_version) = &detail.score_version {
                validate_identity("score_version", score_version)?;
            }
            for digest in &detail.evidence_digests {
                validate_digest("evidence_digest", digest)?;
            }
        }
        EventDetail::Warning(detail) => {
            validate_identity("code", &detail.code)?;
            for parameter in &detail.parameters {
                validate_identity("parameter", parameter)?;
            }
        }
    }
    Ok(())
}

fn validate_axes(axes: &PlaybackOutcomeAxes) -> Result<(), BundleError> {
    validate_identity("result_state", &axes.result_state)?;
    validate_identity("integrity_state", &axes.integrity_state)?;
    Ok(())
}

fn validate_model_call(detail: &ModelCallDetail) -> Result<(), BundleError> {
    validate_identity("trace_id", &detail.trace_id)?;
    validate_identity("status_class", &detail.status_class)?;
    if let Some(digest) = &detail.request_digest {
        validate_digest("request_digest", digest)?;
    }
    if let Some(digest) = &detail.response_digest {
        validate_digest("response_digest", digest)?;
    }
    if let Some(retry) = &detail.retry
        && (retry.maximum_attempts == 0
            || retry.attempts_used == 0
            || retry.attempts_used > retry.maximum_attempts)
    {
        return Err(BundleError::InvalidRetryAccounting);
    }
    Ok(())
}

/// Invalid or nonconforming bundle contract.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BundleError {
    /// An encoded row or file exceeds the existing bundle format's size limit.
    #[error("playback {0} exceeds format size limit")]
    SizeLimit(&'static str),
    /// An identity is blank or unbounded.
    #[error("invalid playback identity {0:?}")]
    InvalidIdentity(String),
    /// A digest is not a 64-character lowercase hex string.
    #[error("invalid playback digest {0:?}")]
    InvalidDigest(String),
    /// A non-finite score or timing value was supplied.
    #[error("non-finite playback numeric value {0:?}")]
    NonFinite(String),
    /// A retry accounting field is inconsistent.
    #[error("invalid playback retry accounting")]
    InvalidRetryAccounting,
}
