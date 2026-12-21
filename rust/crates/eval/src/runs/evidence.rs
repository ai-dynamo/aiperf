// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Permissioned eval evidence: the contract beneath every
//! `/evidence/{opaque_reference}` serving edge.
//!
//! This crate is the library seam beneath the evidence route family; it owns
//! no HTTP surface. A serving lane admits one run and decides who may ask for
//! evidence; this crate decides what may be served:
//!
//! - [`EvidenceScope::open`] (unix) takes retained descriptor custody of the
//!   admitted run directory and binds its identity: the root's device/inode
//!   plus a digest of the exact `plan.json` bytes. Every mint and every
//!   resolution revalidates both, so a replaced or symlink-swapped run root
//!   refuses closed and `plan.json` tampering is detected (the plan is
//!   Protected and written create-new; it never changes legitimately).
//! - [`EvidenceRef`] references are opaque, versioned, and carry identity —
//!   never paths: a trial key, a target kind, and the content digest
//!   observed at mint. Opacity is structural (no filesystem semantics, no
//!   client influence over path selection), not cryptographic: a reference
//!   names its trial in the clear, exactly like the dashboard's trial
//!   URLs. Resolution never trusts the text — the trial key revalidates
//!   through the contracts' safe-segment rules, the run binding and root
//!   identity recheck, and the evidence is re-read through the owning
//!   validated readers and digest-compared before one byte is served.
//! - Trajectory content comes only from [`crate::runs::inspect::inspect`] —
//!   strict decode, dense sequence, payload digests against `blobs.idx`, and
//!   the trial seal — never from a raw file read. Verification records and
//!   artifact members read descriptor-relative from the retained custody with
//!   per-kind byte caps. A reference minted over sealed evidence refuses to
//!   serve that trial if the seal later disappears.
//! - Paging is bounded by the observation contract: row pages default 100 /
//!   maximum 500 records and stop visibly at a byte budget; payload previews
//!   are at most 8 KiB with the original byte length stated; full payload and
//!   artifact content page in byte windows under a per-request cap.
//! - Errors are typed and content-free ([`EvidenceError`]): no protected
//!   paths, no record content, no upstream bodies in messages.
//!
//! An external agent's retained `agent/stdout.txt` transcript is an ordinary
//! artifact target: a validated artifact finalized after the agent phase,
//! never live telemetry. The native raw-capture lane's `raw.jsonl` is served
//! the same way. The capture plane's artifacts (`model_calls.jsonl`,
//! `model_calls_profile_export.json`, `listener-capture.json` and
//! `listener-spool.jsonl`) have no producer and are not targets.
//!
//! Redaction states stay distinguishable end to end: each
//! payload reports [`PayloadState::Full`], [`PayloadState::Elided`], or
//! [`PayloadState::NotRetained`], and the trial header carries the
//! inspection view's sensitivity label. Unknown is never rendered as zero.
//!
//! Seam note: `aiperf-eval-inspect` re-exports [`TrajectoryView`] but not its
//! row/payload types, so payload state and text project through each
//! payload's `Serialize` form (the view model's stable wire shape). The
//! `eval_evidence` integration suite pins that shape.
//!
//! Cost note: every resolution revalidates through the owning readers (a full
//! validated trajectory re-read for row and payload pages). That is
//! deliberate — the digest comparison is the integrity anchor — and callers
//! serving many pages of one trial should cache resolved views keyed by the
//! reference's digest.
//!
//! The reference, target and page types are platform-portable; descriptor
//! custody ([`EvidenceScope`]) is unix-only and its consumers fail closed
//! elsewhere.

#[cfg(unix)]
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;
#[cfg(unix)]
use std::path::{Path, PathBuf};

use crate::model::observe::bounds;
use crate::model::wire::image::is_sha256_hex;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
#[cfg(unix)]
use crate::runs::inspect::{InspectError, TrajectoryView};
#[cfg(unix)]
use aiperf_core::fsio::artifact_file;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use sha2::{Digest as _, Sha256};

/// The detached push plane's contract: package frames, the trajectory
/// package document, and the results server's bounded digest-bound store.
pub mod detached;
/// The shared mint policy: the seal/terminal target sets and the
/// publication fold, owned once for both serving edges.
pub mod mint;

/// The opaque reference's prefix and wire version (`ev1.<base64url(json)>`).
const REFERENCE_PREFIX: &str = "ev1.";

/// The largest accepted encoded reference. A reference names a trial key,
/// a target, and two digests; anything larger is malformed by construction.
pub(crate) const MAX_REFERENCE_CHARS: usize = 16 * 1024;

/// The largest accepted `plan.json` for the scope binding (parity with
/// eval-inspect's metadata bound).
#[cfg(unix)]
const MAX_PLAN_BYTES: u64 = 1024 * 1024;

/// Whole-read cap for one `verify-<g>/verification.json` record.
const VERIFICATION_MAX_BYTES: u64 = 1024 * 1024;

/// Whole-read cap for one whole-read artifact member. Sized to cover a
/// maximal standard-record row (`records.jsonl` rows can reach 16 MiB); a
/// member past the cap refuses with [`EvidenceError::Oversize`] rather than
/// truncating silently.
pub(crate) const ARTIFACT_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// Row-page serialization budget: the contract's 1 MiB page-body bound minus
/// headroom for the page envelope the server wraps around the rows.
pub(crate) const ROW_PAGE_BYTE_BUDGET: usize = bounds::MAX_SNAPSHOT_BYTES - 64 * 1024;

/// Default byte window for payload/artifact content pages (the contract's
/// event-frame bound).
const DEFAULT_CONTENT_PAGE: usize = bounds::MAX_EVENT_FRAME_BYTES;

/// The largest byte window one content page serves.
const MAX_CONTENT_PAGE: usize = bounds::MAX_SNAPSHOT_BYTES;

/// The largest accepted payload role label (`appended[0]`,
/// `rejected tool_calls[12].args`, …).
const MAX_ROLE_CHARS: usize = 128;

/// The domain tag for the scope's plan binding digest.
#[cfg(unix)]
const PLAN_BINDING_DOMAIN: &[u8] = b"aiperf:eval-evidence-scope-v1\0";

/// The failure modes of evidence resolution. Every variant is a fixed,
/// content-free string: no protected paths, no record content, no upstream
/// bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EvidenceError {
    /// The named entity does not exist in the admitted run.
    #[error("the evidence does not exist in the admitted run")]
    NotFound,
    /// The reference is malformed, foreign to this run, names an unsafe
    /// segment, or the admitted run's identity no longer holds (a replaced
    /// root or a changed plan).
    #[error("the reference is not resolvable within the admitted run")]
    OutOfScope,
    /// The evidence failed its validated reads, its seal metadata is
    /// invalid, or a reference minted over sealed evidence now faces an
    /// unsealed trial. Unsealed evidence is never served as validated.
    #[error("the evidence failed validation or its seal no longer holds")]
    UnsealedEvidence,
    /// The evidence content no longer matches the digest the reference was
    /// minted over (including a trial-seal mismatch).
    #[error("the evidence content no longer matches the reference's digest")]
    DigestMismatch,
    /// The evidence exceeds this helper's bounded-read cap.
    #[error("the evidence exceeds its serving bound")]
    Oversize,
    /// A transient or internal failure (I/O, redaction key, entropy).
    #[error("the evidence is temporarily unavailable")]
    Unavailable,
}

impl EvidenceError {
    /// The stable wire token for the typed-error body.
    #[must_use]
    pub fn kind(self) -> &'static str {
        match self {
            Self::NotFound => "not_found",
            Self::OutOfScope => "out_of_scope",
            Self::UnsealedEvidence => "unsealed_evidence",
            Self::DigestMismatch => "digest_mismatch",
            Self::Oversize => "oversize",
            Self::Unavailable => "unavailable",
        }
    }

    /// The HTTP status every serving edge maps this failure to.
    #[must_use]
    pub fn status_code(self) -> u16 {
        match self {
            Self::NotFound => 404,
            Self::OutOfScope => 403,
            Self::UnsealedEvidence | Self::DigestMismatch => 409,
            Self::Oversize => 413,
            Self::Unavailable => 503,
        }
    }
}

/// The paging parameters of one evidence request: the row offset/limit for a
/// trajectory page or the byte offset/limit for a payload/artifact window.
/// Absent parameters select the documented defaults (the paging entry
/// points clamp them to the contract bounds).
#[derive(Clone, Copy, Default)]
pub struct EvidencePage {
    /// The row or byte offset the page starts at.
    pub offset: u64,
    /// The requested row/byte limit; `None` selects the default.
    pub limit: Option<usize>,
}

/// Parses the evidence route's `offset`/`limit` query parameters; unknown
/// parameters are ignored (as the trials route ignores non-cursor keys) and
/// malformed values refuse closed (the serving edge answers a typed
/// `page_invalid`).
#[must_use]
pub fn parse_evidence_page(query: Option<&str>) -> Option<EvidencePage> {
    let mut page = EvidencePage::default();
    let Some(query) = query else {
        return Some(page);
    };
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        match key.as_ref() {
            "offset" => {
                page.offset = value.parse::<u64>().ok()?;
            }
            "limit" => {
                page.limit = Some(value.parse::<usize>().ok()?);
            }
            _ => {}
        }
    }
    Some(page)
}

/// Serves one byte-window page serialized under the snapshot body bound: the
/// requested window (default the contract's event-frame bound, clamped to
/// the page bound — the paging entry point's own clamps) halves until the
/// JSON body fits. A single byte's envelope always fits; hitting the floor
/// regardless fails closed rather than serving an over-bound body.
pub fn paged_json_body<P: Serialize>(
    page: EvidencePage,
    serve: impl Fn(BytePageRequest) -> Result<P, EvidenceError>,
) -> Result<Vec<u8>, EvidenceError> {
    let mut limit = page
        .limit
        .unwrap_or(bounds::MAX_EVENT_FRAME_BYTES)
        .clamp(1, bounds::MAX_SNAPSHOT_BYTES);
    loop {
        let page_out = serve(BytePageRequest {
            offset: page.offset,
            limit: Some(limit),
        })?;
        let body = serde_json::to_vec(&page_out).map_err(|_| EvidenceError::Unavailable)?;
        if body.len() <= bounds::MAX_SNAPSHOT_BYTES {
            return Ok(body);
        }
        if limit <= 1 {
            return Err(EvidenceError::Oversize);
        }
        limit = (limit / 2).max(1);
    }
}

/// How much of one trial's validated content a scope discloses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disclosure {
    /// The run owner's own validated content (the local loopback viewer):
    /// payloads render in full. Producer-redacted trials still render
    /// through the forced redactor — a producer-elided log never prints raw
    /// labels under a Protected claim.
    Full,
    /// The keyed-redacted projection (`eval inspect --redact` semantics) for
    /// surfaces beyond the owner: payloads elide to their lengths and
    /// user-derived labels pseudonymize under the run's Protected key.
    Redacted,
}

/// What one opaque reference names within one trial.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EvidenceTarget {
    /// The trial's validated trajectory: paged rows with bounded previews.
    Trajectory,
    /// The full content of one payload within the trajectory, addressed by
    /// the record's sequence number and the payload's role label in that
    /// record (`appended[0]`, `tools`, `sampling`, `message`,
    /// `tool_calls[1].args`, `args`, `output`, and the format-error
    /// `rejected …` roles), paged in byte windows.
    TrajectoryPayload {
        /// The record's dense sequence number.
        seq: u64,
        /// The payload's role label within the record.
        role: String,
    },
    /// One verify generation's record (`verify-<g>/verification.json`).
    Verification {
        /// The verification generation.
        generation: u32,
    },
    /// The trial's frozen `patch.diff`.
    Patch,
    /// The trial's journaled standard records (`records.jsonl`).
    Records,
    /// The native client raw-capture lane (`raw.jsonl`; only with
    /// `capture.raw`).
    RawCapture,
    /// One verify generation's captured stdout (`verify-<g>/stdout.txt`).
    VerifyStdout {
        /// The verification generation.
        generation: u32,
    },
    /// One verify generation's captured stderr (`verify-<g>/stderr.txt`).
    VerifyStderr {
        /// The verification generation.
        generation: u32,
    },
    /// Phase-end capture: the external agent's retained transcript
    /// (`agent/stdout.txt`).
    ExternalTranscript,
}

const TARGET_TRAJECTORY: &str = "trajectory";
const TARGET_TRAJECTORY_PAYLOAD: &str = "trajectory_payload";
const TARGET_VERIFICATION: &str = "verification";
const TARGET_PATCH: &str = "patch";
const TARGET_RECORDS: &str = "records";
const TARGET_RAW_CAPTURE: &str = "raw_capture";
const TARGET_VERIFY_STDOUT: &str = "verify_stdout";
const TARGET_VERIFY_STDERR: &str = "verify_stderr";
const TARGET_EXTERNAL_TRANSCRIPT: &str = "external_transcript";

impl EvidenceTarget {
    /// Whether the target reads through the validated trajectory path.
    fn is_trajectory(&self) -> bool {
        matches!(self, Self::Trajectory | Self::TrajectoryPayload { .. })
    }

    /// The wire token plus its parameter arms.
    fn wire(&self) -> (&'static str, Option<u64>, Option<&str>, Option<u32>) {
        match self {
            Self::Trajectory => (TARGET_TRAJECTORY, None, None, None),
            Self::TrajectoryPayload { seq, role } => {
                (TARGET_TRAJECTORY_PAYLOAD, Some(*seq), Some(role), None)
            }
            Self::Verification { generation } => {
                (TARGET_VERIFICATION, None, None, Some(*generation))
            }
            Self::Patch => (TARGET_PATCH, None, None, None),
            Self::Records => (TARGET_RECORDS, None, None, None),
            Self::RawCapture => (TARGET_RAW_CAPTURE, None, None, None),
            Self::VerifyStdout { generation } => {
                (TARGET_VERIFY_STDOUT, None, None, Some(*generation))
            }
            Self::VerifyStderr { generation } => {
                (TARGET_VERIFY_STDERR, None, None, Some(*generation))
            }
            Self::ExternalTranscript => (TARGET_EXTERNAL_TRANSCRIPT, None, None, None),
        }
    }

    /// Whether the detached push plane carries this target (the closed
    /// allowlist the results server admits). Per-payload references page
    /// within the trial's trajectory package and are never pushed alone.
    #[must_use]
    pub fn is_detached_pushable(&self) -> bool {
        !matches!(self, Self::TrajectoryPayload { .. })
    }

    /// The detached plane's per-package byte cap by kind: the trajectory
    /// package and the artifact members share the maximal-member cap;
    /// non-pushable targets have no cap because they never push.
    #[must_use]
    pub fn detached_package_cap(&self) -> Option<u64> {
        match self {
            Self::Trajectory => Some(ARTIFACT_MAX_BYTES),
            Self::TrajectoryPayload { .. } => None,
            _ => self.artifact_location().map(|(_, _, cap)| cap),
        }
    }

    /// One artifact member's location: the optional verify subdirectory under
    /// the trial directory, the file name, and its whole-read byte cap.
    fn artifact_location(&self) -> Option<(Option<String>, &'static str, u64)> {
        match self {
            Self::Verification { generation } => Some((
                Some(format!("verify-{generation}")),
                "verification.json",
                VERIFICATION_MAX_BYTES,
            )),
            Self::VerifyStdout { generation } => Some((
                Some(format!("verify-{generation}")),
                "stdout.txt",
                ARTIFACT_MAX_BYTES,
            )),
            Self::VerifyStderr { generation } => Some((
                Some(format!("verify-{generation}")),
                "stderr.txt",
                ARTIFACT_MAX_BYTES,
            )),
            Self::Patch => Some((None, "patch.diff", ARTIFACT_MAX_BYTES)),
            Self::Records => Some((None, "records.jsonl", ARTIFACT_MAX_BYTES)),
            Self::RawCapture => Some((None, "raw.jsonl", ARTIFACT_MAX_BYTES)),
            Self::ExternalTranscript => {
                Some((Some("agent".to_owned()), "stdout.txt", ARTIFACT_MAX_BYTES))
            }
            Self::Trajectory | Self::TrajectoryPayload { .. } => None,
        }
    }
}

/// How one payload stood at read time (mirrors the inspection view's
/// payload states; spec invariant 5 keeps them distinguishable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PayloadState {
    /// A verified payload: content is served.
    Full,
    /// A payload elided by the producer or by the disclosure policy; only
    /// its length survives.
    Elided,
    /// A stored reference whose payload the directory never retained (a
    /// summary-mode log).
    NotRetained,
}

/// An opaque evidence reference. Carries identity (trial key, target) and
/// the mint-time content digest — never a path. Obtain it from
/// [`EvidenceScope::mint`]; hand the [`EvidenceRef::encode`] text to clients
/// and accept it back through [`EvidenceScope`]'s resolvers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceRef {
    /// The minting scope's plan binding (64 lowercase hex).
    plan: String,
    /// The trial the evidence belongs to.
    trial: TrialKey,
    /// What within the trial is named.
    target: EvidenceTarget,
    /// The content digest observed at mint (64 lowercase hex): the exact-bytes
    /// trajectory SHA-256 for trajectory targets, the member's SHA-256 for
    /// artifact targets.
    digest: String,
    /// Whether the trial seal verified at mint (trajectory targets only).
    sealed: bool,
}

/// The reference's decoded wire form (strict: unknown fields refuse).
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RefWire {
    plan: String,
    profile: String,
    task: String,
    repetition: u32,
    trial: u32,
    target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    generation: Option<u32>,
    digest: String,
    sealed: bool,
}

impl EvidenceRef {
    /// The detached mint's constructor: a reference over content the producer
    /// will push and the serving edge will hold — the digest binds the exact
    /// pushed bytes (the canonical trajectory package, or the artifact
    /// member's bytes exactly as [`EvidenceScope::mint`] binds them).
    /// Crate-internal: every other reference comes from a validated
    /// [`EvidenceScope::mint`] or a decoded wire form.
    pub(crate) fn from_parts(
        plan: String,
        trial: TrialKey,
        target: EvidenceTarget,
        digest: String,
        sealed: bool,
    ) -> Self {
        Self {
            plan,
            trial,
            target,
            digest,
            sealed,
        }
    }

    /// The trial the reference names.
    #[must_use]
    pub fn trial(&self) -> &TrialKey {
        &self.trial
    }

    /// The named target within the trial.
    #[must_use]
    pub fn target(&self) -> &EvidenceTarget {
        &self.target
    }

    /// The mint-time content digest.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Whether the trial seal verified at mint (always `false` for
    /// artifact targets, which carry no seal).
    #[must_use]
    pub fn sealed(&self) -> bool {
        self.sealed
    }

    /// The opaque wire text. Serialization of this fixed shape cannot
    /// legitimately fail; a failure fails closed.
    pub fn encode(&self) -> Result<String, EvidenceError> {
        let (target, seq, role, generation) = self.target.wire();
        let wire = RefWire {
            plan: self.plan.clone(),
            profile: self.trial.repetition.endpoint_profile_id.clone(),
            task: self.trial.repetition.task_id.clone(),
            repetition: self.trial.repetition.repetition_index,
            trial: self.trial.trial_index,
            target: target.to_owned(),
            seq,
            role: role.map(str::to_owned),
            generation,
            digest: self.digest.clone(),
            sealed: self.sealed,
        };
        let bytes = serde_json::to_vec(&wire).map_err(|_| EvidenceError::Unavailable)?;
        Ok(format!(
            "{REFERENCE_PREFIX}{}",
            URL_SAFE_NO_PAD.encode(bytes)
        ))
    }

    /// Decode an opaque reference. Any defect — wrong prefix, bad encoding,
    /// unknown or missing fields, unsafe segments, malformed digests,
    /// inconsistent target arms — refuses closed as
    /// [`EvidenceError::OutOfScope`]; nothing about the text is trusted.
    pub fn decode(text: &str) -> Result<Self, EvidenceError> {
        if text.len() > MAX_REFERENCE_CHARS {
            return Err(EvidenceError::OutOfScope);
        }
        let encoded = text
            .strip_prefix(REFERENCE_PREFIX)
            .ok_or(EvidenceError::OutOfScope)?;
        let bytes = URL_SAFE_NO_PAD
            .decode(encoded)
            .map_err(|_| EvidenceError::OutOfScope)?;
        let wire: RefWire =
            serde_json::from_slice(&bytes).map_err(|_| EvidenceError::OutOfScope)?;
        Self::from_wire(wire)
    }

    /// Validate a decoded wire form into a reference.
    fn from_wire(wire: RefWire) -> Result<Self, EvidenceError> {
        if !is_sha256_hex(&wire.plan) || !is_sha256_hex(&wire.digest) {
            return Err(EvidenceError::OutOfScope);
        }
        let repetition = RepetitionKey {
            endpoint_profile_id: wire.profile,
            task_id: wire.task,
            repetition_index: wire.repetition,
        };
        repetition
            .validate()
            .map_err(|_| EvidenceError::OutOfScope)?;
        let trial = TrialKey {
            repetition,
            trial_index: wire.trial,
        };
        let target = match wire.target.as_str() {
            TARGET_TRAJECTORY => {
                if wire.seq.is_some() || wire.role.is_some() || wire.generation.is_some() {
                    return Err(EvidenceError::OutOfScope);
                }
                EvidenceTarget::Trajectory
            }
            TARGET_TRAJECTORY_PAYLOAD => {
                let (Some(seq), Some(role)) = (wire.seq, wire.role) else {
                    return Err(EvidenceError::OutOfScope);
                };
                if wire.generation.is_some() || role.is_empty() || role.len() > MAX_ROLE_CHARS {
                    return Err(EvidenceError::OutOfScope);
                }
                EvidenceTarget::TrajectoryPayload { seq, role }
            }
            TARGET_VERIFICATION | TARGET_VERIFY_STDOUT | TARGET_VERIFY_STDERR => {
                let Some(generation) = wire.generation else {
                    return Err(EvidenceError::OutOfScope);
                };
                if wire.seq.is_some() || wire.role.is_some() {
                    return Err(EvidenceError::OutOfScope);
                }
                match wire.target.as_str() {
                    TARGET_VERIFICATION => EvidenceTarget::Verification { generation },
                    TARGET_VERIFY_STDOUT => EvidenceTarget::VerifyStdout { generation },
                    _ => EvidenceTarget::VerifyStderr { generation },
                }
            }
            TARGET_PATCH | TARGET_RECORDS | TARGET_RAW_CAPTURE | TARGET_EXTERNAL_TRANSCRIPT => {
                if wire.seq.is_some() || wire.role.is_some() || wire.generation.is_some() {
                    return Err(EvidenceError::OutOfScope);
                }
                match wire.target.as_str() {
                    TARGET_PATCH => EvidenceTarget::Patch,
                    TARGET_RECORDS => EvidenceTarget::Records,
                    TARGET_RAW_CAPTURE => EvidenceTarget::RawCapture,
                    _ => EvidenceTarget::ExternalTranscript,
                }
            }
            _ => return Err(EvidenceError::OutOfScope),
        };
        // The seal arm exists only on trajectory targets; a set flag anywhere
        // else is a malformed reference, not evidence state.
        if !target.is_trajectory() && wire.sealed {
            return Err(EvidenceError::OutOfScope);
        }
        Ok(Self {
            plan: wire.plan,
            trial,
            target,
            digest: wire.digest,
            sealed: wire.sealed,
        })
    }
}

/// A row-page request: the record offset (the sink's dense sequence) and an
/// optional row limit (default 100, clamped to the contract's 500 maximum).
#[derive(Clone, Copy, Debug, Default)]
pub struct RowPageRequest {
    /// The first record sequence to serve.
    pub offset: u64,
    /// The most rows to serve; `None` selects the default. A `0` limit
    /// clamps up to one row.
    pub limit: Option<usize>,
}

/// A byte-window request over payload or artifact content.
#[derive(Clone, Copy, Debug, Default)]
pub struct BytePageRequest {
    /// The first byte to serve.
    pub offset: u64,
    /// The most bytes to serve; `None` selects the default (64 KiB), clamped
    /// to the 1 MiB per-request body bound. A `0` limit clamps up to one byte.
    pub limit: Option<usize>,
}

/// One payload's bounded preview within a row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PayloadPreview {
    /// The payload's role in the record.
    pub role: String,
    /// Its read-time state.
    pub state: PayloadState,
    /// The original payload byte length.
    pub bytes: u64,
    /// Up to 8 KiB of the payload text (present only for
    /// [`PayloadState::Full`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
    /// Whether the preview is shorter than the full text; the full content is
    /// paged through a [`EvidenceTarget::TrajectoryPayload`] reference.
    pub truncated: bool,
}

/// One paged trajectory row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct EvidenceRow {
    /// The record's dense sequence number.
    pub seq: u64,
    /// Nanoseconds from the first record's timestamp.
    pub offset_ns: i64,
    /// The session's delegation path (`[]` is the root session).
    pub path: String,
    /// The event's wire kind name.
    pub kind: String,
    /// The stable one-line summary (labels, counts, enum kinds — never
    /// payload text).
    pub summary: String,
    /// The record's payload previews, in contract order.
    pub payloads: Vec<PayloadPreview>,
}

/// A trial's validated trajectory header: seal state, sensitivity label,
/// digest, and counters — never payload content.
#[derive(Clone, Debug, Serialize)]
pub struct TrajectoryHeader {
    /// The trial identity as rendered under the scope's disclosure policy.
    pub trial: String,
    /// Whether the trial seal verified the trajectory digest and count.
    pub sealed: bool,
    /// The inspection view's sensitivity label (`sensitive`,
    /// `env_sourced_redacted_non_byte_exact_sensitive`, or `redacted`).
    pub sensitivity: String,
    /// Lowercase hex SHA-256 of the exact `trajectory.jsonl` bytes.
    pub trajectory_sha256: String,
    /// The number of records in the log.
    pub record_count: u64,
    /// Sessions observed (root plus delegated children).
    pub sessions: u64,
    /// Model calls that settled successfully.
    pub model_calls_completed: u64,
    /// Model calls that failed with a typed provider class.
    pub model_calls_failed: u64,
    /// Model outputs rejected as malformed.
    pub format_errors: u64,
    /// Tool calls that terminated.
    pub tool_calls_completed: u64,
    /// Uncached input tokens charged.
    pub uncached_input_tokens: u64,
    /// Cached input tokens observed.
    pub cached_input_tokens: u64,
    /// Output tokens generated.
    pub output_tokens: u64,
    /// The root session's stop reason, in its wire form, when it stopped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<String>,
    /// The root session's folded wall time, when it stopped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall_time_ns: Option<u64>,
    /// The raw-capture lane's label, when the trial ran with
    /// `capture.raw` (not trajectory-sealed; redaction-projected under
    /// [`Disclosure::Redacted`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client_capture: Option<serde_json::Value>,
}

/// The serving edge's attestation class for one trajectory page's content.
/// Served with every row page so the browser never presents one edge's
/// verification posture as the other's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceAttestation {
    /// The serving edge re-ran the validated read (strict decode, payload
    /// digests, the trial seal) under its own descriptor custody at serve
    /// time — the local loopback edge.
    Custody,
    /// The producer minted the package under its own custody and the serving
    /// edge re-verified the stored package's digest at serve time; the
    /// raw-trajectory digest, count, and seal claims are producer-attested —
    /// the detached push edge.
    ProducerAttested,
}

/// One page of validated trajectory rows.
#[derive(Clone, Debug, Serialize)]
pub struct TrajectoryRowPage {
    /// Which edge's verification posture applies to this page.
    pub attestation: EvidenceAttestation,
    /// The trial identity as rendered under the scope's disclosure policy.
    pub trial: String,
    /// Whether the trial seal verified.
    pub sealed: bool,
    /// The inspection view's sensitivity label.
    pub sensitivity: String,
    /// Lowercase hex SHA-256 of the exact log bytes.
    pub trajectory_sha256: String,
    /// The total number of records in the log.
    pub record_count: u64,
    /// The offset this page starts at.
    pub offset: u64,
    /// The rows served.
    pub rows: Vec<EvidenceRow>,
    /// The offset of the next page; absent at the end of the log.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<u64>,
    /// Whether the page stopped early at the byte budget (visible, never
    /// silent; resume at `next_offset`).
    pub truncated: bool,
}

/// One byte window of one trajectory payload's content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PayloadContentPage {
    /// The payload's read-time state.
    pub state: PayloadState,
    /// The original payload byte length.
    pub payload_bytes: u64,
    /// The byte length of the served text (the paging extent; invalid UTF-8
    /// in the original payload was replaced at inspection).
    pub text_bytes: u64,
    /// The offset this window starts at.
    pub offset: u64,
    /// The window's text (empty for elided and unretained payloads — their
    /// states, not their content, are what survives).
    pub content: String,
    /// The offset of the next window; absent at the end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<u64>,
}

/// One byte window of one verification record or artifact member.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ArtifactBytePage {
    /// The member's total byte length.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the member's whole bytes at serve time (equal
    /// to the reference's digest — a mismatch refuses before this page
    /// exists).
    pub sha256: String,
    /// The offset this window starts at.
    pub offset: u64,
    /// The window's lossy-UTF-8 text (a split multi-byte code point at a
    /// window edge renders as a replacement character, exactly as the
    /// inspection view renders). A display rendering only — never the byte
    /// authority.
    pub content: String,
    /// The offset of the next window; absent at the end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<u64>,
}

/// One admitted run directory's evidence surface. Cheap to share (`Send` +
/// `Sync`); every operation revalidates the run's identity.
#[cfg(unix)]
#[derive(Debug)]
pub struct EvidenceScope {
    /// Retained descriptor custody of the admitted run directory. Artifact
    /// resolution walks descriptor-relative from here, so replacing the run
    /// directory's *path* cannot redirect those reads.
    custody: fs::File,
    /// The canonicalized run root, used only for the inspection entry (which
    /// performs its own no-follow validation walk).
    canonical_root: PathBuf,
    /// The admitted root's device/inode; a path that no longer names this
    /// directory is a replaced root and refuses.
    root_identity: (u64, u64),
    /// SHA-256 over [`PLAN_BINDING_DOMAIN`] and the exact `plan.json` bytes,
    /// read descriptor-relative at open and re-read at every operation.
    plan_binding: String,
    /// The disclosure policy for trajectory content.
    redact: bool,
}

#[cfg(unix)]
impl EvidenceScope {
    /// Admits one validated run directory. The caller — never a
    /// browser-supplied path string — chooses the directory; this binds its
    /// identity. Fails closed on a symlinked or missing root, a non-directory,
    /// or an unreadable/oversize `plan.json`.
    pub fn open(run_dir: &Path, disclosure: Disclosure) -> Result<Self, EvidenceError> {
        // Normalize first (a trailing slash would make symlink_metadata
        // follow), then refuse a symlinked root, mirroring the inspection
        // entry's posture.
        let normalized: PathBuf = run_dir.components().collect();
        if fs::symlink_metadata(&normalized)
            .map(|metadata| metadata.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(EvidenceError::OutOfScope);
        }
        let canonical = normalized
            .canonicalize()
            .map_err(|error| match error.kind() {
                std::io::ErrorKind::NotFound => EvidenceError::NotFound,
                _ => EvidenceError::Unavailable,
            })?;
        if !canonical.is_dir() {
            return Err(EvidenceError::NotFound);
        }
        let custody = artifact_file::open_run_directory(&canonical)
            .map_err(|_| EvidenceError::Unavailable)?;
        Self::bind(custody, canonical, disclosure)
    }

    /// Adopts an ALREADY-HELD directory custody (a second descriptor from
    /// `File::try_clone` of the admission's held handle) instead of opening
    /// the path: the identity is the descriptor the caller captured at its
    /// admission edge, so a same-path replacement landing between that
    /// admission and this scope's first use can never bind the successor
    /// under the admitted identity. `run_dir` still names the admitted
    /// directory — canonicalized here for the inspection entry's target (its
    /// own no-follow validation walk) and the revalidation probe, both of
    /// which compare the path's current identity against the descriptor's
    /// (a same-path replacement mismatches and refuses).
    pub fn adopt(
        custody: fs::File,
        run_dir: &Path,
        disclosure: Disclosure,
    ) -> Result<Self, EvidenceError> {
        let normalized: PathBuf = run_dir.components().collect();
        let canonical = normalized
            .canonicalize()
            .map_err(|error| match error.kind() {
                std::io::ErrorKind::NotFound => EvidenceError::NotFound,
                _ => EvidenceError::Unavailable,
            })?;
        Self::bind(custody, canonical, disclosure)
    }

    /// The shared binding body: the held descriptor's identity (fstat, never
    /// the path) plus the plan binding read descriptor-relative beneath it.
    fn bind(
        custody: fs::File,
        canonical_root: PathBuf,
        disclosure: Disclosure,
    ) -> Result<Self, EvidenceError> {
        let metadata = custody.metadata().map_err(|_| EvidenceError::Unavailable)?;
        if !metadata.is_dir() {
            return Err(EvidenceError::NotFound);
        }
        let plan_binding = read_plan_binding(&custody)?;
        Ok(Self {
            custody,
            canonical_root,
            root_identity: (metadata.dev(), metadata.ino()),
            plan_binding,
            redact: matches!(disclosure, Disclosure::Redacted),
        })
    }

    /// The scope's plan binding (64 lowercase hex). This is the evidence
    /// surface's own digest over the exact `plan.json` bytes — a binding, not
    /// the journal's canonical-serialization plan digest the server uses as
    /// the run id.
    #[must_use]
    pub fn plan_binding(&self) -> &str {
        &self.plan_binding
    }

    /// Revalidate the admitted identity: the served path must still name the
    /// directory custody was taken on — DIRECTLY, never through a planted
    /// symlink — and `plan.json` must still hash to the bound digest. The
    /// root check is `symlink_metadata`, never a following stat: a symlink
    /// planted at the root whose target is the moved-aside original would
    /// resolve to the original's own device/inode under a following stat and
    /// pass, after which the path no longer names the admitted directory
    /// (and a later re-pointed link would walk the inspection entry
    /// elsewhere).
    fn revalidate(&self) -> Result<(), EvidenceError> {
        let metadata =
            fs::symlink_metadata(&self.canonical_root).map_err(|_| EvidenceError::OutOfScope)?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(EvidenceError::OutOfScope);
        }
        if (metadata.dev(), metadata.ino()) != self.root_identity {
            return Err(EvidenceError::OutOfScope);
        }
        if read_plan_binding(&self.custody)? != self.plan_binding {
            return Err(EvidenceError::OutOfScope);
        }
        Ok(())
    }

    /// Mint an opaque reference to one in-scope entity. Minting performs the
    /// full validated read — the reference binds the exact content observed
    /// (the trajectory's exact-bytes SHA-256 and seal state, or the artifact
    /// member's SHA-256) — so a missing entity refuses here, not at serve
    /// time.
    pub fn mint(
        &self,
        trial: &TrialKey,
        target: &EvidenceTarget,
    ) -> Result<EvidenceRef, EvidenceError> {
        self.revalidate()?;
        let (digest, sealed) = if target.is_trajectory() {
            let view = self.inspected_view(trial)?;
            if let EvidenceTarget::TrajectoryPayload { seq, role } = target {
                let located = view
                    .rows
                    .iter()
                    .find(|row| row.seq == *seq)
                    .and_then(|row| row.payloads.iter().find(|payload| payload.role == *role));
                if located.is_none() {
                    return Err(EvidenceError::NotFound);
                }
            }
            (view.header.trajectory_sha256.clone(), view.header.sealed)
        } else {
            (self.mint_artifact_digest(trial, target)?, false)
        };
        Ok(EvidenceRef {
            plan: self.plan_binding.clone(),
            trial: trial.clone(),
            target: target.clone(),
            digest,
            sealed,
        })
    }

    /// Mints the per-payload references for one trial's over-preview
    /// payloads: every full payload whose original byte length exceeds the
    /// preview bound gets a `seq:role` reference sharing the trajectory
    /// reference's digest and seal state (the payload windows read through
    /// the same validated trajectory). The trajectory reference must be
    /// this trial's just-minted one — a stale digest refuses rather than
    /// publishing references against drifted content.
    pub fn mint_payload_references(
        &self,
        trial: &TrialKey,
        trajectory: &EvidenceRef,
    ) -> Result<Vec<(String, EvidenceRef)>, EvidenceError> {
        self.revalidate()?;
        if !matches!(trajectory.target, EvidenceTarget::Trajectory) {
            return Err(EvidenceError::OutOfScope);
        }
        let view = self.inspected_view(trial)?;
        if view.header.trajectory_sha256 != trajectory.digest {
            return Err(EvidenceError::DigestMismatch);
        }
        let mut out = Vec::new();
        for row in &view.rows {
            for payload in &row.payloads {
                let (state, bytes, _text) = payload_value(&payload.payload)?;
                if matches!(state, PayloadState::Full)
                    && bytes > bounds::MAX_PREVIEW_FIELD_BYTES as u64
                {
                    out.push((
                        format!("{}:{}", row.seq, payload.role),
                        EvidenceRef::from_parts(
                            trajectory.plan.clone(),
                            trial.clone(),
                            EvidenceTarget::TrajectoryPayload {
                                seq: row.seq,
                                role: payload.role.clone(),
                            },
                            trajectory.digest.clone(),
                            trajectory.sealed,
                        ),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Resolve a trajectory reference to its header (seal state, sensitivity
    /// label, digest, counters; never payload content).
    pub fn trajectory_header(
        &self,
        reference: &EvidenceRef,
    ) -> Result<TrajectoryHeader, EvidenceError> {
        let view = self.trajectory_gate(reference)?;
        Ok(TrajectoryHeader {
            trial: view.header.identity.clone(),
            sealed: view.header.sealed,
            sensitivity: view.header.sensitivity.to_owned(),
            trajectory_sha256: view.header.trajectory_sha256.clone(),
            record_count: view.header.record_count,
            sessions: view.header.sessions,
            model_calls_completed: view.header.model_calls_completed,
            model_calls_failed: view.header.model_calls_failed,
            format_errors: view.header.format_errors,
            tool_calls_completed: view.header.tool_calls_completed,
            uncached_input_tokens: view.header.uncached_input_tokens,
            cached_input_tokens: view.header.cached_input_tokens,
            output_tokens: view.header.output_tokens,
            stop: view.header.stop.clone(),
            wall_time_ns: view.header.wall_time_ns,
            client_capture: view.client_capture.clone(),
        })
    }

    /// Page a trajectory reference's rows with bounded payload previews. The
    /// page stops at the row limit or visibly at the byte budget, whichever
    /// comes first; `next_offset` resumes. One record whose previews alone
    /// exceed the budget is served by itself (its payloads remain
    /// individually pageable); the serving route's body bound is the final
    /// guard.
    pub fn trajectory_rows(
        &self,
        reference: &EvidenceRef,
        page: RowPageRequest,
    ) -> Result<TrajectoryRowPage, EvidenceError> {
        if !matches!(reference.target, EvidenceTarget::Trajectory) {
            return Err(EvidenceError::OutOfScope);
        }
        let view = self.trajectory_gate(reference)?;
        let limit = page
            .limit
            .unwrap_or(bounds::DEFAULT_EVENT_PAGE)
            .clamp(1, bounds::MAX_EVENT_PAGE);
        let total = view.rows.len() as u64;
        let offset = page.offset.min(total);
        let mut rows = Vec::new();
        let mut budget = 0_usize;
        let mut end = offset;
        let mut truncated = false;
        for row in view.rows.iter().skip(offset as usize).take(limit) {
            let mut payloads = Vec::with_capacity(row.payloads.len());
            for payload in &row.payloads {
                payloads.push(project_payload(&payload.role, &payload.payload)?);
            }
            let projected = EvidenceRow {
                seq: row.seq,
                offset_ns: row.offset_ns,
                path: row.path.clone(),
                kind: row.kind.to_owned(),
                summary: row.summary.clone(),
                payloads,
            };
            let size = serde_json::to_vec(&projected)
                .map_err(|_| EvidenceError::Unavailable)?
                .len();
            if !rows.is_empty() && budget + size > ROW_PAGE_BYTE_BUDGET {
                truncated = true;
                break;
            }
            budget += size;
            end = row.seq + 1;
            rows.push(projected);
        }
        let next_offset = (end < total).then_some(end);
        Ok(TrajectoryRowPage {
            attestation: EvidenceAttestation::Custody,
            trial: view.header.identity.clone(),
            sealed: view.header.sealed,
            sensitivity: view.header.sensitivity.to_owned(),
            trajectory_sha256: view.header.trajectory_sha256.clone(),
            record_count: total,
            offset,
            rows,
            next_offset,
            truncated,
        })
    }

    /// Page one trajectory payload's full content in byte windows. Elided and
    /// unretained payloads report their state with empty content; their
    /// original length survives in `payload_bytes`.
    pub fn trajectory_payload(
        &self,
        reference: &EvidenceRef,
        page: BytePageRequest,
    ) -> Result<PayloadContentPage, EvidenceError> {
        let EvidenceTarget::TrajectoryPayload { seq, role } = &reference.target else {
            return Err(EvidenceError::OutOfScope);
        };
        let view = self.trajectory_gate(reference)?;
        let row = view
            .rows
            .iter()
            .find(|row| row.seq == *seq)
            .ok_or(EvidenceError::NotFound)?;
        let payload = row
            .payloads
            .iter()
            .find(|payload| payload.role == *role)
            .ok_or(EvidenceError::NotFound)?;
        let (state, payload_bytes, text) = payload_value(&payload.payload)?;
        let Some(text) = text else {
            return Ok(PayloadContentPage {
                state,
                payload_bytes,
                text_bytes: 0,
                offset: page.offset,
                content: String::new(),
                next_offset: None,
            });
        };
        let bytes = text.as_bytes();
        let (content, next_offset) = byte_window(bytes, page);
        Ok(PayloadContentPage {
            state,
            payload_bytes,
            text_bytes: bytes.len() as u64,
            offset: page.offset,
            content,
            next_offset,
        })
    }

    /// Page one verification record's or artifact member's bytes. The member
    /// re-reads descriptor-relative from the retained custody under its
    /// per-kind cap and must still hash to the reference's digest.
    pub fn artifact_bytes(
        &self,
        reference: &EvidenceRef,
        page: BytePageRequest,
    ) -> Result<ArtifactBytePage, EvidenceError> {
        self.check_scope(reference)?;
        if reference.target.is_trajectory() {
            return Err(EvidenceError::OutOfScope);
        }
        let (dir, name, cap) = self.artifact_entry(&reference.trial, &reference.target)?;
        let bytes = read_bounded_at(&dir, name, cap)?;
        let sha256 = format!("{:x}", Sha256::digest(&bytes));
        if sha256 != reference.digest {
            return Err(EvidenceError::DigestMismatch);
        }
        let (content, next_offset) = byte_window(&bytes, page);
        Ok(ArtifactBytePage {
            bytes: bytes.len() as u64,
            sha256,
            offset: page.offset,
            content,
            next_offset,
        })
    }

    /// The scope-binding check shared by every resolution: the reference must
    /// belong to this run, and the run's identity must still hold.
    fn check_scope(&self, reference: &EvidenceRef) -> Result<(), EvidenceError> {
        if reference.plan != self.plan_binding {
            return Err(EvidenceError::OutOfScope);
        }
        self.revalidate()
    }

    /// The trajectory resolution gate: scope check, validated read through
    /// the inspection entry, and the mint-time digest and seal state must
    /// both still hold.
    fn trajectory_gate(&self, reference: &EvidenceRef) -> Result<TrajectoryView, EvidenceError> {
        self.check_scope(reference)?;
        if !reference.target.is_trajectory() {
            return Err(EvidenceError::OutOfScope);
        }
        let view = self.inspected_view(&reference.trial)?;
        if view.header.trajectory_sha256 != reference.digest {
            return Err(EvidenceError::DigestMismatch);
        }
        if reference.sealed && !view.header.sealed {
            // A reference minted over sealed evidence never silently
            // downgrades to serving the unsealed trial.
            return Err(EvidenceError::UnsealedEvidence);
        }
        Ok(view)
    }

    /// One validated inspection of the trial: the run-layout selector is
    /// derived from the (already segment-validated) trial key; the
    /// inspection entry re-performs the strict decode, payload digest checks,
    /// and seal verification — all descriptor-relative beneath the admitted
    /// run's held custody, so a same-path replacement (even an ABA restore)
    /// can never bind a successor's content under the admitted identity. The
    /// serve path's gate re-validates and digest-checks at every read
    /// ([`Self::trajectory_gate`]).
    fn inspected_view(&self, trial: &TrialKey) -> Result<TrajectoryView, EvidenceError> {
        let selector = format!(
            "{}/{}/rep-{}/trial-{}",
            trial.repetition.endpoint_profile_id,
            trial.repetition.task_id,
            trial.repetition.repetition_index,
            trial.trial_index
        );
        let trial_dir = self.trial_custody(trial)?;
        crate::runs::inspect::inspect_beneath(&self.custody, &trial_dir, &selector, self.redact)
            .map_err(map_inspect_error)
    }

    /// One artifact member's mint digest: the member hashes its bounded
    /// in-memory read (past the cap, the read refuses oversize).
    fn mint_artifact_digest(
        &self,
        trial: &TrialKey,
        target: &EvidenceTarget,
    ) -> Result<String, EvidenceError> {
        let (dir, name, cap) = self.artifact_entry(trial, target)?;
        let bytes = read_bounded_at(&dir, name, cap)?;
        Ok(format!("{:x}", Sha256::digest(&bytes)))
    }

    /// One artifact member's bytes and digest, read descriptor-relative from
    /// the retained custody under its per-kind cap — the detached producer's
    /// package body ([`detached`]).
    fn read_artifact(
        &self,
        trial: &TrialKey,
        target: &EvidenceTarget,
    ) -> Result<(Vec<u8>, String), EvidenceError> {
        let (dir, name, cap) = self.artifact_entry(trial, target)?;
        let bytes = read_bounded_at(&dir, name, cap)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        Ok((bytes, digest))
    }

    /// Resolve one artifact target's parent-directory custody, file name, and
    /// whole-read byte cap, walking descriptor-relative from the retained
    /// custody.
    fn artifact_entry(
        &self,
        trial: &TrialKey,
        target: &EvidenceTarget,
    ) -> Result<(fs::File, &'static str, u64), EvidenceError> {
        let Some((subdirectory, name, cap)) = target.artifact_location() else {
            return Err(EvidenceError::OutOfScope);
        };
        let trial_dir = self.trial_custody(trial)?;
        let dir = match &subdirectory {
            Some(subdirectory) => {
                artifact_file::open_directory_at(&trial_dir, subdirectory).map_err(walk_error)?
            }
            None => trial_dir,
        };
        Ok((dir, name, cap))
    }

    /// Walk `trials/<profile>/<task>/rep-<n>/trial-<m>`
    /// descriptor-relative from the retained custody. Every component refuses
    /// symlinks (the eval writer never creates them); a replaced run path
    /// cannot redirect the walk.
    fn trial_custody(&self, trial: &TrialKey) -> Result<fs::File, EvidenceError> {
        let mut dir =
            artifact_file::open_directory_at(&self.custody, "trials").map_err(walk_error)?;
        let repetition = format!("rep-{}", trial.repetition.repetition_index);
        let ordinal = format!("trial-{}", trial.trial_index);
        for segment in [
            trial.repetition.endpoint_profile_id.as_str(),
            trial.repetition.task_id.as_str(),
            repetition.as_str(),
            ordinal.as_str(),
        ] {
            dir = artifact_file::open_directory_at(&dir, segment).map_err(walk_error)?;
        }
        Ok(dir)
    }
}

/// The scope's plan binding: SHA-256 over the domain tag and the exact
/// `plan.json` bytes, read descriptor-relative from retained custody.
#[cfg(unix)]
fn read_plan_binding(custody: &fs::File) -> Result<String, EvidenceError> {
    let bytes = read_bounded_at(custody, "plan.json", MAX_PLAN_BYTES)?;
    let mut hash = Sha256::new();
    hash.update(PLAN_BINDING_DOMAIN);
    hash.update(&bytes);
    Ok(format!("{:x}", hash.finalize()))
}

/// One bounded, no-follow, regular-file read relative to a directory
/// descriptor. Oversize refuses closed; there is no silent truncation.
#[cfg(unix)]
fn read_bounded_at(
    directory: &fs::File,
    name: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, EvidenceError> {
    let file = artifact_file::open_regular_file_at(directory, name).map_err(walk_error)?;
    artifact_file::read_open_file_bounded(file, max_bytes).map_err(|error| match error {
        artifact_file::BoundedReadError::TooLarge { .. } => EvidenceError::Oversize,
        _ => EvidenceError::Unavailable,
    })
}

/// Map a custody-walk failure onto the content-free error vocabulary. A
/// refused symlink is a scope violation — `ELOOP` for a symlinked file,
/// `ENOTDIR` for a symlinked (or otherwise non-directory) directory
/// component; the eval writer never creates either, so neither is a
/// legitimate layout. A non-I/O error from the artifact helpers is an
/// invalid entry name, which a validated trial key never produces — also
/// a scope violation.
#[cfg(unix)]
fn walk_error(error: anyhow::Error) -> EvidenceError {
    match error.downcast::<std::io::Error>() {
        Ok(io) => match io.kind() {
            std::io::ErrorKind::NotFound => EvidenceError::NotFound,
            _ if matches!(io.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)) => {
                EvidenceError::OutOfScope
            }
            _ => EvidenceError::Unavailable,
        },
        Err(_) => EvidenceError::OutOfScope,
    }
}

/// Map the inspection entry's failures onto the content-free vocabulary.
/// eval-inspect does not re-export the trajectory reader's error type, so
/// validated-read failures share one arm; the seal mismatch (a digest
/// failure) and invalid seal metadata keep their distinct kinds, and this
/// helper's own bounded reads keep the precise oversize kind.
#[cfg(unix)]
fn map_inspect_error(error: InspectError) -> EvidenceError {
    match error {
        InspectError::NotInspectable(_)
        | InspectError::NoSuchTrial(..)
        | InspectError::NoTrials => EvidenceError::NotFound,
        InspectError::SelectorOnTrialDir(_)
        | InspectError::InvalidSelector(_)
        | InspectError::SymlinkedPath(_) => EvidenceError::OutOfScope,
        InspectError::SealMismatch => EvidenceError::DigestMismatch,
        InspectError::InvalidMetadata(_) | InspectError::Read(_) => EvidenceError::UnsealedEvidence,
        // MultipleTrials/TooManyTrials are unreachable here: the helper
        // always inspects with an explicit selector.
        InspectError::MultipleTrials(..)
        | InspectError::TooManyTrials
        | InspectError::Io(_)
        | InspectError::RedactionKeyUnavailable(_)
        | InspectError::EntropyUnavailable => EvidenceError::Unavailable,
    }
}

/// Project one payload through the view model's stable wire shape
/// (`{"full"|"elided"|"not_retained": {"bytes", "text"?}}`): its read-time
/// state, original byte length, and full text when resolved. eval-inspect
/// re-exports the view but not its payload type, so the projection goes
/// through the payload's `Serialize` form; the integration suite pins the
/// shape.
#[cfg(unix)]
pub(crate) fn payload_value(
    payload: &impl Serialize,
) -> Result<(PayloadState, u64, Option<String>), EvidenceError> {
    let value = serde_json::to_value(payload).map_err(|_| EvidenceError::Unavailable)?;
    let (state, body) = [
        ("full", PayloadState::Full),
        ("elided", PayloadState::Elided),
        ("not_retained", PayloadState::NotRetained),
    ]
    .into_iter()
    .find_map(|(key, state)| value.get(key).map(|body| (state, body)))
    .ok_or(EvidenceError::Unavailable)?;
    let bytes = body
        .get("bytes")
        .and_then(serde_json::Value::as_u64)
        .ok_or(EvidenceError::Unavailable)?;
    let text = match state {
        PayloadState::Full => Some(
            body.get("text")
                .and_then(serde_json::Value::as_str)
                .ok_or(EvidenceError::Unavailable)?
                .to_owned(),
        ),
        PayloadState::Elided | PayloadState::NotRetained => None,
    };
    Ok((state, bytes, text))
}

/// One payload's bounded preview: at most 8 KiB of text on a char boundary,
/// with the original byte length and an explicit truncation marker.
#[cfg(unix)]
fn project_payload(role: &str, payload: &impl Serialize) -> Result<PayloadPreview, EvidenceError> {
    let (state, bytes, text) = payload_value(payload)?;
    Ok(preview_from_parts(role, state, bytes, text.as_deref()))
}

/// The parts-based preview projection shared by the custody scope's paging
/// and the detached package pager: at most 8 KiB of text on a char
/// boundary, with the original byte length and an explicit truncation
/// marker.
pub(crate) fn preview_from_parts(
    role: &str,
    state: PayloadState,
    bytes: u64,
    text: Option<&str>,
) -> PayloadPreview {
    let (preview, truncated) = match text {
        Some(text) => {
            let end = floor_char_boundary(text, bounds::MAX_PREVIEW_FIELD_BYTES);
            (Some(text[..end].to_owned()), end < text.len())
        }
        None => (None, false),
    };
    PayloadPreview {
        role: role.to_owned(),
        state,
        bytes,
        preview,
        truncated,
    }
}

/// The greatest char boundary at or below `limit`.
pub(crate) fn floor_char_boundary(text: &str, limit: usize) -> usize {
    let mut end = limit.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Clamp a byte-window request and slice the window, rendering it as
/// lossy-UTF-8 text (a split multi-byte code point at a window edge renders
/// as a replacement character, exactly as the inspection view renders).
pub(crate) fn byte_window(bytes: &[u8], page: BytePageRequest) -> (String, Option<u64>) {
    let limit = page
        .limit
        .unwrap_or(DEFAULT_CONTENT_PAGE)
        .clamp(1, MAX_CONTENT_PAGE) as u64;
    let total = bytes.len() as u64;
    let offset = page.offset.min(total);
    let end = offset.saturating_add(limit).min(total);
    let content = String::from_utf8_lossy(&bytes[offset as usize..end as usize]).into_owned();
    let next_offset = (end < total).then_some(end);
    (content, next_offset)
}
