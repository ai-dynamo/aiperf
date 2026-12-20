// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The detached (push-model) evidence plane: the producer streams
//! permissioned, bounded, digest-bound evidence packages to the results
//! server, which stores them bounded and serves `/evidence/*` by
//! digest-bound reference.
//!
//! The push model never establishes descriptor custody of the run directory
//! on the results server, so this plane trades the local edge's
//! descriptor-relative re-reads for content-addressed proof:
//!
//! - The producer mints each package under its OWN descriptor custody of the
//!   run directory ([`EvidenceScope::mint_package`], unix): the validated
//!   read (strict decode, payload digests against `blobs.idx`, the trial
//!   seal) happens at the producer, and the reference's digest binds the
//!   exact pushed bytes — the canonical trajectory package for the
//!   trajectory target, the artifact member's bytes for artifact targets
//!   (identical to a local mint of the same run directory).
//! - The wire frame is one metadata line carrying the minted reference plus
//!   the exact content bytes ([`encode_package`](crate::runs::evidence::detached::encode_package)/[`decode_package`](crate::runs::evidence::detached::decode_package)). Pushed
//!   bytes are never identity: the serving edge recomputes the content
//!   digest at admission and again at every serve, and only bytes that hash
//!   to the presented reference's digest are ever served.
//! - The store ([`DetachedEvidenceStore`](crate::runs::evidence::detached::DetachedEvidenceStore)) is bounded per package and per
//!   run, epoch-scoped (a producer restart rotates it with the hosted
//!   projection), and keyed by the validated trial/target identity —
//!   never by pushed path text (the frame carries none).
//!
//! The attestation boundary: the package↔trajectory
//! correspondence and the per-trial seal flag are producer-attested (the
//! admitted writer is inside the trust boundary — it already authors the
//! entire observation stream and the sealed result); the serving edge
//! guarantees only that served bytes are exactly the bytes the presented
//! reference's digest binds.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::model::observe::bounds;
use crate::model::wire::trial::identity::TrialKey;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

#[cfg(any(test, feature = "test-util"))]
use crate::runs::evidence::TrajectoryHeader;
use crate::runs::evidence::{
    ARTIFACT_MAX_BYTES, ArtifactBytePage, BytePageRequest, EvidenceError, EvidenceRef, EvidenceRow,
    EvidenceTarget, MAX_REFERENCE_CHARS, PayloadContentPage, PayloadState, ROW_PAGE_BYTE_BUDGET,
    RowPageRequest, TrajectoryRowPage, byte_window, preview_from_parts,
};

/// The package frame's schema tag (`aiperf.eval.evidence/1`).
pub const PACKAGE_FRAME_SCHEMA: &str = "aiperf.eval.evidence/1";

/// The trajectory package document's schema tag
/// (`aiperf.eval.evidence.trajectory/1`).
pub const TRAJECTORY_PACKAGE_SCHEMA: &str = "aiperf.eval.evidence.trajectory/1";

/// The largest accepted frame metadata line: the largest encoded reference
/// plus the fixed schema/field overhead.
const MAX_METADATA_LINE_BYTES: usize = MAX_REFERENCE_CHARS + 1024;

/// The largest accepted push body: one metadata line plus the largest
/// package (the maximal-member cap, shared by the trajectory package and
/// the artifact targets).
pub const MAX_PACKAGE_FRAME_BYTES: u64 = MAX_METADATA_LINE_BYTES as u64 + ARTIFACT_MAX_BYTES;

/// The detached store's per-run byte bound. One run's pushed evidence is a
/// serving cache of the producer's validated run directory; the bound keeps
/// the results service's per-run footprint explicit (the hosted-run
/// registry separately bounds how many runs are live at once). A package
/// that would cross the bound is refused typed and its reference never
/// publishes — the honest "reference not published" state, never a
/// truncated store.
pub const MAX_STORE_BYTES_PER_RUN: u64 = 1 << 30;

/// The frame metadata's strict wire form: the schema tag and the minted
/// reference. The content is the remainder of the body — never named by the
/// metadata, so there is no declared length or digest to contradict beyond
/// the reference's own.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PackageMetadata {
    schema: String,
    reference: String,
}

/// One pushed evidence package: the producer-minted reference and the exact
/// content bytes its digest binds.
#[derive(Clone, Debug)]
pub struct EvidencePackage {
    /// The minted reference (trial, target, plan binding, content digest,
    /// seal state at mint).
    pub reference: EvidenceRef,
    /// The exact content bytes: the canonical trajectory package for the
    /// trajectory target, the artifact member's bytes otherwise.
    pub content: Vec<u8>,
}

/// The push plane's typed rejections. Every variant maps to one fixed HTTP
/// status at the route; none carries content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PackageRejection {
    /// The frame, the reference, the target allowlist, or a trajectory
    /// package's internal consistency failed static validation.
    #[error("the evidence package is malformed")]
    Malformed,
    /// The content bytes do not hash to the reference's digest.
    #[error("the evidence content does not match the reference's digest")]
    DigestContradiction,
    /// The package exceeds its per-kind byte cap.
    #[error("the evidence package exceeds its serving bound")]
    Oversize,
    /// The run's evidence store is at its byte bound.
    #[error("the run's evidence store is full")]
    StoreFull,
    /// The same trial/target was already stored under different bytes, or
    /// the package's plan binding contradicts the run's established binding.
    #[error("the evidence package contradicts the stored evidence")]
    Conflict,
    /// The push arrived under an older epoch than the store's.
    #[error("the evidence package's epoch is stale")]
    StaleEpoch,
    /// The evidence spool failed underneath the store.
    #[error("the evidence store is temporarily unavailable")]
    Unavailable,
}

/// Encodes one package frame: the strict metadata line, a newline, and the
/// exact content bytes.
pub fn encode_package(package: &EvidencePackage) -> Result<Vec<u8>, EvidenceError> {
    let metadata = serde_json::to_vec(&PackageMetadata {
        schema: PACKAGE_FRAME_SCHEMA.to_owned(),
        reference: package.reference.encode()?,
    })
    .map_err(|_| EvidenceError::Unavailable)?;
    let mut body = metadata;
    body.push(b'\n');
    body.extend_from_slice(&package.content);
    Ok(body)
}

/// Decodes one pushed frame. The metadata line is bounded and strict; the
/// reference decodes through the ordinary closed vocabulary; the content is
/// the body remainder. Byte-count and digest checks are the store's, at
/// admission.
pub fn decode_package(body: &[u8]) -> Result<EvidencePackage, PackageRejection> {
    let split = body
        .iter()
        .position(|byte| *byte == b'\n')
        .ok_or(PackageRejection::Malformed)?;
    if split > MAX_METADATA_LINE_BYTES {
        return Err(PackageRejection::Malformed);
    }
    let metadata: PackageMetadata =
        serde_json::from_slice(&body[..split]).map_err(|_| PackageRejection::Malformed)?;
    if metadata.schema != PACKAGE_FRAME_SCHEMA {
        return Err(PackageRejection::Malformed);
    }
    let reference =
        EvidenceRef::decode(&metadata.reference).map_err(|_| PackageRejection::Malformed)?;
    Ok(EvidencePackage {
        reference,
        content: body[split + 1..].to_vec(),
    })
}

/// The trajectory package's header: the validated view's header facts,
/// producer-attested at mint (the serving edge re-verifies the package's
/// own digest, never these claims against the raw log — this is the
/// attestation boundary).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryPackageHeader {
    /// The inspected trial's rendered identity.
    pub identity: String,
    /// Whether the trial seal verified at mint.
    pub sealed: bool,
    /// The inspection view's sensitivity label.
    pub sensitivity: String,
    /// Lowercase hex SHA-256 of the exact `trajectory.jsonl` bytes (attested
    /// identity; the reference's digest binds this package, not the log).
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<String>,
    /// The root session's folded wall time, when it stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_time_ns: Option<u64>,
    /// The raw-capture lane's label, when the trial ran with
    /// `capture.raw`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_capture: Option<serde_json::Value>,
}

/// One trajectory package row: the view row with owned fields and full
/// payload text (the serving edge re-derives the bounded previews).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryPackageRow {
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
    /// The record's payloads, in contract order.
    pub payloads: Vec<TrajectoryPackagePayload>,
}

/// One payload within a package row: its read-time state, original byte
/// length, and the full text exactly when the state is
/// [`PayloadState::Full`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryPackagePayload {
    /// The payload's role in the record.
    pub role: String,
    /// Its read-time state.
    pub state: PayloadState,
    /// The original payload byte length.
    pub bytes: u64,
    /// The full payload text (present exactly for [`PayloadState::Full`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// The detached trajectory package: one trial's validated trajectory
/// projected into an owned, serde-roundtrip document. The reference's
/// digest binds this document's exact serialized bytes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryPackage {
    /// The schema tag (`aiperf.eval.evidence.trajectory/1`).
    pub schema: String,
    /// The validated header facts.
    pub header: TrajectoryPackageHeader,
    /// One row per record, in log order.
    pub rows: Vec<TrajectoryPackageRow>,
}

/// The largest label/text field inside a package's metadata rows (identity,
/// sensitivity, kind, role, summary, path); payload text is bounded by the
/// package cap instead.
const MAX_PACKAGE_LABEL_CHARS: usize = bounds::MAX_PREVIEW_FIELD_BYTES;

/// Strictly parses and statically validates one trajectory package: the
/// schema tag, the header's digest shape and record-count consistency, and
/// each payload's state/text agreement. This is the admission gate AND the
/// serve-time re-check — one code path, so an admitted package can never
/// fail to serve.
pub fn parse_trajectory_package(bytes: &[u8]) -> Option<TrajectoryPackage> {
    let package: TrajectoryPackage = serde_json::from_slice(bytes).ok()?;
    if package.schema != TRAJECTORY_PACKAGE_SCHEMA {
        return None;
    }
    let header = &package.header;
    if !crate::model::wire::image::is_sha256_hex(&header.trajectory_sha256)
        || header.record_count != package.rows.len() as u64
    {
        return None;
    }
    if header.identity.chars().count() > MAX_PACKAGE_LABEL_CHARS
        || header.sensitivity.chars().count() > MAX_PACKAGE_LABEL_CHARS
    {
        return None;
    }
    for (seq, row) in package.rows.iter().enumerate() {
        if row.seq != seq as u64
            || row.kind.chars().count() > MAX_PACKAGE_LABEL_CHARS
            || row.summary.chars().count() > MAX_PACKAGE_LABEL_CHARS
            || row.path.chars().count() > MAX_PACKAGE_LABEL_CHARS
        {
            return None;
        }
        for payload in &row.payloads {
            // Payload references must round-trip through EvidenceRef::decode,
            // whose role limit is in UTF-8 bytes, not Unicode scalar values.
            if payload.role.is_empty() || payload.role.len() > super::MAX_ROLE_CHARS {
                return None;
            }
            let carries_text = payload.text.is_some();
            if carries_text != matches!(payload.state, PayloadState::Full)
                || payload
                    .text
                    .as_ref()
                    .is_some_and(|text| text.len() as u64 != payload.bytes)
            {
                return None;
            }
        }
    }
    Some(package)
}

/// Serializes the package once; the mint digests exactly these bytes and
/// the push ships them, so the digest binds what the serving edge stores
/// and re-hashes — never a re-serialization.
#[cfg(unix)]
fn package_bytes(package: &TrajectoryPackage) -> Result<Vec<u8>, EvidenceError> {
    serde_json::to_vec(package).map_err(|_| EvidenceError::Unavailable)
}

#[cfg(unix)]
impl crate::runs::evidence::EvidenceScope {
    /// Mints one detached evidence package under this scope's custody: the
    /// full validated read happens here (strict decode, payload digests, the
    /// trial seal for trajectory targets), and the reference's digest
    /// binds the exact package bytes — the canonical trajectory package for
    /// the trajectory target, the artifact member's bytes otherwise
    /// (identical to [`crate::runs::evidence::EvidenceScope::mint`]'s binding for artifact
    /// targets). Over-cap, missing, or failing evidence refuses here, before
    /// anything is pushed or published. Per-payload and raw-spool targets
    /// are never pushed ([`EvidenceTarget::is_detached_pushable`]).
    pub fn mint_package(
        &self,
        trial: &TrialKey,
        target: &EvidenceTarget,
    ) -> Result<EvidencePackage, EvidenceError> {
        self.revalidate()?;
        match target {
            EvidenceTarget::Trajectory => {
                let view = self.inspected_view(trial)?;
                let mut rows = Vec::with_capacity(view.rows.len());
                for row in &view.rows {
                    let mut payloads = Vec::with_capacity(row.payloads.len());
                    for payload in &row.payloads {
                        let (state, bytes, text) =
                            crate::runs::evidence::payload_value(&payload.payload)?;
                        payloads.push(TrajectoryPackagePayload {
                            role: payload.role.clone(),
                            state,
                            bytes,
                            text,
                        });
                    }
                    rows.push(TrajectoryPackageRow {
                        seq: row.seq,
                        offset_ns: row.offset_ns,
                        path: row.path.clone(),
                        kind: row.kind.to_owned(),
                        summary: row.summary.clone(),
                        payloads,
                    });
                }
                let package = TrajectoryPackage {
                    schema: TRAJECTORY_PACKAGE_SCHEMA.to_owned(),
                    header: TrajectoryPackageHeader {
                        identity: view.header.identity.clone(),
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
                    },
                    rows,
                };
                let content = package_bytes(&package)?;
                if content.len() as u64 > ARTIFACT_MAX_BYTES {
                    return Err(EvidenceError::Oversize);
                }
                let digest = format!("{:x}", Sha256::digest(&content));
                Ok(EvidencePackage {
                    reference: EvidenceRef::from_parts(
                        self.plan_binding().to_owned(),
                        trial.clone(),
                        EvidenceTarget::Trajectory,
                        digest,
                        view.header.sealed,
                    ),
                    content,
                })
            }
            EvidenceTarget::TrajectoryPayload { .. } => Err(EvidenceError::OutOfScope),
            _ => {
                let (content, digest) = self.read_artifact(trial, target)?;
                Ok(EvidencePackage {
                    reference: EvidenceRef::from_parts(
                        self.plan_binding().to_owned(),
                        trial.clone(),
                        target.clone(),
                        digest,
                        false,
                    ),
                    content,
                })
            }
        }
    }
}

/// One stored package's index entry; the content lives in the epoch's
/// content-addressed spool file.
#[derive(Clone, Debug)]
struct StoredPackage {
    /// The server-computed content digest (equals the minted reference's).
    digest: String,
    /// The seal state the admitted reference claimed.
    sealed: bool,
}

impl EvidencePackage {
    /// The per-payload references one accepted trajectory package publishes:
    /// every full payload whose original byte length exceeds the preview
    /// bound, keyed `seq:role`, each resolving through the package (the
    /// shared digest and seal state). Only trajectory packages carry payload
    /// references; anything else (or an unparseable package — impossible for
    /// an admitted one) folds to nothing.
    #[must_use]
    pub fn payload_references(&self) -> Vec<(String, EvidenceRef)> {
        if !matches!(self.reference.target(), EvidenceTarget::Trajectory) {
            return Vec::new();
        }
        let Some(package) = parse_trajectory_package(&self.content) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for row in &package.rows {
            for payload in &row.payloads {
                if matches!(payload.state, PayloadState::Full)
                    && payload.bytes > bounds::MAX_PREVIEW_FIELD_BYTES as u64
                {
                    out.push((
                        format!("{}:{}", row.seq, payload.role),
                        EvidenceRef::from_parts(
                            self.reference.plan.clone(),
                            self.reference.trial().clone(),
                            EvidenceTarget::TrajectoryPayload {
                                seq: row.seq,
                                role: payload.role.clone(),
                            },
                            self.reference.digest().to_owned(),
                            self.reference.sealed(),
                        ),
                    ));
                }
            }
        }
        out
    }
}

/// The admission outcome: freshly stored, or an idempotent hold of
/// byte-identical content already stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitOutcome {
    /// The package was not present; it is now.
    Stored,
    /// The same trial/target was already stored with the same digest.
    Held,
}

/// One hosted run's bounded evidence store: the in-memory index over the
/// content-addressed spool beneath the run's evidence directory
/// (`<spool>/<epoch>/<digest>`). Epoch-scoped: a push under a newer
/// admitted epoch (a producer restart) rotates the store with the hosted
/// projection — the index clears and the superseded epoch's spool is
/// removed best-effort; a push under an older epoch is refused. Serving
/// re-reads and re-hashes the spool bytes at every resolution, so a
/// corrupted or replaced spool file answers `digest_mismatch`, never stale
/// content.
#[derive(Debug)]
pub struct DetachedEvidenceStore {
    /// The run's evidence spool root (server-owned, beneath the results
    /// root); the epoch's packages live in the `<epoch>` child.
    spool: PathBuf,
    /// The store's current epoch (the newest admitted push's).
    epoch: u64,
    /// The run's byte bound ([`MAX_STORE_BYTES_PER_RUN`]).
    cap: u64,
    /// The run's plan binding, recorded from the first admitted package and
    /// required of every later one (cross-run confusion refuses closed).
    plan: Option<String>,
    /// The index: validated (trial, target) identity to the stored
    /// package. Trajectory-payload references resolve through the trial's
    /// trajectory package entry.
    entries: BTreeMap<(TrialKey, EvidenceTarget), StoredPackage>,
    /// The run's stored byte accounting against [`MAX_STORE_BYTES_PER_RUN`].
    stored_bytes: u64,
}

impl DetachedEvidenceStore {
    /// An empty store for one hosted run at its first admitted epoch.
    #[must_use]
    pub fn new(spool: PathBuf, epoch: u64) -> Self {
        Self {
            spool,
            epoch,
            cap: MAX_STORE_BYTES_PER_RUN,
            plan: None,
            entries: BTreeMap::new(),
            stored_bytes: 0,
        }
    }

    /// A store with a test-sized byte bound.
    #[cfg(test)]
    fn with_cap(spool: PathBuf, epoch: u64, cap: u64) -> Self {
        Self {
            cap,
            ..Self::new(spool, epoch)
        }
    }

    /// The store's current epoch.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Rotates the store to a newer epoch: the index clears and the
    /// superseded epoch's spool is removed best-effort (bounded by the
    /// per-run cap; a removal failure leaves orphaned bytes that no
    /// reference can name — the index is the only reachability).
    fn rotate(&mut self, epoch: u64) {
        let superseded = self.spool.join(self.epoch.to_string());
        if superseded.exists() {
            // Best-effort: the rotation itself must not fail the push.
            let _ = std::fs::remove_dir_all(&superseded);
        }
        self.epoch = epoch;
        self.plan = None;
        self.entries.clear();
        self.stored_bytes = 0;
    }

    /// Rotates the store to a newer epoch with no package in hand: the
    /// hosted run's epoch transition (a producer restart observed on the
    /// observation channel) retires the old epoch's evidence immediately, so
    /// an old-epoch reference can never resolve against the restarted
    /// projection. Returns `true` when this call rotated; an older or equal
    /// epoch is a no-op (admission's own stale-epoch refusal covers those).
    pub fn rotate_to(&mut self, epoch: u64) -> bool {
        if epoch <= self.epoch {
            return false;
        }
        self.rotate(epoch);
        true
    }

    /// Admits one pushed package: static validation, the digest check, the
    /// caps, idempotent hold on a byte-identical re-push, conflict on
    /// contradictory bytes. The content is written create-new beneath the
    /// epoch's spool BEFORE the index names it, so the index never points
    /// at unwritten bytes.
    pub fn admit(
        &mut self,
        epoch: u64,
        package: EvidencePackage,
    ) -> Result<AdmitOutcome, PackageRejection> {
        if epoch < self.epoch {
            return Err(PackageRejection::StaleEpoch);
        }
        if epoch > self.epoch {
            self.rotate(epoch);
        }
        let reference = &package.reference;
        if !reference.target.is_detached_pushable() {
            return Err(PackageRejection::Malformed);
        }
        let cap = reference
            .target
            .detached_package_cap()
            .ok_or(PackageRejection::Malformed)?;
        if package.content.len() as u64 > cap {
            return Err(PackageRejection::Oversize);
        }
        let digest = format!("{:x}", Sha256::digest(&package.content));
        if digest != reference.digest {
            return Err(PackageRejection::DigestContradiction);
        }
        if let Some(plan) = &self.plan
            && *plan != reference.plan
        {
            return Err(PackageRejection::Conflict);
        }
        // A trajectory package is validated at admission — schema, internal
        // consistency, and the seal claim's agreement with the reference —
        // so a published reference never names unusable content.
        if reference.target.is_trajectory() {
            let parsed =
                parse_trajectory_package(&package.content).ok_or(PackageRejection::Malformed)?;
            if parsed.header.sealed != reference.sealed {
                return Err(PackageRejection::Malformed);
            }
        }
        let key = (reference.trial.clone(), reference.target.clone());
        if let Some(stored) = self.entries.get(&key) {
            if stored.digest == digest {
                // Held is an admission receipt too: never publish a reference
                // after its indexed spool file vanished or was replaced.
                let existing = read_package(&self.spool, self.epoch, &digest, cap)
                    .map_err(|_| PackageRejection::Unavailable)?;
                if existing != package.content {
                    return Err(PackageRejection::Unavailable);
                }
                return Ok(AdmitOutcome::Held);
            }
            return Err(PackageRejection::Conflict);
        }
        if self.stored_bytes + package.content.len() as u64 > self.cap {
            return Err(PackageRejection::StoreFull);
        }
        write_package(&self.spool, self.epoch, &digest, &package.content)?;
        // Only a fully admitted, persisted package may establish run identity.
        self.plan = Some(reference.plan.clone());
        self.stored_bytes += package.content.len() as u64;
        self.entries.insert(
            key,
            StoredPackage {
                digest,
                sealed: reference.sealed,
            },
        );
        Ok(AdmitOutcome::Stored)
    }

    /// Resolves one presented reference to its verified content bytes: the
    /// run's plan binding, the stored entry's digest, the seal-downgrade
    /// guard, and the spool re-read with a fresh digest computation — pushed
    /// bytes are re-verified at every serve, never trusted as identity.
    pub fn resolve(&self, reference: &EvidenceRef) -> Result<Vec<u8>, EvidenceError> {
        if let Some(plan) = &self.plan
            && *plan != reference.plan
        {
            return Err(EvidenceError::OutOfScope);
        }
        // A per-payload reference resolves within the trial's trajectory
        // package; it is never a standalone store entry.
        let store_target = match &reference.target {
            EvidenceTarget::TrajectoryPayload { .. } => EvidenceTarget::Trajectory,
            other => other.clone(),
        };
        let cap = store_target
            .detached_package_cap()
            .ok_or(EvidenceError::OutOfScope)?;
        let key = (reference.trial.clone(), store_target);
        let entry = self.entries.get(&key).ok_or(EvidenceError::NotFound)?;
        if entry.digest != reference.digest {
            return Err(EvidenceError::DigestMismatch);
        }
        if reference.sealed && !entry.sealed {
            // A reference minted over sealed evidence never silently
            // downgrades to serving the unsealed package.
            return Err(EvidenceError::UnsealedEvidence);
        }
        let bytes = read_package(&self.spool, self.epoch, &entry.digest, cap)?;
        if format!("{:x}", Sha256::digest(&bytes)) != reference.digest {
            return Err(EvidenceError::DigestMismatch);
        }
        Ok(bytes)
    }
}

/// Writes one package create-new beneath the epoch spool: a unique
/// temporary, fsync, a no-replace hard link into the content-addressed
/// name, the temporary removed, the directory synced — the results store's
/// write discipline, so a crash mid-write can never leave a partial file
/// under a digest name. A link failure on an existing name is the
/// idempotent case (same digest = same bytes) only when the existing file
/// re-reads to the same digest; anything else refuses.
fn write_package(
    spool: &Path,
    epoch: u64,
    digest: &str,
    content: &[u8],
) -> Result<(), PackageRejection> {
    use std::io::Write as _;
    let directory = spool.join(epoch.to_string());
    std::fs::create_dir_all(&directory).map_err(|_| PackageRejection::Unavailable)?;
    let target = directory.join(digest);
    if target.exists() {
        // Content-addressed: an existing name must hold exactly these bytes.
        let existing = read_package(spool, epoch, digest, content.len() as u64)
            .map_err(|_| PackageRejection::Unavailable)?;
        if existing != content {
            return Err(PackageRejection::Unavailable);
        }
        return Ok(());
    }
    let temporary = directory.join(format!(".{digest}.tmp-{}", std::process::id()));
    let write = (|| -> Result<(), PackageRejection> {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let mut file = options
            .open(&temporary)
            .map_err(|_| PackageRejection::Unavailable)?;
        file.write_all(content)
            .and_then(|()| file.sync_all())
            .map_err(|_| PackageRejection::Unavailable)?;
        drop(file);
        std::fs::hard_link(&temporary, &target).map_err(|_| PackageRejection::Unavailable)?;
        Ok(())
    })();
    let removal = std::fs::remove_file(&temporary);
    write?;
    removal.map_err(|_| PackageRejection::Unavailable)?;
    #[cfg(unix)]
    {
        std::fs::File::open(&directory)
            .and_then(|dir| dir.sync_all())
            .map_err(|_| PackageRejection::Unavailable)?;
    }
    Ok(())
}

/// One bounded no-follow read of a spool package by its content-addressed
/// name; over-cap or missing reads refuse closed, never truncated.
fn read_package(
    spool: &Path,
    epoch: u64,
    digest: &str,
    cap: u64,
) -> Result<Vec<u8>, EvidenceError> {
    use std::io::Read as _;
    let path = spool.join(epoch.to_string()).join(digest);
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    // An indexed entry whose spool file vanished or failed to open is an
    // internal fault, never evidence absence.
    let file = options
        .open(&path)
        .map_err(|_| EvidenceError::Unavailable)?;
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| EvidenceError::Unavailable)?;
    if bytes.len() as u64 > cap {
        return Err(EvidenceError::Oversize);
    }
    Ok(bytes)
}

/// The detached trajectory header: the stored package's attested header,
/// presented through the shared wire type.
#[cfg(any(test, feature = "test-util"))]
#[must_use]
pub fn trajectory_header(package: &TrajectoryPackage) -> TrajectoryHeader {
    TrajectoryHeader {
        trial: package.header.identity.clone(),
        sealed: package.header.sealed,
        sensitivity: package.header.sensitivity.clone(),
        trajectory_sha256: package.header.trajectory_sha256.clone(),
        record_count: package.header.record_count,
        sessions: package.header.sessions,
        model_calls_completed: package.header.model_calls_completed,
        model_calls_failed: package.header.model_calls_failed,
        format_errors: package.header.format_errors,
        tool_calls_completed: package.header.tool_calls_completed,
        uncached_input_tokens: package.header.uncached_input_tokens,
        cached_input_tokens: package.header.cached_input_tokens,
        output_tokens: package.header.output_tokens,
        stop: package.header.stop.clone(),
        wall_time_ns: package.header.wall_time_ns,
        client_capture: package.header.client_capture.clone(),
    }
}

/// Pages one stored trajectory package's rows with bounded previews — the
/// custody edge's [`crate::runs::evidence::EvidenceScope::trajectory_rows`] semantics over
/// the digest-verified package: the same row limit, the same visible byte
/// budget stop, the same preview truncation.
pub fn trajectory_row_page(
    package: &TrajectoryPackage,
    page: RowPageRequest,
) -> Result<TrajectoryRowPage, EvidenceError> {
    let limit = page
        .limit
        .unwrap_or(bounds::DEFAULT_EVENT_PAGE)
        .clamp(1, bounds::MAX_EVENT_PAGE);
    let total = package.rows.len() as u64;
    let offset = page.offset.min(total);
    let mut rows = Vec::new();
    let mut budget = 0_usize;
    let mut end = offset;
    let mut truncated = false;
    for row in package.rows.iter().skip(offset as usize).take(limit) {
        let projected = EvidenceRow {
            seq: row.seq,
            offset_ns: row.offset_ns,
            path: row.path.clone(),
            kind: row.kind.clone(),
            summary: row.summary.clone(),
            payloads: row
                .payloads
                .iter()
                .map(|payload| {
                    preview_from_parts(
                        &payload.role,
                        payload.state,
                        payload.bytes,
                        payload.text.as_deref(),
                    )
                })
                .collect(),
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
        attestation: crate::runs::evidence::EvidenceAttestation::ProducerAttested,
        trial: package.header.identity.clone(),
        sealed: package.header.sealed,
        sensitivity: package.header.sensitivity.clone(),
        trajectory_sha256: package.header.trajectory_sha256.clone(),
        record_count: total,
        offset,
        rows,
        next_offset,
        truncated,
    })
}

/// Pages one payload's full content within a stored trajectory package in
/// byte windows — the custody edge's
/// [`crate::runs::evidence::EvidenceScope::trajectory_payload`] semantics: elided and
/// unretained payloads report their state with empty content; full payloads
/// window their text.
pub fn trajectory_payload_page(
    package: &TrajectoryPackage,
    seq: u64,
    role: &str,
    page: BytePageRequest,
) -> Result<PayloadContentPage, EvidenceError> {
    let row = package
        .rows
        .iter()
        .find(|row| row.seq == seq)
        .ok_or(EvidenceError::NotFound)?;
    let payload = row
        .payloads
        .iter()
        .find(|payload| payload.role == role)
        .ok_or(EvidenceError::NotFound)?;
    let Some(text) = &payload.text else {
        return Ok(PayloadContentPage {
            state: payload.state,
            payload_bytes: payload.bytes,
            text_bytes: 0,
            offset: page.offset,
            content: String::new(),
            next_offset: None,
        });
    };
    let bytes = text.as_bytes();
    let (content, next_offset) = byte_window(bytes, page);
    Ok(PayloadContentPage {
        state: payload.state,
        payload_bytes: payload.bytes,
        text_bytes: bytes.len() as u64,
        offset: page.offset,
        content,
        next_offset,
    })
}

/// Pages one stored artifact package's bytes in windows — the custody
/// edge's [`crate::runs::evidence::EvidenceScope::artifact_bytes`] semantics over the
/// digest-verified content.
#[must_use]
pub fn artifact_content_page(
    bytes: &[u8],
    digest: &str,
    page: BytePageRequest,
) -> ArtifactBytePage {
    let (content, next_offset) = byte_window(bytes, page);
    ArtifactBytePage {
        bytes: bytes.len() as u64,
        sha256: digest.to_owned(),
        offset: page.offset,
        content,
        next_offset,
    }
}

#[cfg(test)]
mod tests;
