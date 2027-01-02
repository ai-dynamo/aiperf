// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native client raw-capture lane's artifact writer and trial label.
//!
//! With `capture.raw` enabled the trial's request plane retains settled
//! exchanges (`TrialRequestPlane::open`'s one capture decision
//! sets the transport's `raw_capture` and the capture's `is_raw_enabled`
//! together), and this module persists the finalized records as the trial's
//! `raw.jsonl` beside `records.jsonl`:
//!
//! - rows are serialized with the suite-owned raw row writer
//!   (`aiperf_results::records::writers::write_suite_raw_record_jsonl_row`): the same
//!   projection as the `aiperf profile` raw export under the native
//!   body-retention contract, with the suite's cancellation projection;
//! - the shared writer redacts request headers itself and never persists
//!   response headers — `RawRecordRow` has no `response_headers` field, so a
//!   gateway `set-cookie` is unrepresentable rather than filtered and cannot
//!   land in an eval artifact (REQ-NC3);
//! - a raw row is never written with an empty request payload (REQ-NC1): a
//!   finalized record without a retained exchange (or with an empty one — a
//!   capture-plane gap, not workload behavior) is skipped, counted, and the
//!   label says `partial(payload_missing)`. Native agent requests are retained
//!   at begin: an abort before exchange absorption keeps a request-only row,
//!   labelled `partial(exchange_incomplete)`, never reconstructed response bytes.
//!   The shared writer projects confirmed cancellation as a typed raw error;
//!   its metadata remains ingest-derived metric settlement, not wire completion.
//!   Count/UUID/usage reconciliation and tool-container visibility are additive
//!   evidence, never classification inputs (REQ-NE1/REQ-NE3);
//! - the artifact sits off the request route, so a writer fault never voids
//!   the score: the trial keeps its outcome and the label says
//!   `partial(write_failed)`. Publication is all-or-nothing per trial — a
//!   pre-publication fault leaves no complete artifact. A post-publication
//!   directory-sync fault retains the complete file's rows/digest with the
//!   typed `directory_sync_failed` reason, not a durability claim.
//!
//! `raw.jsonl` holds credential-bearing traffic (request bodies, streamed
//! responses): it is create-new and fsynced, with no-follow and `0600` on
//! Unix. Non-Unix retains the existing ambient filesystem permissions (no
//! owner-only ACL claim). The trial directory's Sensitive class applies.

/// Native client count/identity/usage reconciliation.
pub mod reconciliation;

use std::path::Path;

use aiperf_core::model::agent::trajectory::AgentOutcome;
use reconciliation::{ClientReconciliation, ReconciliationStatus};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use aiperf_core::model::metrics::captured::CapturedRecord;

/// The artifact's file name inside the trial directory.
pub const RAW_RECORDS_FILE: &str = "raw.jsonl";

/// The `client_capture` block on the trial's `trial.json`: the native
/// trial's capture-plane label. Absent when `capture.raw` was
/// not enabled for the trial.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientCaptureLabel {
    /// The capture plane: the built-in client's raw lane.
    pub plane: CapturePlane,
    /// The `raw.jsonl` artifact's publication state.
    pub raw: RawArtifactLabel,
    /// The pre-framing byte tee's artifact: absent when no tee ran, never
    /// silently renamed.
    pub raw_bytes: RawBytesArtifact,
    /// Additive native count/UUID/usage evidence. Absent when not recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconciliation: Option<ClientReconciliation>,
    /// Native tool-container calls are impossible offline, otherwise unobserved.
    /// Absent when not recorded; never an invented server-side count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_container_model_calls: Option<InContainerModelCalls>,
}

impl ClientCaptureLabel {
    /// The label for one trial's published (or faulted) raw artifact.
    pub fn from_raw(raw: RawArtifactLabel) -> Self {
        Self {
            plane: CapturePlane::Client,
            raw,
            raw_bytes: RawBytesArtifact::Absent,
            reconciliation: None,
            in_container_model_calls: None,
        }
    }

    /// Reconcile only after publication; faults change labels, never outcomes.
    pub fn reconcile(
        mut self,
        records: &[CapturedRecord],
        outcome: Option<&AgentOutcome>,
        trial_dir: &Path,
        in_container_model_calls: InContainerModelCalls,
    ) -> Self {
        let reconciliation =
            ClientReconciliation::for_trial(&self.raw, records, outcome, trial_dir);
        if reconciliation.request_only_rows > 0 {
            self.raw.status = RawArtifactStatus::Partial;
            self.raw
                .partial_reasons
                .push(RawPartialReason::ExchangeIncomplete);
        }
        if reconciliation.status == ReconciliationStatus::Mismatched {
            self.raw.status = RawArtifactStatus::Partial;
            self.raw
                .partial_reasons
                .push(RawPartialReason::ReconciliationMismatch);
        }
        self.raw.partial_reasons.sort_unstable();
        self.raw.partial_reasons.dedup();
        self.reconciliation = Some(reconciliation);
        self.in_container_model_calls = Some(in_container_model_calls);
        self
    }
}

/// What the native topology can establish about direct tool-container calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InContainerModelCalls {
    /// No tool container exists, or its phase network is Docker none.
    Impossible,
    /// Public tool-container traffic does not pass through the client plane.
    NotObserved,
}

impl From<crate::model::wire::policy::PhaseNetwork> for InContainerModelCalls {
    fn from(network: crate::model::wire::policy::PhaseNetwork) -> Self {
        match network {
            crate::model::wire::policy::PhaseNetwork::NoNetwork => Self::Impossible,
            crate::model::wire::policy::PhaseNetwork::Public => Self::NotObserved,
        }
    }
}

/// The capture plane one trial's `client_capture` label describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapturePlane {
    /// The built-in client's transport plane (no listener, no proxy hop).
    Client,
}

/// The pre-framing byte tee's artifact state on the trial label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawBytesArtifact {
    /// No tee ran for this trial.
    Absent,
}

/// The `raw.jsonl` artifact's publication state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawArtifactLabel {
    /// The file name in the trial directory.
    pub path: String,
    /// `sha256:<hex>` of the published bytes; absent when a writer fault
    /// published nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Rows in the published file.
    pub rows: u64,
    /// Finalized records whose row was skipped because the retained exchange
    /// was absent or its request payload empty (a capture-plane gap; REQ-NC1
    /// forbids writing such a row). Absent when zero.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub rows_skipped: u64,
    /// `complete` when every finalized record's row persisted; `partial` with
    /// `partial_reasons` otherwise. The trial's score never depends on this
    /// artifact, so a partial capture keeps the score.
    pub status: RawArtifactStatus,
    /// The typed reasons when `status` is `partial`, sorted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub partial_reasons: Vec<RawPartialReason>,
}

impl RawArtifactLabel {
    /// The label for a published file. `skipped > 0` marks the artifact
    /// `partial(payload_missing)`: the published rows are complete and
    /// digested, but the artifact does not cover every finalized record.
    pub fn published(digest: String, rows: u64, skipped: u64) -> Self {
        let (status, partial_reasons) = if skipped == 0 {
            (RawArtifactStatus::Complete, Vec::new())
        } else {
            (
                RawArtifactStatus::Partial,
                vec![RawPartialReason::PayloadMissing],
            )
        };
        Self {
            path: RAW_RECORDS_FILE.to_owned(),
            digest: Some(digest),
            rows,
            rows_skipped: skipped,
            status,
            partial_reasons,
        }
    }

    /// Label serialized rows without mistaking metadata-only resource omissions
    /// for complete payload coverage. Missing exchanges remain `payload_missing`.
    pub fn published_rows(digest: String, rows: &[Vec<u8>], skipped: u64) -> Self {
        let mut label = Self::published(digest, rows.len() as u64, skipped);
        if rows.iter().any(|row| {
            serde_json::from_slice::<serde_json::Value>(row)
                .is_ok_and(|row| row["payload_omission_reason"] == "raw_capture_resource_exhausted")
        }) {
            label.status = RawArtifactStatus::Partial;
            label
                .partial_reasons
                .push(RawPartialReason::RawCaptureResourceExhausted);
            label.partial_reasons.sort_unstable();
        }
        label
    }

    /// Retain the published file's facts while reporting uncertain directory durability.
    pub fn directory_sync_failed(mut self) -> Self {
        self.status = RawArtifactStatus::Partial;
        self.partial_reasons
            .push(RawPartialReason::DirectorySyncFailed);
        self.partial_reasons.sort_unstable();
        self
    }

    /// No complete artifact was published, so no digest or rows are claimed.
    pub fn write_failed() -> Self {
        Self {
            path: RAW_RECORDS_FILE.to_owned(),
            digest: None,
            rows: 0,
            rows_skipped: 0,
            status: RawArtifactStatus::Partial,
            partial_reasons: vec![RawPartialReason::WriteFailed],
        }
    }
}

/// Whether the published artifact covers every finalized record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawArtifactStatus {
    /// Every finalized record's row persisted.
    Complete,
    /// Some row could not be written or directory durability is uncertain;
    /// `partial_reasons` say why. Never
    /// silent: consumers must not treat the file as complete coverage.
    Partial,
}

/// The typed `partial` reasons (closed vocabulary for the inspect
/// projection's redacted form).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawPartialReason {
    /// Creating, writing or syncing the artifact failed (or a row could not
    /// be serialized). No file was published.
    WriteFailed,
    /// A finalized record had no retained exchange, or its request payload
    /// was empty; its row was skipped.
    PayloadMissing,
    /// An observed exchange has a metadata row but its exact bytes exceeded
    /// retention resources (configured limit or allocation failure).
    RawCaptureResourceExhausted,
    /// Complete file bytes were published, but syncing the directory entry
    /// failed. The digest and rows describe that file, not durable publication.
    DirectorySyncFailed,
    /// The request survived an abort or pre-absorption dispatch fault, but no
    /// completed exchange was absorbed.
    ExchangeIncomplete,
    /// Native counts, UUID joins, usage or required evidence did not reconcile.
    ReconciliationMismatch,
}

/// `rows_skipped`'s skip-when-zero helper.
const fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// One record's serialized raw row, without its framing newline (each
/// route's file writer owns framing, matching the suite's `records.jsonl`
/// rows convention).
fn serialize_row(record: &CapturedRecord) -> Result<Option<Vec<u8>>> {
    let Some(raw) = &record.raw else {
        // Outside ordinary native wire-request retention, a pre-transport
        // failure can leave no exchange. Keep the record and count its raw
        // row/body as skipped rather than inventing missing evidence.
        return Ok(None);
    };
    if raw.request_payload.is_empty() && !raw.record.raw_omitted_due_to_resource_limit {
        // No explicit resource-omission provenance: preserve the missing/private
        // payload skip path. Labelled resource omissions retain metadata only.
        return Ok(None);
    }
    let mut row = Vec::new();
    aiperf_results::records::writers::write_suite_raw_record_jsonl_row(
        &mut row,
        record,
        // Suite artifacts date nothing: the same `Virtual` posture the suite
        // records.jsonl row writer uses, so epoch metadata keys are omitted
        // and only the monotonic companions persist.
        &aiperf_results::records::writers::OutputsWallClock::Virtual,
    )
    .with_context(|| format!("serializing the raw row for record {}", record.uuid))?;
    while row.last() == Some(&b'\n') {
        row.pop();
    }
    // Pin the serialized identity, not merely the in-memory record: the shared
    // projection owns x_request_id, and a malformed/swapped row must never be
    // published as reconciled. The extra parse is off the request hot path;
    // ignore all content-bearing fields here.
    #[derive(Deserialize)]
    struct RowIdentity {
        metadata: IdentityMetadata,
    }
    #[derive(Deserialize)]
    struct IdentityMetadata {
        x_request_id: uuid::Uuid,
    }
    let identity: RowIdentity =
        serde_json::from_slice(&row).context("decoding raw row identity")?;
    anyhow::ensure!(
        identity.metadata.x_request_id == record.uuid,
        "raw row identity mismatch"
    );
    Ok(Some(row))
}

/// Serialize every finalized record's raw row.
/// Returns the rows (one per writable record, in record order) and the count
/// of skipped records. A serialization fault aborts the whole artifact (the
/// caller publishes nothing).
pub(crate) fn serialize_raw_rows(records: &[CapturedRecord]) -> Result<(Vec<Vec<u8>>, u64)> {
    let mut rows = Vec::with_capacity(records.len());
    let mut skipped = 0_u64;
    for record in records {
        match serialize_row(record)? {
            Some(row) => rows.push(row),
            None => skipped += 1,
        }
    }
    Ok((rows, skipped))
}

/// The published file's digest input: each row plus its framing newline, in
/// order — the exact bytes both routes' writers emit.
pub fn raw_rows_digest(rows: &[Vec<u8>]) -> String {
    let mut hasher = Sha256::new();
    for row in rows {
        hasher.update(row);
        hasher.update(b"\n");
    }
    format!("sha256:{:x}", hasher.finalize())
}

/// The raw-row serialization outcome the suite route carries from session
/// finish to the atomic publish: either the rows ready to publish plus the
/// count of records skipped for a missing or empty payload, or a
/// serialization fault, which publishes nothing and labels
/// `partial(write_failed)`. The fault rides the value, not the trial's
/// error path: the lane sits off the request route, so its failure never
/// voids the score.
pub enum SerializedRawCapture {
    /// Rows ready to publish (one per writable record, no framing newline)
    /// and the skipped-record count.
    Rows(Vec<Vec<u8>>, u64),
    /// Row serialization faulted before publication; publish nothing.
    Faulted(String),
}

/// Protect finalized native persistence without changing the live request or
/// any measurements/identity. A tool-history cut whose private fragment cannot
/// be projected safely withholds the owning raw row via the existing empty-
/// payload path; publication reports `partial(payload_missing)`.
pub fn protect_native_persistence(
    records: &mut [CapturedRecord],
    scope: &aiperf_core::model::exchange::redact::PersistenceSecrets,
    native_calls: Option<&std::collections::BTreeMap<uuid::Uuid, (String, u32)>>,
) {
    let values = scope.snapshot();
    let generation = scope.request_generation();
    for record in records {
        let Some(raw) = &mut record.raw else {
            continue;
        };
        let decision = native_calls
            .and_then(|calls| calls.get(&record.uuid))
            .and_then(|(session, call)| scope.model_privacy(session, *call).ok().flatten());
        // No cuts is an actual generation fact, not an invented association.
        // After a cut, absent native producer metadata is missing evidence;
        // withhold that unproven row rather than guessing from label strings.
        let withhold = match (&generation, decision) {
            (Ok(0), None) => false,
            (Ok(_), Some(withheld)) => withheld,
            _ => true,
        };
        if withhold || values.is_err() {
            // Privacy withholding still skips the entire row; resource provenance
            // must not admit metadata that this boundary intentionally withholds.
            raw.record.raw_omitted_due_to_resource_limit = false;
            raw.request_payload = Default::default();
        } else if let Ok(values) = &values {
            raw.record.secret_values = raw.record.secret_values.union(values);
        }
    }
}

/// [`protect_native_persistence`] over every step scope of an authored
/// multi-step program: each step's sessions register into that step's scope,
/// so a row's provenance decision comes from any scope that knows it; an
/// unregistered row is withheld whenever any scope recorded a privacy cut.
pub fn protect_native_persistence_scoped(
    records: &mut [CapturedRecord],
    scopes: &[&aiperf_core::model::exchange::redact::PersistenceSecrets],
    native_calls: Option<&std::collections::BTreeMap<uuid::Uuid, (String, u32)>>,
) {
    for record in records {
        let Some(raw) = &mut record.raw else {
            continue;
        };
        let decision = native_calls
            .and_then(|calls| calls.get(&record.uuid))
            .and_then(|(session, call)| {
                scopes
                    .iter()
                    .find_map(|scope| scope.model_privacy(session, *call).ok().flatten())
            });
        let any_cut = scopes
            .iter()
            .any(|scope| !matches!(scope.request_generation(), Ok(0)));
        let withhold = match decision {
            Some(withheld) => withheld,
            None => any_cut,
        };
        // A snapshot fault fails closed exactly like the single-scope helper.
        let values = scopes
            .iter()
            .map(|scope| scope.snapshot())
            .collect::<Result<Vec<_>, _>>();
        if withhold || values.is_err() {
            // Privacy withholding still skips the entire row; resource provenance
            // must not admit metadata that this boundary intentionally withholds.
            raw.record.raw_omitted_due_to_resource_limit = false;
            raw.request_payload = Default::default();
        } else if let Ok(values) = values {
            for values in values {
                raw.record.secret_values = raw.record.secret_values.union(&values);
            }
        }
    }
}

/// Serialize the trial's raw rows for the suite route's in-memory publish,
/// converting a serialization fault into [`SerializedRawCapture::Faulted`]
/// (labelled, never propagated; the caller logs the trial identity).
pub fn serialize_raw_rows_for_publish(records: &[CapturedRecord]) -> SerializedRawCapture {
    match serialize_raw_rows(records) {
        Ok((rows, skipped)) => SerializedRawCapture::Rows(rows, skipped),
        Err(error) => SerializedRawCapture::Faulted(format!("{error:#}")),
    }
}

/// Write the trial's `raw.jsonl` (create-new, fsync; Unix no-follow/`0600` —
/// the `records.jsonl` pattern) on the single-trial routes, and return the
/// trial label. Never fails the trial: a writer fault publishes nothing
/// and yields `partial(write_failed)`.
pub fn write_trial_raw_records(trial_dir: &Path, records: &[CapturedRecord]) -> RawArtifactLabel {
    write_trial_raw_records_with(trial_dir, records, write_framed_rows)
}

fn write_trial_raw_records_with(
    trial_dir: &Path,
    records: &[CapturedRecord],
    write: impl FnOnce(std::io::BufWriter<std::fs::File>, &Path, &[Vec<u8>]) -> Result<()>,
) -> RawArtifactLabel {
    let path = trial_dir.join(RAW_RECORDS_FILE);
    let (rows, skipped) = match serialize_raw_rows(records) {
        Ok(serialized) => serialized,
        Err(error) => {
            tracing::warn!(
                error = %format!("{error:#}"),
                "raw capture row serialization failed; the trial keeps its score \
                 and the label says partial(write_failed)"
            );
            return RawArtifactLabel::write_failed();
        }
    };
    let digest = raw_rows_digest(&rows);
    // The create is distinct from the write: only a file THIS call created
    // (create-new succeeded) is ours to remove when a later write fails — a
    // create failure (e.g. a path collision) touched nothing of ours.
    let writer = match aiperf_core::fsio::artifact_file::create_new_writer(&path) {
        Ok(writer) => writer,
        Err(error) => {
            tracing::warn!(
                error = %format!("{error:#}"),
                path = %path.display(),
                "raw capture artifact create failed; the trial keeps its score \
                 and the label says partial(write_failed)"
            );
            return RawArtifactLabel::write_failed();
        }
    };
    if let Err(error) = write(writer, &path, &rows) {
        tracing::warn!(
            error = %format!("{error:#}"),
            path = %path.display(),
            "raw capture artifact write failed; the trial keeps its score \
             and the label says partial(write_failed)"
        );
        // All-or-nothing: remove our incomplete file so no consumer reads it
        // as complete. A removal failure is logged, not fatal — the label
        // already says the artifact is not what it claims.
        if let Err(remove) = std::fs::remove_file(&path)
            && remove.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(
                path = %path.display(),
                error = %remove,
                "removing the incomplete raw capture artifact failed"
            );
        }
        return RawArtifactLabel::write_failed();
    }
    RawArtifactLabel::published_rows(digest, &rows, skipped)
}

/// Write the framed rows (one framing newline each) and fsync.
fn write_framed_rows(
    mut writer: std::io::BufWriter<std::fs::File>,
    path: &Path,
    rows: &[Vec<u8>],
) -> Result<()> {
    use std::io::Write as _;
    for row in rows {
        writer
            .write_all(row)
            .and_then(|()| writer.write_all(b"\n"))
            .with_context(|| format!("writing {}", path.display()))?;
    }
    aiperf_core::fsio::artifact_file::finish_writer(writer, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    use aiperf_core::model::exchange::measure::RequestRecord;
    use aiperf_core::model::metrics::captured::{CapturedHttpExchange, CapturedModelOutput};
    use aiperf_core::model::metrics::{Phase, RecordIngest};

    /// One finalized record whose retained exchange carries the given request
    /// payload and response headers (the writer-fixture shape).
    fn record(payload: &[u8], response_headers: &[(&str, &str)]) -> CapturedRecord {
        let mut transport = RequestRecord::started(1_000_000);
        transport.end_ns = Some(2_000_000);
        transport.status = Some(200);
        transport
            .request_headers
            .insert("authorization".to_owned(), "Bearer sk-test".to_owned());
        transport
            .request_headers
            .insert("content-type".to_owned(), "application/json".to_owned());
        for (name, value) in response_headers {
            transport
                .response_headers
                .insert((*name).to_owned(), (*value).to_owned());
        }
        CapturedRecord {
            uuid: uuid::Uuid::new_v4(),
            x_correlation_id: "corr".to_owned(),
            output: CapturedModelOutput::default(),
            raw: Some(CapturedHttpExchange {
                request_payload: bytes::Bytes::copy_from_slice(payload),
                record: transport,
            }),
            ingest: RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling),
        }
    }

    #[test]
    fn resource_omission_publishes_metadata_and_partial_label_not_missing_exchange() {
        let mut omitted = record(b"", &[]);
        omitted
            .raw
            .as_mut()
            .unwrap()
            .record
            .raw_omitted_due_to_resource_limit = true;
        omitted.ingest.usage.prompt_tokens = Some(0);
        omitted.ingest.usage.prompt_cache_read_tokens = Some(0);
        omitted.ingest.usage.completion_tokens = Some(0);
        let (dir, outcome) = trajectory_fixture(&[(omitted.uuid, Default::default())], 1);
        let records = [omitted.clone()];
        let raw = write_trial_raw_records(dir.path(), &records);
        assert_eq!(raw.rows, 1);
        assert_eq!(raw.rows_skipped, 0);
        assert_eq!(raw.status, RawArtifactStatus::Partial);
        assert_eq!(
            raw.partial_reasons,
            vec![RawPartialReason::RawCaptureResourceExhausted]
        );
        let row: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.path().join(RAW_RECORDS_FILE)).unwrap())
                .unwrap();
        assert_eq!(
            row["payload_omission_reason"],
            "raw_capture_resource_exhausted"
        );
        assert!(row.get("payload").is_none());
        let label = ClientCaptureLabel::from_raw(raw).reconcile(
            &records,
            Some(&outcome),
            dir.path(),
            InContainerModelCalls::Impossible,
        );
        assert!(label.reconciliation.unwrap().reasons.is_empty());
        assert_eq!(label.raw.status, RawArtifactStatus::Partial);
        let SerializedRawCapture::Rows(rows, skipped) = serialize_raw_rows_for_publish(&records)
        else {
            panic!("resource omission must serialize")
        };
        assert_eq!(
            RawArtifactLabel::published_rows(raw_rows_digest(&rows), &rows, skipped),
            label.raw
        );
        omitted.raw = None;
        let missing_dir = tempfile::tempdir().unwrap();
        let missing = write_trial_raw_records(missing_dir.path(), &[omitted]);
        assert_eq!(missing.rows, 0);
        assert_eq!(missing.rows_skipped, 1);
        assert_eq!(
            missing.partial_reasons,
            vec![RawPartialReason::PayloadMissing]
        );
    }

    /// Serialize `records` and parse each row back.
    fn serialized_rows(records: &[CapturedRecord]) -> Vec<serde_json::Value> {
        let (rows, _) = serialize_raw_rows(records).expect("rows serialize");
        rows.iter()
            .map(|row| serde_json::from_slice(row).expect("a row parses"))
            .collect()
    }

    fn trajectory_fixture(
        completed: &[(uuid::Uuid, aiperf_core::model::agent::trajectory::Usage)],
        model_calls: u32,
    ) -> (tempfile::TempDir, AgentOutcome) {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::Blob;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallIndex;
        use aiperf_core::model::agent::trajectory::TrajectoryEvent;
        use aiperf_core::model::agent::trajectory::TrajectoryRecord;
        use aiperf_core::model::agent::trajectory::TrajectoryRef;
        let dir = tempfile::tempdir().expect("trial");
        let mut bytes = Vec::new();
        for (index, (uuid, usage)) in completed.iter().enumerate() {
            let event = TrajectoryRecord {
                persistence: None,
                seq: index as u64,
                path: AgentPath::root(),
                at_ns: index as i64,
                event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                    call: ModelCallIndex::new(index as u32),
                    message: Blob::elided(0),
                    tool_calls: Vec::new(),
                    finish: aiperf_core::model::exchange::measure::FinishReason::ToolCalls,
                    usage: *usage,
                    record_uuid: *uuid,
                }),
            };
            serde_json::to_writer(&mut bytes, &event).expect("event");
            bytes.push(b'\n');
        }
        std::fs::write(dir.path().join("trajectory.jsonl"), &bytes).expect("log");
        let outcome = AgentOutcome {
            stop: aiperf_core::model::agent::stop::AgentStopReason::Submitted,
            ledger: Default::default(),
            counters: aiperf_core::model::agent::limits::AgentCounters {
                model_calls,
                ..Default::default()
            },
            trajectory: Some(TrajectoryRef {
                sha256: format!("{:x}", Sha256::digest(&bytes)),
                records: completed.len() as u64,
            }),
            submit_call: None,
            child_fault: None,
        };
        (dir, outcome)
    }

    /// Named fixture reused by the native-route retirement pins.
    fn reconciled_fixture(
        records: &mut [CapturedRecord],
        completed: &[(uuid::Uuid, aiperf_core::model::agent::trajectory::Usage)],
        model_calls: u32,
    ) -> ClientCaptureLabel {
        let (dir, outcome) = trajectory_fixture(completed, model_calls);
        let raw = write_trial_raw_records(dir.path(), records);
        ClientCaptureLabel::from_raw(raw).reconcile(
            records,
            Some(&outcome),
            dir.path(),
            InContainerModelCalls::Impossible,
        )
    }

    #[test]
    fn private_cut_withholds_only_referring_raw_record_as_payload_missing() {
        let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
            aiperf_core::model::exchange::redact::SecretValues::new(["ab-private".into()]),
        );
        scope.register_tool_owner(7, "session", "call-cut").unwrap();
        scope.capture_command_cut("command-cut", b"a", 1).unwrap();
        scope
            .retain_tool_output(Some(7), "call-cut", "command-cut", b"a", &[])
            .unwrap();
        scope.register_model("session", 0, false).unwrap();
        scope.register_model("session", 1, true).unwrap();
        let initial = record(
            br#"{"messages":[{"role":"assistant","content":"unrelated a"}]}"#,
            &[],
        );
        let mut after = record(
            br#"{"messages":[{"role":"tool","tool_call_id":"call-cut","content":"a"}]}"#,
            &[],
        );
        after.uuid = uuid::Uuid::from_u128(10);
        after.ingest.usage.prompt_tokens = Some(17);
        let before = after.clone();
        let calls = std::collections::BTreeMap::from([
            (initial.uuid, ("session".to_owned(), 0)),
            (after.uuid, ("session".to_owned(), 1)),
        ]);
        let mut records = [initial.clone(), after];
        protect_native_persistence(&mut records, &scope, Some(&calls));
        assert_eq!(records[1].uuid, before.uuid);
        assert_eq!(records[1].ingest, before.ingest);
        assert_eq!(
            records[0].raw.as_ref().unwrap().request_payload,
            initial.raw.as_ref().unwrap().request_payload
        );
        let dir = tempfile::tempdir().unwrap();
        let label = write_trial_raw_records(dir.path(), &records);
        assert_eq!(label.status, RawArtifactStatus::Partial);
        assert_eq!(label.rows, 1);
        assert_eq!(label.rows_skipped, 1);
        assert!(
            label
                .partial_reasons
                .contains(&RawPartialReason::PayloadMissing)
        );
        let published = std::fs::read(dir.path().join(RAW_RECORDS_FILE)).unwrap();
        let row: serde_json::Value = serde_json::from_slice(&published).unwrap();
        assert_eq!(row["metadata"]["x_request_id"], initial.uuid.to_string());
        assert_eq!(row["payload"]["messages"][0]["role"], "assistant");
        assert_eq!(row["payload"]["messages"][0]["content"], "unrelated a");
    }

    #[test]
    fn producer_bridge_drives_withholding_and_fail_closed_unknowns() {
        // Synthetic scope/consumer control; real queueing and issuance are
        // exercised by the runtime's agent_request_plane integration suite.
        let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
            aiperf_core::model::exchange::redact::SecretValues::new(["ab-private".into()]),
        );
        scope.register_tool_owner(7, "session", "call-cut").unwrap();
        scope.capture_command_cut("command-cut", b"a", 1).unwrap();
        scope
            .retain_tool_output(Some(7), "call-cut", "command-cut", b"a", &[])
            .unwrap();
        // Pre-cut call registered clean; the post-cut call is withheld; a
        // second session's complete unrelated body stays clean even while it
        // echoes the cut call's wire id (ID collision is session-scoped).
        scope.register_model("session", 0, false).unwrap();
        scope.register_model("session", 1, true).unwrap();
        scope.register_model("other", 0, false).unwrap();
        let pre = record(br#"{"messages":[{"role":"user","content":"hello"}]}"#, &[]);
        let mut cut = record(
            br#"{"messages":[{"role":"tool","tool_call_id":"call-cut","content":"a"}]}"#,
            &[],
        );
        cut.uuid = uuid::Uuid::from_u128(20);
        let mut unrelated = record(
            br#"{"messages":[{"role":"tool","tool_call_id":"call-cut","content":"a"}]}"#,
            &[],
        );
        unrelated.uuid = uuid::Uuid::from_u128(21);
        let mut unknown = record(br#"{"messages":[{"role":"user","content":"late"}]}"#, &[]);
        unknown.uuid = uuid::Uuid::from_u128(22);
        scope.register_model_record(pre.uuid, "session", 0).unwrap();
        scope.register_model_record(cut.uuid, "session", 1).unwrap();
        scope
            .register_model_record(unrelated.uuid, "other", 0)
            .unwrap();
        let calls = scope.model_records().unwrap();
        let mut records = [pre.clone(), cut.clone(), unrelated.clone(), unknown];
        protect_native_persistence(&mut records, &scope, Some(&calls));
        // Pre-cut and complete-unrelated rows persist byte-identically.
        assert_eq!(
            records[0].raw.as_ref().unwrap().request_payload,
            pre.raw.as_ref().unwrap().request_payload
        );
        assert_eq!(
            records[2].raw.as_ref().unwrap().request_payload,
            unrelated.raw.as_ref().unwrap().request_payload
        );
        // The tainted call's row is withheld with identity/timing/counts kept.
        let withheld = records[1].raw.as_ref().unwrap();
        assert!(withheld.request_payload.is_empty());
        assert_eq!(records[1].uuid, cut.uuid);
        assert_eq!(records[1].ingest, cut.ingest);
        assert_eq!(
            withheld.record.end_ns,
            cut.raw.as_ref().unwrap().record.end_ns
        );
        // After a cut, an unregistered UUID is missing evidence: withheld.
        assert!(records[3].raw.as_ref().unwrap().request_payload.is_empty());
    }

    #[test]
    fn scoped_protection_consults_every_step_scope_and_fails_closed() {
        // A privacy cut first observed under a later step's scope withholds
        // that step's tainted row while the earlier step's clean row persists.
        let step_one = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
            aiperf_core::model::exchange::redact::SecretValues::new(["ab-private".into()]),
        );
        step_one.register_model("session-one", 0, false).unwrap();
        let step_two = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
            aiperf_core::model::exchange::redact::SecretValues::new(["ab-private".into()]),
        );
        step_two
            .register_tool_owner(3, "session-two", "call-cut")
            .unwrap();
        step_two
            .capture_command_cut("command-cut", b"a", 1)
            .unwrap();
        step_two
            .retain_tool_output(Some(3), "call-cut", "command-cut", b"a", &[])
            .unwrap();
        step_two.register_model("session-two", 0, false).unwrap();
        step_two.register_model("session-two", 1, true).unwrap();
        let clean = record(br#"{"messages":[{"role":"user","content":"hello"}]}"#, &[]);
        let mut tainted = record(
            br#"{"messages":[{"role":"tool","tool_call_id":"call-cut","content":"a"}]}"#,
            &[],
        );
        tainted.uuid = uuid::Uuid::from_u128(30);
        let mut unknown = record(br#"{"messages":[{"role":"user","content":"late"}]}"#, &[]);
        unknown.uuid = uuid::Uuid::from_u128(31);
        step_one
            .register_model_record(clean.uuid, "session-one", 0)
            .unwrap();
        step_two
            .register_model_record(tainted.uuid, "session-two", 1)
            .unwrap();
        let mut calls = step_one.model_records().unwrap();
        calls.extend(step_two.model_records().unwrap());
        let scopes: Vec<&aiperf_core::model::exchange::redact::PersistenceSecrets> =
            vec![&step_one, &step_two];
        let mut records = [clean.clone(), tainted.clone(), unknown.clone()];
        protect_native_persistence_scoped(&mut records, &scopes, Some(&calls));
        // The clean step-one row and its bytes persist.
        assert_eq!(
            records[0].raw.as_ref().unwrap().request_payload,
            clean.raw.as_ref().unwrap().request_payload
        );
        // The step-two cut withholds its tainted row through its own scope.
        assert!(records[1].raw.as_ref().unwrap().request_payload.is_empty());
        // After any cut, a row no scope registered is withheld (fail closed).
        assert!(records[2].raw.as_ref().unwrap().request_payload.is_empty());
    }

    #[test]
    fn raw_reconciliation_dropped_duplicate_and_usage_mismatch_are_never_complete() {
        use reconciliation::{ReconciliationReason as Reason, ReconciliationStatus as Status};
        let mut first = record(b"{}", &[]);
        first.ingest.usage.prompt_tokens = Some(10);
        first.ingest.usage.prompt_cache_read_tokens = Some(3);
        first.ingest.usage.completion_tokens = Some(2);
        let usage = aiperf_core::model::agent::trajectory::Usage {
            prompt_tokens: 10,
            cached_prompt_tokens: 3,
            completion_tokens: 2,
        };
        let completed = [(first.uuid, usage)];
        let healthy = reconciled_fixture(&mut [first.clone()], &completed, 1);
        assert_eq!(
            healthy.reconciliation.as_ref().unwrap().status,
            Status::Matched
        );
        assert_eq!(healthy.raw.status, RawArtifactStatus::Complete);
        for (mut rows, calls, counter, reason) in [
            (Vec::new(), completed.to_vec(), 1, Reason::ModelCallCount),
            (
                vec![first.clone(), first.clone()],
                completed.to_vec(),
                2,
                Reason::RecordIdentity,
            ),
            (
                vec![first.clone()],
                vec![(uuid::Uuid::nil(), usage)],
                1,
                Reason::CompletedIdentity,
            ),
            (
                vec![first.clone()],
                vec![completed[0], completed[0]],
                1,
                Reason::CompletedIdentity,
            ),
            (
                vec![first.clone()],
                vec![(
                    first.uuid,
                    aiperf_core::model::agent::trajectory::Usage {
                        cached_prompt_tokens: 0,
                        ..usage
                    },
                )],
                1,
                Reason::Usage,
            ),
        ] {
            let label = reconciled_fixture(&mut rows, &calls, counter);
            assert_eq!(label.raw.status, RawArtifactStatus::Partial, "{reason:?}");
            let reconciliation = label.reconciliation.unwrap();
            assert_eq!(reconciliation.status, Status::Mismatched);
            assert!(
                reconciliation.reasons.contains(&reason),
                "{reason:?}: {reconciliation:?}"
            );
        }
        let mut missing = first.clone();
        missing.raw = None;
        let label = reconciled_fixture(&mut [missing], &completed, 1);
        assert_eq!(label.raw.rows, 0);
        assert_eq!(label.raw.rows_skipped, 1);
        assert!(
            label
                .reconciliation
                .unwrap()
                .reasons
                .contains(&Reason::RawIdentity)
        );
    }

    #[test]
    fn raw_reconciliation_accepts_usage_without_optional_cache_detail() {
        use aiperf_core::model::exchange::measure::Response;
        use aiperf_core::model::exchange::measure::SseMessage;
        use aiperf_core::model::exchange::usage::UsageView;

        // Exact data packets from the retained native eval's submit response.
        const FRAMES: [&str; 4] = [
            r#"{"id":"chatcmpl-owned-kube-1eba1f1d716dc8dbc79d","object":"chat.completion.chunk","created":0,"model":"fixture-model","choices":[{"index":0,"finish_reason":null,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_owned_kube_proof_submit","type":"function","function":{"name":"submit","arguments":"{"}}]}}]}"#,
            r#"{"id":"chatcmpl-owned-kube-1eba1f1d716dc8dbc79d","object":"chat.completion.chunk","created":0,"model":"fixture-model","choices":[{"index":0,"finish_reason":"tool_calls","delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}}]}"#,
            r#"{"id":"chatcmpl-owned-kube-1eba1f1d716dc8dbc79d","object":"chat.completion.chunk","created":0,"model":"fixture-model","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
            "[DONE]",
        ];
        let mut row = record(
            b"{\"stream\":true,\"stream_options\":{\"include_usage\":true}}",
            &[],
        );
        row.uuid = uuid::Uuid::from_u128(1);
        for frame in FRAMES {
            let message = SseMessage::parse(&format!("data: {frame}"), 1_500_000);
            if let Some(data) = message.data() {
                let parsed: serde_json::Value = serde_json::from_str(&data).expect("chunk");
                if let Some(usage) = parsed.get("usage").and_then(UsageView::from_value) {
                    row.ingest.usage.prompt_tokens = usage.prompt_tokens();
                    row.ingest.usage.completion_tokens = usage.completion_tokens();
                    row.ingest.usage.total_tokens = usage.total_tokens();
                    row.ingest.usage.prompt_cache_read_tokens = usage.prompt_cache_read_tokens();
                }
            }
            row.raw
                .as_mut()
                .unwrap()
                .record
                .responses
                .push(Response::Sse(message));
        }
        assert_eq!(row.ingest.usage.prompt_tokens, Some(1));
        assert_eq!(row.ingest.usage.completion_tokens, Some(1));
        assert_eq!(row.ingest.usage.total_tokens, Some(2));
        assert_eq!(row.ingest.usage.prompt_cache_read_tokens, None);
        let usage = aiperf_core::model::agent::trajectory::Usage {
            prompt_tokens: 1,
            cached_prompt_tokens: 0,
            completion_tokens: 1,
        };
        let (dir, outcome) = trajectory_fixture(&[(row.uuid, usage)], 1);
        let raw = write_trial_raw_records(dir.path(), std::slice::from_mut(&mut row));
        let label = ClientCaptureLabel::from_raw(raw).reconcile(
            std::slice::from_ref(&row),
            Some(&outcome),
            dir.path(),
            InContainerModelCalls::NotObserved,
        );
        assert_eq!(label.raw.status, RawArtifactStatus::Complete);
        let reconciliation = label.reconciliation.unwrap();
        assert_eq!(reconciliation.status, ReconciliationStatus::Matched);
        assert!(reconciliation.reasons.is_empty());
        assert_eq!(reconciliation.completed_calls, 1);
        assert_eq!(row.ingest.usage.prompt_cache_read_tokens, None);
        let published: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join(RAW_RECORDS_FILE)).expect("published raw"),
        )
        .expect("raw row");
        let responses = published["responses"].as_array().unwrap();
        assert_eq!(responses.len(), FRAMES.len());
        for (response, frame) in responses.iter().zip(FRAMES) {
            assert_eq!(response["packets"][0]["value"], frame);
        }
    }

    #[test]
    fn raw_reconciliation_missing_usage_and_clamped_counts_are_not_silently_matched() {
        use reconciliation::ReconciliationReason as Reason;
        for field in 0..3 {
            for clamped in [false, true] {
                let mut usage = aiperf_core::model::agent::trajectory::Usage::default();
                let mut row = record(b"{}", &[]);
                row.ingest.usage.prompt_tokens = Some(0);
                row.ingest.usage.prompt_cache_read_tokens = Some(0);
                row.ingest.usage.completion_tokens = Some(0);
                let server = clamped.then_some(u64::from(u32::MAX) + 1);
                match field {
                    0 => {
                        row.ingest.usage.prompt_tokens = server;
                        if clamped {
                            usage.prompt_tokens = u32::MAX;
                        }
                    }
                    1 => {
                        row.ingest.usage.prompt_cache_read_tokens = server;
                        usage.cached_prompt_tokens = if clamped { u32::MAX } else { 1 };
                    }
                    _ => {
                        row.ingest.usage.completion_tokens = server;
                        if clamped {
                            usage.completion_tokens = u32::MAX;
                        }
                    }
                }
                let expected = if clamped {
                    Reason::Usage
                } else {
                    Reason::UsageUnavailable
                };
                let uuid = row.uuid;
                let label = reconciled_fixture(&mut [row], &[(uuid, usage)], 1);
                assert_eq!(
                    label.raw.status,
                    RawArtifactStatus::Partial,
                    "field={field} clamped={clamped}"
                );
                assert_eq!(
                    label.reconciliation.unwrap().reasons,
                    vec![expected],
                    "field={field} clamped={clamped}"
                );
            }
        }
    }

    #[test]
    fn raw_reconciliation_unavailable_or_corrupt_seal_never_claims_complete() {
        use reconciliation::ReconciliationReason as Reason;
        for fault in 0..5 {
            let mut row = record(b"{}", &[]);
            row.ingest.usage.prompt_tokens = Some(0);
            row.ingest.usage.prompt_cache_read_tokens = Some(0);
            row.ingest.usage.completion_tokens = Some(0);
            let (dir, mut outcome) = trajectory_fixture(&[(row.uuid, Default::default())], 1);
            match fault {
                0 => outcome.trajectory = None,
                1 => std::fs::remove_file(dir.path().join("trajectory.jsonl")).unwrap(),
                2 => std::fs::write(dir.path().join("trajectory.jsonl"), b"not json\n").unwrap(),
                3 => outcome.trajectory.as_mut().unwrap().sha256 = "0".repeat(64),
                _ => outcome.trajectory.as_mut().unwrap().records += 1,
            }
            let rows = [row];
            let raw = write_trial_raw_records(dir.path(), &rows);
            let label = ClientCaptureLabel::from_raw(raw).reconcile(
                &rows,
                Some(&outcome),
                dir.path(),
                InContainerModelCalls::Impossible,
            );
            assert_eq!(
                label.raw.status,
                RawArtifactStatus::Partial,
                "fault={fault}"
            );
            assert_eq!(
                label.reconciliation.unwrap().reasons,
                vec![Reason::TrajectoryUnavailable]
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn raw_reconciliation_special_file_and_symlink_are_unavailable_not_blocking() {
        use std::os::unix::{ffi::OsStrExt, fs::symlink};
        for is_fifo in [false, true] {
            let (dir, outcome) = trajectory_fixture(&[], 1);
            let path = dir.path().join("trajectory.jsonl");
            std::fs::remove_file(&path).unwrap();
            if is_fifo {
                let name = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
                // SAFETY: name is a live NUL-terminated path in this test's directory.
                assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
            } else {
                symlink("missing", &path).unwrap();
            }
            let rows = [record(b"{}", &[])];
            let raw = write_trial_raw_records(dir.path(), &rows);
            let label = ClientCaptureLabel::from_raw(raw).reconcile(
                &rows,
                Some(&outcome),
                dir.path(),
                InContainerModelCalls::Impossible,
            );
            assert_eq!(label.raw.status, RawArtifactStatus::Partial);
            assert_eq!(
                label.reconciliation.unwrap().reasons,
                vec![reconciliation::ReconciliationReason::TrajectoryUnavailable]
            );
        }
    }

    #[test]
    fn raw_reconciliation_counts_reject_invented_skips_and_unpublished_rows() {
        use reconciliation::ReconciliationReason as Reason;
        let row = record(b"{}", &[]);
        let (dir, outcome) = trajectory_fixture(&[], 1);
        for raw in [
            RawArtifactLabel::published("sha256:fixture".to_owned(), 0, 1),
            RawArtifactLabel::published("sha256:fixture".to_owned(), 2, 0),
        ] {
            let label = ClientCaptureLabel::from_raw(raw).reconcile(
                std::slice::from_ref(&row),
                Some(&outcome),
                dir.path(),
                InContainerModelCalls::Impossible,
            );
            assert_eq!(label.raw.status, RawArtifactStatus::Partial);
            assert_eq!(
                label.reconciliation.unwrap().reasons,
                vec![Reason::RawCount]
            );
        }
        let mut cancelled = row;
        cancelled.raw.as_mut().unwrap().record.end_ns = None;
        let label = ClientCaptureLabel::from_raw(RawArtifactLabel::write_failed()).reconcile(
            &[cancelled],
            Some(&outcome),
            dir.path(),
            InContainerModelCalls::Impossible,
        );
        let reconciliation = label.reconciliation.unwrap();
        assert_eq!(
            reconciliation.request_only_rows, 0,
            "no request-only row was published"
        );
        assert!(
            reconciliation
                .reasons
                .contains(&Reason::ArtifactUnavailable)
        );
    }

    #[test]
    fn raw_reconciliation_request_only_cancelled_row_is_counted_but_partial() {
        let mut cancelled = record(br#"{"messages":[]}"#, &[]);
        let exchange = cancelled.raw.as_mut().unwrap();
        exchange.record.end_ns = None;
        exchange.record.status = None;
        let label = reconciled_fixture(&mut [cancelled], &[], 1);
        assert_eq!(label.raw.rows, 1);
        assert_eq!(label.raw.rows_skipped, 0);
        assert_eq!(label.raw.status, RawArtifactStatus::Partial);
        assert_eq!(
            label.raw.partial_reasons,
            vec![RawPartialReason::ExchangeIncomplete]
        );
        let reconciliation = label.reconciliation.unwrap();
        assert_eq!(reconciliation.status, ReconciliationStatus::Matched);
        assert_eq!(reconciliation.request_only_rows, 1);
        assert_eq!(reconciliation.model_calls, reconciliation.records);
        assert_eq!(
            reconciliation.records,
            reconciliation.raw_rows + reconciliation.rows_skipped
        );
    }

    #[test]
    fn raw_reconciliation_tool_container_visibility_is_never_a_count() {
        use crate::model::wire::policy::PhaseNetwork;
        assert_eq!(
            InContainerModelCalls::from(PhaseNetwork::NoNetwork),
            InContainerModelCalls::Impossible
        );
        assert_eq!(
            InContainerModelCalls::from(PhaseNetwork::Public),
            InContainerModelCalls::NotObserved
        );
        assert_eq!(
            serde_json::to_value(InContainerModelCalls::NotObserved).unwrap(),
            "not_observed"
        );
    }

    /// REQ-NC3: request credentials are redacted by the shared writer, and
    /// response headers never reach the artifact at all — the oracle's raw
    /// writer suppresses them by construction, so a gateway `set-cookie` is
    /// omitted, not merely masked.
    #[test]
    fn request_credentials_are_redacted_and_response_headers_are_omitted() {
        let records = vec![record(
            br#"{"model":"m","messages":[]}"#,
            &[
                ("set-cookie", "session=secret"),
                ("x-auth-token", "tok"),
                ("content-type", "text/event-stream"),
            ],
        )];
        let rows = serialized_rows(&records);
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        // The shared writer redacts the request side itself.
        assert_eq!(row["request_headers"]["authorization"], "<redacted>");
        assert_eq!(row["request_headers"]["content-type"], "application/json");
        // The response side is omitted entirely.
        assert!(
            row.get("response_headers").is_none(),
            "response headers must not reach raw.jsonl: {row}"
        );
        let serialized = serde_json::to_string(row).unwrap();
        assert!(
            !serialized.contains("session=secret") && !serialized.contains("tok"),
            "no response header value may leak: {serialized}"
        );
        // The payload is embedded verbatim.
        assert_eq!(
            row["payload"],
            serde_json::json!({"model": "m", "messages": []})
        );
    }

    #[test]
    fn a_record_without_a_usable_payload_is_skipped_never_written_empty() {
        let records = vec![
            record(br#"{"model":"m"}"#, &[]),
            record(b"", &[]), // empty payload: REQ-NC1 forbids the row
            {
                // No retained exchange (pre-transport failure or mid-flight abort).
                let mut without = record(br#"{"model":"m"}"#, &[]);
                without.raw = None;
                without
            },
        ];
        let (rows, skipped) = serialize_raw_rows(&records).expect("rows serialize");
        assert_eq!(rows.len(), 1, "only the usable record produces a row");
        assert_eq!(skipped, 2);
    }

    #[test]
    fn the_label_reports_partial_payload_missing_with_counts() {
        let records = vec![record(br#"{"model":"m"}"#, &[]), record(b"", &[])];
        let (rows, skipped) = serialize_raw_rows(&records).expect("rows serialize");
        let label = RawArtifactLabel::published(raw_rows_digest(&rows), rows.len() as u64, skipped);
        assert_eq!(label.status, RawArtifactStatus::Partial);
        assert_eq!(
            label.partial_reasons,
            vec![RawPartialReason::PayloadMissing]
        );
        assert_eq!(label.rows, 1);
        assert_eq!(label.rows_skipped, 1);
        assert!(label.digest.is_some());
    }

    #[test]
    fn a_write_fault_yields_partial_write_failed_and_no_file() {
        let dir = tempfile::tempdir().expect("trial dir");
        // A regular file already at the artifact path makes the create-new
        // open fail, as a filesystem fault would.
        std::fs::write(dir.path().join(RAW_RECORDS_FILE), b"occupied").expect("occupant");
        let records = vec![record(br#"{"model":"m"}"#, &[])];
        let label = write_trial_raw_records(dir.path(), &records);
        assert_eq!(label.status, RawArtifactStatus::Partial);
        assert_eq!(label.partial_reasons, vec![RawPartialReason::WriteFailed]);
        assert_eq!(label.rows, 0);
        assert!(label.digest.is_none());
        // The pre-existing occupant is untouched (create-new never follows or
        // truncates), and no new artifact appeared.
        let bytes = std::fs::read(dir.path().join(RAW_RECORDS_FILE)).expect("occupant remains");
        assert_eq!(bytes, b"occupied");
    }

    #[test]
    fn malformed_payload_faults_serialization_without_an_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let records = vec![record(b"not json", &[])];
        assert!(serialize_raw_rows(&records).is_err());
        assert!(matches!(
            serialize_raw_rows_for_publish(&records),
            SerializedRawCapture::Faulted(_)
        ));
        let label = write_trial_raw_records(dir.path(), &records);
        assert_eq!(label.partial_reasons, vec![RawPartialReason::WriteFailed]);
        assert!(!dir.path().join(RAW_RECORDS_FILE).exists());
    }

    #[test]
    fn a_post_create_write_fault_removes_only_our_incomplete_file() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let records = vec![record(br#"{"model":"m"}"#, &[])];
        let label = write_trial_raw_records_with(dir.path(), &records, |mut writer, _, rows| {
            writer.write_all(&rows[0])?;
            writer.flush()?;
            Err(std::io::Error::from(std::io::ErrorKind::StorageFull).into())
        });
        assert_eq!(label.partial_reasons, vec![RawPartialReason::WriteFailed]);
        assert!(label.digest.is_none());
        assert!(!dir.path().join(RAW_RECORDS_FILE).exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_dangling_symlink_is_refused_without_creating_its_target() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("must-not-create");
        let path = dir.path().join(RAW_RECORDS_FILE);
        std::os::unix::fs::symlink(&target, &path).unwrap();
        let records = vec![record(br#"{"model":"m"}"#, &[])];
        let label = write_trial_raw_records(dir.path(), &records);
        assert_eq!(label.partial_reasons, vec![RawPartialReason::WriteFailed]);
        assert_eq!(std::fs::read_link(path).unwrap(), target);
        assert!(!target.exists());
    }

    #[cfg(unix)]
    #[test]
    fn the_artifact_is_owner_only_and_digest_bound() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().expect("trial dir");
        let records = vec![record(br#"{"model":"m"}"#, &[])];
        let label = write_trial_raw_records(dir.path(), &records);
        assert_eq!(label.status, RawArtifactStatus::Complete);
        let metadata = std::fs::symlink_metadata(dir.path().join(RAW_RECORDS_FILE))
            .expect("the artifact exists");
        assert!(metadata.file_type().is_file(), "never a symlink");
        assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
        // The digest binds the exact published bytes.
        let bytes = std::fs::read(dir.path().join(RAW_RECORDS_FILE)).expect("read back");
        assert_eq!(
            label.digest.as_deref(),
            Some(format!("sha256:{:x}", Sha256::digest(&bytes)).as_str())
        );
    }
}
