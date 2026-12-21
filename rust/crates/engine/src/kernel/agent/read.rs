// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict, bounded, no-follow reader for `aiperf.trajectory/1` trial
//! directories.
//!
//! This is the inspection/import-side counterpart of the writer in
//! [`crate::kernel::agent::trajectory`]: it opens the trial directory and every file in it
//! descriptor-relative with no-follow semantics, bounds every read, strictly
//! decodes each record (the record type itself enforces canonical form),
//! requires the dense sink-assigned sequence, and verifies every referenced
//! payload against the `blobs.idx` digest and length. A malformed log, a
//! digest mismatch, a dangling payload reference, foreign bytes in the
//! payload store, or an unmarked mix of stored and elided references are all
//! hard errors.
//!
//! Eval-owned sibling files (`trial.json`, `records.jsonl`, `patch.diff`,
//! `verifier/`, `artifacts/`) are not part of the trajectory layout and are
//! neither read nor required here; the trial seal (`trial.json`) is
//! verified by the eval inspection layer that owns that document, reading it
//! through [`read_metadata_file`].

use std::collections::{BTreeSet, HashMap};
use std::io::{self, BufRead, Read};
use std::path::Path;

use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES;
use aiperf_core::model::agent::trajectory::PersistenceProvenance;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use sha2::{Digest, Sha256};

use aiperf_workloads::agent::blobs::{BlobResolver, FileBlobResolver};

use aiperf_workloads::agent::trajectory_fs::Directory;

/// The whole-log byte bound. One inline record is at most
/// [`MAX_INLINE_RECORD_BYTES`]; this cap bounds the line count as well, so
/// validation time and memory stay proportional to a fixed constant.
const MAX_TRAJECTORY_LOG_BYTES: u64 = 256 * 1024 * 1024;

/// The total resolved-payload byte bound. Payloads are hashed and held in
/// memory for rendering; the bound keeps a hostile or corrupt store from
/// exhausting the inspecting process.
const MAX_TOTAL_PAYLOAD_BYTES: u64 = 1 << 30;

/// The read failed. Diagnostics name files, sequence numbers, error classes,
/// and byte columns; they never echo record content or payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TrajectoryReadError {
    /// The trial path could not be canonicalized or is not a directory.
    #[error("trajectory path is not a readable directory")]
    NotDirectory,
    /// `trajectory.jsonl` is absent (or not a regular file) in the directory.
    #[error("trajectory directory holds no readable trajectory.jsonl")]
    MissingLog,
    /// `trajectory.jsonl` exceeds the whole-log byte bound.
    #[error("trajectory log exceeds its byte bound")]
    LogTooLarge,
    /// The log's final line is not newline-terminated (a truncated write).
    #[error("trajectory log's final record is not newline-terminated")]
    TruncatedFinalRecord,
    /// One log line exceeds the inline-record byte bound.
    #[error("trajectory record on line {0} exceeds the inline byte bound")]
    RecordTooLarge(u64),
    /// A log line failed the strict canonical record decode. The detail is
    /// the serde error class and column, never the offending content.
    #[error("trajectory record on line {0} is invalid: {1}")]
    InvalidRecord(u64, String),
    /// A record's sink-assigned sequence does not match its line index.
    #[error("trajectory record on line {line} carries sequence {seq}")]
    NonDenseSequence {
        /// The zero-based line index.
        line: u64,
        /// The sequence number the record carried.
        seq: u64,
    },
    /// The first record is not the session's `started` header.
    #[error("trajectory log does not begin with a session-started record")]
    MissingHeader,
    /// The log mixes stored references with elisions on records that lack
    /// explicit selective persistence provenance. Such a mix cannot be
    /// labelled as blanket redaction.
    #[error("trajectory log mixes stored and elided payload references")]
    MixedRedactionState,
    /// `blobs.idx` is malformed (bad row shape, digest, length, or a
    /// duplicate sequence number).
    #[error("trajectory blob index is invalid")]
    InvalidIndex,
    /// A `blobs/` directory exists without a readable `blobs.idx`.
    #[error("trajectory holds a blob store without its index")]
    BlobStoreWithoutIndex,
    /// A record references a stored payload the index does not name.
    #[error("trajectory record references payload sequence {0} absent from the index")]
    DanglingBlobRef(u32),
    /// A payload's file is missing, or its bytes fail the indexed length or
    /// SHA-256 digest.
    #[error("payload sequence {0} is missing or fails its indexed length or digest")]
    BlobDigestMismatch(u32),
    /// An entry inside `blobs/` is named by no index row (or is not a regular
    /// file). The name is sanitized at capture: control and format characters
    /// render as escape-debug forms, so a hostile store cannot inject
    /// terminal sequences through stderr.
    #[error("blob store holds an entry no index row names: {0}")]
    ForeignBlobFile(String),
    /// A metadata document exceeds its byte bound.
    #[error("metadata document exceeds its byte bound")]
    MetadataTooLarge,
    /// Resolved payload bytes exceed the total bound.
    #[error("trajectory payloads exceed the total byte bound")]
    PayloadsTooLarge,
    /// An I/O error occurred while reading the trajectory.
    #[error("trajectory I/O error: {0}")]
    Io(io::ErrorKind),
}

/// How one payload reference stood at read time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadStatus {
    /// The payload was read from the store and verified against its index
    /// digest and length.
    Resolved,
    /// The payload was elided by the producer; only its length is known.
    Elided,
    /// The reference is `stored` but this directory retains no payload store
    /// (a summary-mode log records references without payloads).
    NotRetained,
}

/// A fully validated `aiperf.trajectory/1` trial directory.
#[derive(Debug)]
pub struct ReadTrajectory {
    /// The decoded records in log order. Payloads that resolved are attached
    /// to their [`Blob`](aiperf_core::model::agent::trajectory::Blob).
    pub records: Vec<TrajectoryRecord>,
    /// Lowercase hex SHA-256 of the exact `trajectory.jsonl` bytes.
    pub sha256: String,
    /// Total resolved payload bytes.
    pub payload_bytes: u64,
    /// Whether payloads are blanket-elided without selective persistence markers.
    pub redacted: bool,
    /// Whether a payload store (`blobs.idx` + `blobs/`) was present.
    pub has_store: bool,
}

impl ReadTrajectory {
    /// Whether exact environment-sourced values were selectively replaced.
    /// This is not blanket redaction: other sensitive content may remain.
    pub fn has_persistence_redaction(&self) -> bool {
        self.records
            .iter()
            .any(|record| record.persistence.is_some())
    }

    /// The status of one payload reference as read.
    pub fn payload_status(&self, reference: &BlobRef) -> PayloadStatus {
        match reference {
            BlobRef::Elided { .. } => PayloadStatus::Elided,
            BlobRef::Stored { .. } if self.has_store => PayloadStatus::Resolved,
            BlobRef::Stored { .. } => PayloadStatus::NotRetained,
        }
    }
}

/// Read and fully validate one `aiperf.trajectory/1` trial directory.
///
/// Every referenced payload is resolved, length-checked, and digest-verified;
/// the returned records carry the resolved payloads. Validation failures are
/// total: no partial render is possible on a rejected directory.
pub fn read_trajectory(dir: &Path) -> Result<ReadTrajectory, TrajectoryReadError> {
    let canonical = dir
        .canonicalize()
        .map_err(|_| TrajectoryReadError::NotDirectory)?;
    if !canonical.is_dir() {
        return Err(TrajectoryReadError::NotDirectory);
    }
    let directory =
        Directory::open(&canonical).map_err(|error| TrajectoryReadError::Io(error.kind()))?;
    read_beneath(directory, Some(&canonical))
}

/// Descriptor-relative variant of [`read_trajectory`]: reads beneath an
/// already-held trial-directory descriptor (the evidence route's admitted
/// custody), so the trial's pathname is never resolved and a same-path
/// replacement of the run directory can never redirect the read into a
/// successor.
#[cfg(unix)]
pub fn read_trajectory_at(dir: &std::fs::File) -> Result<ReadTrajectory, TrajectoryReadError> {
    let directory = Directory::at(dir).map_err(|error| TrajectoryReadError::Io(error.kind()))?;
    read_beneath(directory, None)
}

/// The shared read beneath a held directory descriptor. `canonical` is the
/// pathname shell's resolved path (its store listing uses the host readdir);
/// the descriptor-relative entry lists the store beneath the held descriptor.
fn read_beneath(
    directory: Directory,
    canonical: Option<&Path>,
) -> Result<ReadTrajectory, TrajectoryReadError> {
    let (records, sha256) = read_log(&directory)?;

    // Selective elision is record-local and remains Sensitive, not blanket
    // redaction. A marker on another record cannot explain an unmarked elision.
    let mut has_stored = false;
    let mut has_elided = false;
    let mut has_unmarked_elision = false;
    let mut has_persistence_marker = false;
    for record in &records {
        has_persistence_marker |= record.persistence.is_some();
        for blob in record.blobs() {
            match blob.reference() {
                BlobRef::Stored { .. } => has_stored = true,
                BlobRef::Elided { .. } => {
                    has_elided = true;
                    has_unmarked_elision |=
                        record.persistence != Some(PersistenceProvenance::EnvSourcedRedacted);
                }
            }
        }
    }
    if has_stored && has_unmarked_elision {
        return Err(TrajectoryReadError::MixedRedactionState);
    }
    let redacted = has_elided && !has_stored && !has_persistence_marker;

    let has_index = match directory.file("blobs.idx", false) {
        Ok(_) => true,
        Err(error) if error.kind() == io::ErrorKind::NotFound => false,
        Err(error) => return Err(TrajectoryReadError::Io(error.kind())),
    };
    let has_store_dir = match directory.child("blobs", false) {
        Ok(_) => true,
        Err(error) if error.kind() == io::ErrorKind::NotFound => false,
        Err(error) => return Err(TrajectoryReadError::Io(error.kind())),
    };
    if !has_index && has_store_dir {
        return Err(TrajectoryReadError::BlobStoreWithoutIndex);
    }
    if has_index {
        return match canonical {
            Some(canonical) => read_with_store(canonical, records, sha256, redacted),
            #[cfg(unix)]
            None => read_with_store_beneath(&directory, records, sha256, redacted),
            // `None` is the descriptor-relative entry (`read_trajectory_at`),
            // which is unix-only.
            #[cfg(not(unix))]
            None => Err(TrajectoryReadError::Io(io::ErrorKind::Unsupported)),
        };
    }
    // Without a store, stored references stay detached (summary mode) and
    // elided references were never retained; nothing resolves, so nothing is
    // hashed.
    Ok(ReadTrajectory {
        records,
        sha256,
        payload_bytes: 0,
        redacted,
        has_store: false,
    })
}

/// Read one small metadata document (for example the eval-owned
/// `trial.json` seal or the run's `plan.json`) beside a trajectory with
/// the same descriptor-relative no-follow, bounded posture as the log itself.
/// `dir` must be absolute (canonicalize first); `name` must be a single safe
/// file name.
pub fn read_metadata_file(
    dir: &Path,
    name: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, TrajectoryReadError> {
    let directory = Directory::open(dir).map_err(|error| TrajectoryReadError::Io(error.kind()))?;
    read_metadata_beneath(&directory, name, max_bytes)
}

/// Descriptor-relative variant of [`read_metadata_file`]: reads beneath an
/// already-held directory descriptor (the evidence route's admitted custody);
/// the directory's pathname is never resolved.
#[cfg(unix)]
pub fn read_metadata_file_at(
    dir: &std::fs::File,
    name: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, TrajectoryReadError> {
    let directory = Directory::at(dir).map_err(|error| TrajectoryReadError::Io(error.kind()))?;
    read_metadata_beneath(&directory, name, max_bytes)
}

/// The shared bounded metadata read beneath a held directory descriptor.
fn read_metadata_beneath(
    directory: &Directory,
    name: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, TrajectoryReadError> {
    let file = directory
        .file(name, false)
        .map_err(|error| TrajectoryReadError::Io(error.kind()))?;
    aiperf_core::fsio::artifact_file::read_open_file_bounded(file, max_bytes).map_err(|error| {
        use aiperf_core::fsio::artifact_file::BoundedReadError;
        match error {
            BoundedReadError::TooLarge { .. } => TrajectoryReadError::MetadataTooLarge,
            BoundedReadError::SizeChanged => {
                TrajectoryReadError::Io(std::io::ErrorKind::InvalidData)
            }
            BoundedReadError::Open(error)
            | BoundedReadError::Metadata(error)
            | BoundedReadError::Read(error) => TrajectoryReadError::Io(error.kind()),
        }
    })
}

/// Decode the log under strict structural rules, returning the records and
/// the exact-bytes SHA-256.
fn read_log(directory: &Directory) -> Result<(Vec<TrajectoryRecord>, String), TrajectoryReadError> {
    let log = match directory.file("trajectory.jsonl", false) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(TrajectoryReadError::MissingLog);
        }
        Err(error) => return Err(TrajectoryReadError::Io(error.kind())),
    };
    if log
        .metadata()
        .map_err(|error| TrajectoryReadError::Io(error.kind()))?
        .len()
        > MAX_TRAJECTORY_LOG_BYTES
    {
        return Err(TrajectoryReadError::LogTooLarge);
    }
    // Per-line read cap: content (≤ MAX_INLINE_RECORD_BYTES) + the newline +
    // one byte to prove an over-long line without buffering it.
    const LINE_CAP: u64 = MAX_INLINE_RECORD_BYTES as u64 + 2;
    let mut reader = io::BufReader::new(log.take(MAX_TRAJECTORY_LOG_BYTES + 1));
    let mut hash = Sha256::new();
    let mut records = Vec::new();
    let mut total = 0_u64;
    loop {
        let mut chunk = Vec::new();
        let read = reader
            .by_ref()
            .take(LINE_CAP)
            .read_until(b'\n', &mut chunk)
            .map_err(|error| TrajectoryReadError::Io(error.kind()))?;
        if read == 0 {
            break;
        }
        total += read as u64;
        if total > MAX_TRAJECTORY_LOG_BYTES {
            return Err(TrajectoryReadError::LogTooLarge);
        }
        let index = records.len() as u64;
        if !chunk.ends_with(b"\n") {
            return Err(if read as u64 == LINE_CAP {
                TrajectoryReadError::RecordTooLarge(index)
            } else {
                TrajectoryReadError::TruncatedFinalRecord
            });
        }
        let line = &chunk[..chunk.len() - 1];
        if line.len() > MAX_INLINE_RECORD_BYTES {
            return Err(TrajectoryReadError::RecordTooLarge(index));
        }
        let record: TrajectoryRecord = serde_json::from_slice(line).map_err(|error| {
            // serde's own message can inline the offending value; report
            // only its class and column so record content never echoes.
            TrajectoryReadError::InvalidRecord(
                index,
                format!("{:?} at column {}", error.classify(), error.column()),
            )
        })?;
        if record.seq != index {
            return Err(TrajectoryReadError::NonDenseSequence {
                line: index,
                seq: record.seq,
            });
        }
        hash.update(&chunk);
        records.push(record);
    }
    match records.first() {
        Some(record) if matches!(record.event, TrajectoryEvent::Started(_)) => {}
        _ => return Err(TrajectoryReadError::MissingHeader),
    }
    Ok((records, format!("{:x}", hash.finalize())))
}

/// Validate against the payload store: every index row's file verifies,
/// every stored reference resolves and verifies, and the store holds no
/// entry the index does not name.
fn read_with_store(
    canonical: &Path,
    records: Vec<TrajectoryRecord>,
    sha256: String,
    redacted: bool,
) -> Result<ReadTrajectory, TrajectoryReadError> {
    let resolver = FileBlobResolver::open(canonical).map_err(|error| {
        match error.kind() {
            // The probe already saw the index; a racing removal or a malformed
            // row both mean the store is not a valid payload store.
            io::ErrorKind::NotFound | io::ErrorKind::InvalidData => {
                TrajectoryReadError::InvalidIndex
            }
            _ => TrajectoryReadError::Io(error.kind()),
        }
    })?;
    // The listing is name-ordered so the reported entry is deterministic;
    // content opens stay descriptor-relative and no-follow inside the resolver.
    let listing = std::fs::read_dir(canonical.join("blobs"))
        .map_err(|error| TrajectoryReadError::Io(error.kind()))?;
    let mut names = Vec::new();
    for entry in listing {
        let entry = entry.map_err(|error| TrajectoryReadError::Io(error.kind()))?;
        let kind = entry
            .file_type()
            .map_err(|error| TrajectoryReadError::Io(error.kind()))?;
        let name = entry.file_name();
        let name = name.into_string().unwrap_or_default();
        names.push((name, kind.is_file()));
    }
    names.sort();
    read_with_store_core(resolver, names, records, sha256, redacted)
}

/// The descriptor-relative store read (the evidence route's custody): the
/// index opens beneath the held descriptor and the store listing is read
/// descriptor-relative too — the trial's pathname is never resolved.
#[cfg(unix)]
fn read_with_store_beneath(
    directory: &Directory,
    records: Vec<TrajectoryRecord>,
    sha256: String,
    redacted: bool,
) -> Result<ReadTrajectory, TrajectoryReadError> {
    let resolver =
        FileBlobResolver::open_at(directory.as_file()).map_err(|error| match error.kind() {
            io::ErrorKind::NotFound | io::ErrorKind::InvalidData => {
                TrajectoryReadError::InvalidIndex
            }
            _ => TrajectoryReadError::Io(error.kind()),
        })?;
    let mut names = directory
        .child("blobs", false)
        .and_then(|blobs| blobs.list())
        .map_err(|error| TrajectoryReadError::Io(error.kind()))?;
    names.sort();
    read_with_store_core(resolver, names, records, sha256, redacted)
}

/// The shared store-read core: `names` is the store's (name, is_file)
/// listing, name-ordered by the caller so the reported entry is
/// deterministic.
fn read_with_store_core(
    resolver: FileBlobResolver,
    names: Vec<(String, bool)>,
    mut records: Vec<TrajectoryRecord>,
    sha256: String,
    redacted: bool,
) -> Result<ReadTrajectory, TrajectoryReadError> {
    // Verify every indexed payload once, up front, so a corrupt store fails
    // before any record is trusted. Iterate in sequence order so the first
    // reported failure is deterministic. Duplicate references then attach
    // from the verified cache without re-reading.
    let mut verified: HashMap<u32, bytes::Bytes> = HashMap::new();
    let mut indexed_digests: BTreeSet<String> = BTreeSet::new();
    let mut payload_bytes = 0_u64;
    let mut entries: Vec<(u32, _)> = resolver.entries().collect();
    entries.sort_by_key(|(blob_seq, _)| *blob_seq);
    for (blob_seq, entry) in entries {
        let reference = BlobRef::Stored {
            blob_seq,
            len: entry.len,
        };
        let payload = resolver
            .resolve(&reference)
            .map_err(|_| TrajectoryReadError::BlobDigestMismatch(blob_seq))?;
        payload_bytes = payload_bytes
            .checked_add(payload.len() as u64)
            .ok_or(TrajectoryReadError::PayloadsTooLarge)?;
        if payload_bytes > MAX_TOTAL_PAYLOAD_BYTES {
            return Err(TrajectoryReadError::PayloadsTooLarge);
        }
        indexed_digests.insert(entry.sha256.clone());
        verified.insert(blob_seq, payload);
    }

    // The store holds exactly the files the index names: a foreign entry —
    // including a subdirectory or symlink wearing a digest's name — is
    // unaccounted bytes in the payload store and fails the read. The listing
    // is name-ordered so the reported entry is deterministic; content opens
    // stay descriptor-relative and no-follow inside the resolver.
    for (name, is_file) in names {
        if !is_file || !indexed_digests.contains(name.as_str()) {
            return Err(TrajectoryReadError::ForeignBlobFile(
                aiperf_core::fsio::text::terminal_safe(&name),
            ));
        }
    }

    // Attach verified payloads to every stored reference; a stored reference
    // the index does not name is a dangling reference and fails closed.
    for record in &mut records {
        for blob in record.blobs_mut() {
            if let BlobRef::Stored { blob_seq, .. } = blob.reference() {
                let payload = verified
                    .get(&blob_seq)
                    .ok_or(TrajectoryReadError::DanglingBlobRef(blob_seq))?;
                *blob = blob
                    .with_payload(payload.clone())
                    .map_err(|_| TrajectoryReadError::BlobDigestMismatch(blob_seq))?;
            }
        }
    }
    Ok(ReadTrajectory {
        records,
        sha256,
        payload_bytes,
        redacted,
        has_store: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::agent::limits::AgentLimits;
    use aiperf_core::model::agent::limits::ChildLimits;
    use aiperf_core::model::agent::limits::TokenLimits;
    use aiperf_core::model::agent::spec::TrajectoryMode;
    use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
    use aiperf_core::model::agent::trajectory::AgentPath;
    use aiperf_core::model::agent::trajectory::Blob;
    use aiperf_core::model::agent::trajectory::ModelCallIndex;
    use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
    use aiperf_core::model::agent::trajectory::StartedEvent;
    use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

    fn test_limits() -> AgentLimits {
        AgentLimits {
            max_parallel_tool_calls: std::num::NonZeroU8::MIN,
            model_calls: NonZeroU32::new(4).expect("nonzero"),
            tool_calls: None,
            max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
            command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
            tokens: TokenLimits {
                uncached_input: None,
                cached_input: None,
                output: None,
                total: None,
            },
            context_tokens: None,
            enable_summarize: false,
            proactive_summarization_threshold: None,
            wall_time_ns: None,
            working_time_ns: None,
            history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
            max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
            consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
            children: ChildLimits {
                max_live: 0,
                max_total: 0,
                max_depth: 0,
            },
        }
    }

    fn started_record() -> TrajectoryRecord {
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 1_000,
            event: TrajectoryEvent::Started(Box::new(StartedEvent {
                program: AgentDefinitionDigest::new("a".repeat(64)).expect("valid digest"),
                limits: test_limits(),
                parent_call: None,
                session_id: "session-1".to_owned(),
            })),
        }
    }

    /// A planned-call record with dense, unique blob sequence numbers: the
    /// appended payloads take 0..N and the sampling payload takes N, matching
    /// the sink's allocation order.
    fn planned_record(at_ns: i64, payloads: Vec<bytes::Bytes>) -> TrajectoryRecord {
        let appended: Vec<Blob> = payloads
            .into_iter()
            .enumerate()
            .map(|(index, payload)| Blob::stored(index as u32, payload))
            .collect();
        let sampling = Blob::stored(appended.len() as u32, bytes::Bytes::from_static(b"{}"));
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns,
            event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(0),
                appended,
                policy_records: Vec::new(),
                tools: None,
                sampling,
                max_output_tokens: Some(16),
            }),
        }
    }

    fn write_with_mode(dir: &Path, mode: TrajectoryMode, extra: Vec<TrajectoryRecord>) {
        // The writer opens an existing directory and creates files create-new
        // inside it, matching how the runner hands it the trial directory.
        std::fs::create_dir(dir).expect("create the attempt directory");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let store = crate::kernel::agent::trajectory::TrajectoryStore::new();
            let sink = store
                .open(dir, mode, Default::default(), None)
                .await
                .expect("open sink");
            sink.submit(started_record()).await.expect("submit started");
            for record in extra {
                sink.submit(record).await.expect("submit record");
            }
            sink.close().await.expect("close");
        });
    }

    #[test]
    fn persistence_redacts_only_writer_copy_and_binds_sanitized_payloads() {
        use aiperf_core::model::agent::tool::ToolTermination;
        use aiperf_core::model::agent::trajectory::PersistenceProvenance;
        use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
        use aiperf_core::model::exchange::redact::SecretValues;
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ToolCallId;
        for mode in [
            TrajectoryMode::Full,
            TrajectoryMode::Summary,
            TrajectoryMode::Off,
        ] {
            let root = tempfile::tempdir().expect("tempdir");
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("runtime");
            let original = planned_record(
                2_000,
                vec![
                    bytes::Bytes::from_static(
                        br#"{"role":"user","content":"before-secret-after"}"#,
                    ),
                    bytes::Bytes::from_static(
                        br#"{"role":"user","content":"before-secret-after"}"#,
                    ),
                    bytes::Bytes::from_static(br#"{"role":"user","content":"public"}"#),
                ],
            );
            let output = TrajectoryRecord {
                persistence: None,
                seq: 0,
                path: AgentPath::root(),
                at_ns: 3_000,
                event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                    call_id: ToolCallId::new("tool-1").expect("valid call id"),
                    termination: ToolTermination::Exited { code: 0 },
                    output: Blob::stored(4, bytes::Bytes::from_static(b"\xffsecret\x00")),
                    raw_output_bytes: 8,
                    duration_ns: 0,
                }),
            };
            let mut live = original.clone();
            let seal = runtime.block_on(async {
                let store = crate::kernel::agent::trajectory::TrajectoryStore::new();
                let sink = store
                    .open(
                        root.path(),
                        mode,
                        SecretValues::new(["secret".to_owned()]),
                        None,
                    )
                    .await
                    .expect("open");
                sink.submit(started_record()).await.expect("header");
                {
                    let mut reservation = sink.reserve().expect("reserve");
                    reservation.send(&mut live).expect("send");
                }
                sink.submit(output).await.expect("submit opaque output");
                sink.close().await.expect("close")
            });
            let mut expected = original.clone();
            expected.seq = 1;
            assert_eq!(
                live, expected,
                "the reservation's live record stays original"
            );
            if mode == TrajectoryMode::Off {
                assert!(!root.path().join("trajectory.jsonl").exists());
                continue;
            }
            let read = read_trajectory(root.path()).expect("sanitized store reads");
            assert_eq!(read.sha256, seal.sha256);
            assert!(read.has_persistence_redaction());
            assert!(!read.redacted, "selective redaction is not blanket elision");
            assert_eq!(read.records[0].persistence, None);
            assert_eq!(
                read.records[1].persistence,
                Some(PersistenceProvenance::EnvSourcedRedacted)
            );
            assert_eq!(
                read.records[2].persistence,
                Some(PersistenceProvenance::EnvSourcedRedacted)
            );
            if mode == TrajectoryMode::Full {
                let blobs = read.records[1].blobs();
                let private: ChatMessage =
                    serde_json::from_slice(blobs[0].payload().unwrap()).expect("private message");
                let public: ChatMessage =
                    serde_json::from_slice(blobs[2].payload().unwrap()).expect("public message");
                assert_eq!(
                    private.content.as_deref(),
                    Some("before-[REDACTED:env-sourced]-after")
                );
                assert_eq!(public.content.as_deref(), Some("public"));
                assert_eq!(
                    read.records[2].blobs()[0].payload().unwrap().as_ref(),
                    b"\xff[REDACTED:env-sourced]\x00"
                );
                for entry in std::fs::read_dir(root.path().join("blobs")).expect("blobs") {
                    let payload = std::fs::read(entry.expect("entry").path()).expect("payload");
                    assert!(!payload.windows(6).any(|window| window == b"secret"));
                }
                assert_eq!(
                    std::fs::read_dir(root.path().join("blobs"))
                        .unwrap()
                        .count(),
                    4,
                    "sanitized duplicates deduplicate"
                );
            }
        }
    }

    #[test]
    fn persistence_provenance_is_strict_and_absent_without_matches() {
        let record = started_record();
        let mut value = serde_json::to_value(&record).expect("record");
        assert!(value.get("persistence").is_none());
        for invalid in [
            serde_json::Value::Null,
            serde_json::json!("unknown"),
            serde_json::json!({"env_sourced_redacted": true}),
        ] {
            value["persistence"] = invalid;
            assert!(serde_json::from_value::<TrajectoryRecord>(value.clone()).is_err());
        }
        value["persistence"] = serde_json::json!("env_sourced_redacted");
        assert!(serde_json::from_value::<TrajectoryRecord>(value).is_ok());
    }

    #[test]
    fn full_round_trip_verifies_and_attaches_payloads() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        let planned = planned_record(2_000, vec![bytes::Bytes::from_static(b"payload-bytes")]);
        write_with_mode(&attempt, TrajectoryMode::Full, vec![planned]);
        let read = read_trajectory(&attempt).expect("valid trajectory reads");
        assert_eq!(read.records.len(), 2);
        assert!(read.has_store);
        assert!(!read.redacted);
        let TrajectoryEvent::ModelCallPlanned(planned) = &read.records[1].event else {
            panic!("second record is the planned call");
        };
        assert_eq!(
            planned.appended[0].payload().map(bytes::Bytes::as_ref),
            Some(b"payload-bytes".as_slice())
        );
        assert_eq!(
            planned.sampling.payload().map(bytes::Bytes::as_ref),
            Some(b"{}".as_slice())
        );
    }

    #[test]
    fn rejects_non_dense_sequence() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Full, Vec::new());
        let log = attempt.join("trajectory.jsonl");
        let first = std::fs::read_to_string(&log).expect("read log");
        let mut second: serde_json::Value =
            serde_json::from_str(first.trim_end()).expect("parse the started record");
        second["seq"] = serde_json::json!(7);
        let mut out = first;
        out.push_str(&serde_json::to_string(&second).expect("serialize"));
        out.push('\n');
        std::fs::write(&log, out).expect("write tampered log");
        let error = read_trajectory(&attempt).expect_err("non-dense sequence fails");
        assert_eq!(
            error,
            TrajectoryReadError::NonDenseSequence { line: 1, seq: 7 }
        );
    }

    #[test]
    fn rejects_a_blob_digest_mismatch() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        let planned = planned_record(2_000, vec![bytes::Bytes::from_static(b"original")]);
        write_with_mode(&attempt, TrajectoryMode::Full, vec![planned]);
        // Flip one byte in the payload file without touching the index.
        let file = std::fs::read_dir(attempt.join("blobs"))
            .expect("list blobs")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .find(|path| std::fs::read(path).ok().as_deref() == Some(b"original"))
            .expect("the payload file exists");
        std::fs::write(&file, b"ORIGINAL").expect("tamper payload");
        let error = read_trajectory(&attempt).expect_err("digest mismatch fails");
        assert_eq!(error, TrajectoryReadError::BlobDigestMismatch(0));
    }

    #[test]
    fn rejects_a_foreign_blob_file() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Full, Vec::new());
        std::fs::write(attempt.join("blobs").join("deadbeef"), b"x").expect("plant foreign");
        let error = read_trajectory(&attempt).expect_err("foreign file fails");
        assert_eq!(
            error,
            TrajectoryReadError::ForeignBlobFile("deadbeef".to_owned())
        );
    }

    #[test]
    fn rejects_a_dangling_stored_reference() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Full, Vec::new());
        // Append a record referencing a blob the index never names.
        let log = attempt.join("trajectory.jsonl");
        let record: serde_json::Value = serde_json::json!({
            "seq": 1,
            "path": [],
            "at_ns": 2000,
            "event": {"model_call_planned": {"call": 0, "appended": [{"stored": {"blob_seq": 41, "len": 3}}], "sampling": {"stored": {"blob_seq": 42, "len": 2}}, "max_output_tokens": 16}}
        });
        let mut out = std::fs::read_to_string(&log).expect("read log");
        out.push_str(&serde_json::to_string(&record).expect("serialize"));
        out.push('\n');
        std::fs::write(&log, out).expect("write log");
        drop(record);
        let error = read_trajectory(&attempt).expect_err("dangling reference fails");
        assert_eq!(error, TrajectoryReadError::DanglingBlobRef(41));
    }

    #[test]
    fn rejects_a_truncated_final_record() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Full, Vec::new());
        let log = attempt.join("trajectory.jsonl");
        let bytes = std::fs::read(&log).expect("read log");
        std::fs::write(&log, &bytes[..bytes.len() - 1]).expect("truncate newline");
        let error = read_trajectory(&attempt).expect_err("truncated log fails");
        assert_eq!(error, TrajectoryReadError::TruncatedFinalRecord);
    }

    #[test]
    fn rejects_a_missing_header() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        std::fs::create_dir(&attempt).expect("mkdir");
        std::fs::write(
            attempt.join("trajectory.jsonl"),
            "{\"seq\":0,\"path\":[],\"at_ns\":1,\"event\":{\"waited\":{\"kind\":\"queue\",\"ns\":1}}}\n",
        )
        .expect("write headerless log");
        let error = read_trajectory(&attempt).expect_err("missing header fails");
        assert_eq!(error, TrajectoryReadError::MissingHeader);
    }

    #[test]
    fn summary_layout_reads_with_detached_payloads() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        let planned = planned_record(2_000, vec![bytes::Bytes::from_static(b"payload")]);
        write_with_mode(&attempt, TrajectoryMode::Summary, vec![planned]);
        let read = read_trajectory(&attempt).expect("summary layout reads");
        assert!(!read.has_store);
        assert!(!read.redacted);
        assert_eq!(
            read.payload_status(&BlobRef::Stored {
                blob_seq: 0,
                len: 7
            }),
            PayloadStatus::NotRetained
        );
        let TrajectoryEvent::ModelCallPlanned(planned) = &read.records[1].event else {
            panic!("second record is the planned call");
        };
        assert!(planned.appended[0].payload().is_none());
    }

    #[test]
    fn selective_catalog_elision_preserves_verified_public_payloads() {
        use aiperf_core::model::exchange::redact::SecretValues;

        for mode in [TrajectoryMode::Full, TrajectoryMode::Summary] {
            let root = tempfile::tempdir().expect("tempdir");
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("runtime");
            let mut record = planned_record(
                2_000,
                vec![bytes::Bytes::from_static(
                    br#"{"role":"user","content":"public"}"#,
                )],
            );
            let TrajectoryEvent::ModelCallPlanned(planned) = &mut record.event else {
                panic!("planned call");
            };
            planned.tools = Some(Blob::stored(1, bytes::Bytes::from_static(
                br#"[{"type":"function","function":{"name":"secret","parameters":{"type":"object"}}}]"#,
            )));
            planned.sampling = Blob::stored(2, bytes::Bytes::from_static(b"{}"));
            let original = record.clone();
            let seal = runtime.block_on(async {
                let store = crate::kernel::agent::trajectory::TrajectoryStore::new();
                let sink = store
                    .open(
                        root.path(),
                        mode,
                        SecretValues::new(["secret".to_owned()]),
                        None,
                    )
                    .await
                    .expect("open");
                sink.submit(started_record()).await.expect("header");
                {
                    let mut reservation = sink.reserve().expect("reserve");
                    reservation.send(&mut record).expect("send");
                }
                sink.close().await.expect("close")
            });
            let mut expected = original;
            expected.seq = 1;
            assert_eq!(record, expected, "live catalog remains unchanged");
            let read = read_trajectory(root.path()).expect("selective store reads");
            assert_eq!(read.sha256, seal.sha256);
            assert!(read.has_persistence_redaction());
            assert!(!read.redacted, "selective elision remains Sensitive");
            let blobs = read.records[1].blobs();
            assert_eq!(
                read.payload_status(&blobs[1].reference()),
                PayloadStatus::Elided
            );
            assert!(blobs[1].payload().is_none());
            if mode == TrajectoryMode::Full {
                assert_eq!(
                    read.payload_status(&blobs[0].reference()),
                    PayloadStatus::Resolved
                );
                assert_eq!(
                    blobs[0].payload().unwrap().as_ref(),
                    br#"{"role":"user","content":"public"}"#
                );
                assert_eq!(blobs[2].payload().unwrap().as_ref(), b"{}");
                for entry in std::fs::read_dir(root.path().join("blobs")).expect("blobs") {
                    let payload = std::fs::read(entry.expect("entry").path()).expect("payload");
                    assert!(!payload.windows(6).any(|window| window == b"secret"));
                }
            } else {
                assert_eq!(
                    read.payload_status(&blobs[0].reference()),
                    PayloadStatus::NotRetained
                );
            }
        }
    }

    #[test]
    fn a_marker_on_another_record_does_not_explain_mixed_elision() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        let mut record = planned_record(2_000, vec![bytes::Bytes::from_static(b"public")]);
        let TrajectoryEvent::ModelCallPlanned(planned) = &mut record.event else {
            panic!("planned call");
        };
        planned.tools = Some(Blob::elided(7));
        write_with_mode(&attempt, TrajectoryMode::Summary, vec![record]);
        let path = attempt.join("trajectory.jsonl");
        let raw = std::fs::read_to_string(&path).expect("read log");
        let mut records: Vec<TrajectoryRecord> = raw
            .lines()
            .map(|line| serde_json::from_str(line).expect("record"))
            .collect();
        records[0].persistence = Some(PersistenceProvenance::EnvSourcedRedacted);
        let log = records
            .iter()
            .map(|record| serde_json::to_string(record).unwrap() + "\n")
            .collect::<String>();
        std::fs::write(path, log).expect("write unrelated marker");
        assert_eq!(
            read_trajectory(&attempt).unwrap_err(),
            TrajectoryReadError::MixedRedactionState
        );
    }

    #[test]
    fn selective_elision_does_not_bypass_stored_payload_integrity() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        let mut record = planned_record(2_000, vec![bytes::Bytes::from_static(b"public")]);
        record.persistence = Some(PersistenceProvenance::EnvSourcedRedacted);
        let TrajectoryEvent::ModelCallPlanned(planned) = &mut record.event else {
            panic!("planned call");
        };
        planned.tools = Some(Blob::elided(7));
        write_with_mode(&attempt, TrajectoryMode::Full, vec![record]);
        assert!(
            !read_trajectory(&attempt)
                .expect("marked mix reads")
                .redacted
        );
        let file = std::fs::read_dir(attempt.join("blobs"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        std::fs::write(file, b"tampered").expect("tamper payload");
        assert!(matches!(
            read_trajectory(&attempt),
            Err(TrajectoryReadError::BlobDigestMismatch(_))
        ));
    }

    #[test]
    fn marked_blanket_elision_is_not_labelled_producer_redacted() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        let mut record = planned_record(2_000, vec![bytes::Bytes::from_static(b"private")]);
        record.persistence = Some(PersistenceProvenance::EnvSourcedRedacted);
        for blob in record.blobs_mut() {
            *blob = Blob::elided(7);
        }
        write_with_mode(&attempt, TrajectoryMode::Summary, vec![record]);
        let read = read_trajectory(&attempt).expect("marked elision reads");
        assert!(read.has_persistence_redaction());
        assert!(!read.redacted);
    }

    #[test]
    fn a_header_without_payloads_is_not_labelled_redacted() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Summary, Vec::new());
        assert!(!read_trajectory(&attempt).expect("header reads").redacted);
    }

    #[test]
    fn rejects_a_mixed_redaction_state() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        std::fs::create_dir(&attempt).expect("mkdir");
        let started = serde_json::to_string(&started_record()).expect("serialize started");
        // One stored reference and one elided reference in the same log: no
        // honest sensitivity label exists, so the read must fail.
        let mixed = serde_json::json!({
            "seq": 1,
            "path": [],
            "at_ns": 2000,
            "event": {"model_call_planned": {"call": 0, "appended": [{"stored": {"blob_seq": 0, "len": 3}}], "sampling": {"elided": {"len": 2}}, "max_output_tokens": 16}}
        });
        let mut log = started;
        log.push('\n');
        log.push_str(&serde_json::to_string(&mixed).expect("serialize"));
        log.push('\n');
        std::fs::write(attempt.join("trajectory.jsonl"), log).expect("write log");
        let error = read_trajectory(&attempt).expect_err("a mixed log fails closed");
        assert_eq!(error, TrajectoryReadError::MixedRedactionState);
    }

    #[test]
    fn rejects_an_oversized_record_without_buffering_it() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Full, Vec::new());
        let log = attempt.join("trajectory.jsonl");
        let mut out = std::fs::read_to_string(&log).expect("read log");
        out.push_str(&"a".repeat(MAX_INLINE_RECORD_BYTES + 64));
        out.push('\n');
        std::fs::write(&log, out).expect("write oversized log");
        let error = read_trajectory(&attempt).expect_err("oversized record fails");
        assert_eq!(error, TrajectoryReadError::RecordTooLarge(1));
    }

    #[test]
    fn rejects_a_blob_store_without_its_index() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Full, Vec::new());
        std::fs::remove_file(attempt.join("blobs.idx")).expect("remove index");
        let error = read_trajectory(&attempt).expect_err("store without index fails");
        assert_eq!(error, TrajectoryReadError::BlobStoreWithoutIndex);
    }

    #[test]
    fn rejects_a_malformed_index() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Full, Vec::new());
        std::fs::write(attempt.join("blobs.idx"), "not an index row\n").expect("corrupt index");
        let error = read_trajectory(&attempt).expect_err("malformed index fails");
        assert_eq!(error, TrajectoryReadError::InvalidIndex);
    }

    #[test]
    fn rejects_a_blob_store_subdirectory_named_like_a_digest() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_with_mode(&attempt, TrajectoryMode::Full, Vec::new());
        std::fs::create_dir(attempt.join("blobs").join("deadbeef")).expect("plant directory");
        let error = read_trajectory(&attempt).expect_err("a non-file entry fails");
        assert_eq!(
            error,
            TrajectoryReadError::ForeignBlobFile("deadbeef".to_owned())
        );
    }

    #[test]
    fn metadata_reads_are_bounded_and_no_follow() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        std::fs::create_dir(&attempt).expect("mkdir");
        std::fs::write(attempt.join("trial.json"), "{\"ok\":true}").expect("write metadata");
        let data = read_metadata_file(
            &attempt.canonicalize().expect("canonical"),
            "trial.json",
            64,
        )
        .expect("metadata reads");
        assert_eq!(data, b"{\"ok\":true}");
        let error =
            read_metadata_file(&attempt.canonicalize().expect("canonical"), "trial.json", 4)
                .expect_err("the bound fires");
        assert_eq!(error, TrajectoryReadError::MetadataTooLarge);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("trial.json", attempt.join("linked.json")).expect("symlink");
            let error = read_metadata_file(
                &attempt.canonicalize().expect("canonical"),
                "linked.json",
                64,
            )
            .expect_err("a symlinked metadata name is refused");
            assert!(matches!(error, TrajectoryReadError::Io(_)));
        }
        let error = read_metadata_file(
            &attempt.canonicalize().expect("canonical"),
            "absent.json",
            64,
        )
        .expect_err("absent metadata errors");
        assert_eq!(error, TrajectoryReadError::Io(io::ErrorKind::NotFound));
    }

    #[test]
    fn elided_references_mark_the_directory_redacted() {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        std::fs::create_dir(&attempt).expect("mkdir");
        let started = serde_json::to_string(&started_record()).expect("serialize started");
        let elided = serde_json::json!({
            "seq": 1,
            "path": [],
            "at_ns": 2000,
            "event": {"model_call_planned": {"call": 0, "appended": [{"elided": {"len": 7}}], "sampling": {"elided": {"len": 2}}, "max_output_tokens": 16}}
        });
        let mut log = started;
        log.push('\n');
        log.push_str(&serde_json::to_string(&elided).expect("serialize"));
        log.push('\n');
        std::fs::write(attempt.join("trajectory.jsonl"), log).expect("write log");
        let read = read_trajectory(&attempt).expect("elided trajectory reads");
        assert!(read.redacted);
        assert!(!read.has_store);
        assert_eq!(
            read.payload_status(&BlobRef::Elided { len: 7 }),
            PayloadStatus::Elided
        );
    }
}
