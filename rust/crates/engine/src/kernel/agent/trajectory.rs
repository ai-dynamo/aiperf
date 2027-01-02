// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unbounded worker-to-writer persistence. Hashes, file writes and fsync happen
//! only on the worker's dedicated OS writer thread; close waits for its ack.

#[cfg(all(test, unix))]
#[path = "trajectory/single_blob_tests.rs"]
mod single_blob_tests;

use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::MAX_BLOB_PAYLOAD_BYTES;
use aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES;
use aiperf_core::model::agent::trajectory::PersistenceProvenance;
use aiperf_core::model::agent::trajectory::TrajectoryError;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::TrajectoryRef;
use aiperf_core::model::agent::trajectory::metadata::TrajectoryMetadata;
use aiperf_core::model::agent::trajectory::metadata::TrajectoryMetadataEvent;
use aiperf_core::model::exchange::redact::SecretValues;
use aiperf_core::model::exchange::redact::{PersistenceDisposition, PersistenceSecrets};
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_results::agent::redact::TrajectoryRedactor;
use aiperf_workloads::agent::trajectory::{
    BlobIndexEntry, ChannelTrajectorySink, Command, OutputDirectory, TrajectoryMetadataConsumer,
    TrajectorySink, error_from_code, trajectory_command_lane,
};
use aiperf_workloads::agent::trajectory_fs::Directory;
use bytes::Bytes;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
#[cfg(test)]
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::rc::Rc;
use std::sync::{
    Arc,
    atomic::{AtomicI32, Ordering},
};
use std::thread::{self, ThreadId};
use tokio::sync::{mpsc, oneshot};

struct MetadataProjection {
    consumer: Option<Box<dyn TrajectoryMetadataConsumer>>,
    pending_tool_calls: HashMap<(AgentPath, ToolCallId), u64>,
    is_active: bool,
}

impl MetadataProjection {
    fn new(consumer: Box<dyn TrajectoryMetadataConsumer>) -> Self {
        Self {
            consumer: Some(consumer),
            pending_tool_calls: HashMap::new(),
            is_active: true,
        }
    }

    fn observe(&mut self, record: &TrajectoryRecord) {
        if !self.is_active {
            return;
        }
        let event = match &record.event {
            TrajectoryEvent::Started(_) => TrajectoryMetadataEvent::Started,
            TrajectoryEvent::ModelCallPlanned(event) => {
                TrajectoryMetadataEvent::ModelCallPlanned(event.call)
            }
            TrajectoryEvent::ModelCallFirstToken(event) => {
                TrajectoryMetadataEvent::ModelCallFirstToken(event.call)
            }
            TrajectoryEvent::ModelCallCompleted(event) => {
                TrajectoryMetadataEvent::ModelCallCompleted {
                    call: event.call,
                    usage: event.usage,
                }
            }
            TrajectoryEvent::ModelCallFailed(event) => {
                TrajectoryMetadataEvent::ModelCallFailed(event.clone())
            }
            TrajectoryEvent::FormatError(event) => TrajectoryMetadataEvent::FormatError {
                call: event.call,
                kind: event.kind,
                usage: event.usage,
            },
            TrajectoryEvent::BudgetRefused(_) => TrajectoryMetadataEvent::BudgetRefused,
            TrajectoryEvent::ContextCompaction(event) => {
                TrajectoryMetadataEvent::ContextCompaction {
                    call: event.call,
                    trigger: event.trigger,
                    tier: event.tier,
                    usage: event.usage,
                }
            }
            TrajectoryEvent::ToolCallPlanned(event) => {
                self.pending_tool_calls
                    .insert((record.path.clone(), event.call_id.clone()), record.seq);
                TrajectoryMetadataEvent::ToolCallPlanned
            }
            TrajectoryEvent::ToolCallCompleted(event) => {
                TrajectoryMetadataEvent::ToolCallCompleted {
                    planned_seq: self
                        .pending_tool_calls
                        .remove(&(record.path.clone(), event.call_id.clone())),
                    termination: event.termination,
                    duration_ns: event.duration_ns,
                }
            }
            TrajectoryEvent::Waited(event) => TrajectoryMetadataEvent::Waited(event.clone()),
            TrajectoryEvent::ChildStarted(event) => {
                TrajectoryMetadataEvent::ChildStarted(event.child.clone())
            }
            TrajectoryEvent::ChildStopped(event) => {
                TrajectoryMetadataEvent::ChildStopped(event.clone())
            }
            TrajectoryEvent::Stopped(event) => {
                self.pending_tool_calls
                    .retain(|(path, _), _| path != &record.path);
                TrajectoryMetadataEvent::Stopped(event.clone())
            }
        };
        let metadata = TrajectoryMetadata {
            seq: record.seq,
            path: record.path.clone(),
            at_ns: record.at_ns,
            event,
        };
        let Some(mut consumer) = self.consumer.take() else {
            self.is_active = false;
            self.pending_tool_calls.clear();
            return;
        };
        match catch_unwind(AssertUnwindSafe(|| {
            let flow = consumer.observe(metadata);
            (consumer, flow)
        })) {
            Ok((consumer, flow)) => {
                self.consumer = Some(consumer);
                self.is_active = flow.is_continue();
            }
            Err(_) => self.is_active = false,
        }
        if !self.is_active {
            self.pending_tool_calls.clear();
        }
    }

    fn finish(self, result: Result<TrajectoryRef, TrajectoryError>) {
        if let Some(consumer) = self.consumer {
            // A projection cannot replace the trajectory's actual close result.
            let _ = catch_unwind(AssertUnwindSafe(|| consumer.finish(result)));
        }
    }
}

/// Cancellation custody for an `Open` the writer may already have honored: until
/// `accept`, dropping this queues a `Release` so a cancelled open future cannot
/// leak writer-side trial state. The queue is unbounded, so the release is
/// always accepted while the writer lives.
struct PendingTrajectoryOpen<'a> {
    id: u64,
    release_to: Option<&'a mpsc::UnboundedSender<Command>>,
}

impl PendingTrajectoryOpen<'_> {
    fn accept(mut self) {
        self.release_to = None;
    }
}

impl Drop for PendingTrajectoryOpen<'_> {
    fn drop(&mut self) {
        if let Some(sender) = self.release_to.take() {
            let _ = sender.send(Command::Release { id: self.id });
        }
    }
}

/// Per-worker factory. Create one per measurement worker, not one per process.
/// Dropping the last sender lets the writer finish queued work and terminate;
/// the runner never joins a thread or performs synchronous file operations.
pub struct TrajectoryStore {
    backend: TrajectoryStoreBackend,
    next_attempt: Cell<u64>,
    persistence_secrets: Option<PersistenceSecrets>,
}

enum TrajectoryStoreBackend {
    Writer(mpsc::UnboundedSender<Command>),
    #[cfg(feature = "test-util")]
    MemoryOff,
}
impl Default for TrajectoryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TrajectoryStore {
    /// Start the dedicated writer with an unbounded command queue: a bounded
    /// queue would stall measured sessions behind disk I/O and distort timing.
    pub fn new() -> Self {
        Self::start(None)
    }
    /// Writer-side ENOSPC injection after this many payload/record/index bytes.
    /// This test seam uses the production hash, write, latch and ack paths.
    pub fn with_write_limit(bytes: u64) -> Self {
        Self::start(Some(bytes))
    }
    fn start(write_budget: Option<u64>) -> Self {
        let (sender, receiver) = trajectory_command_lane();
        thread::spawn(move || TrajectoryWriter::new(write_budget).run(receiver));
        Self {
            backend: TrajectoryStoreBackend::Writer(sender),
            next_attempt: Cell::new(0),
            persistence_secrets: None,
        }
    }

    /// Create deterministic fixture sinks without writer threads or filesystem effects.
    ///
    /// Only trajectory-off sessions without persistence metadata are accepted;
    /// this store makes no persistence, redaction or writer-acknowledgment claim.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn in_memory_off() -> Self {
        Self {
            backend: TrajectoryStoreBackend::MemoryOff,
            next_attempt: Cell::new(0),
            persistence_secrets: None,
        }
    }

    /// Bind a trial-local persistence scope, never the live model client.
    /// Writers snapshot it after observation cuts have registered their fragments.
    #[must_use]
    pub fn with_persistence_secrets(mut self, secrets: PersistenceSecrets) -> Self {
        self.persistence_secrets = Some(secrets);
        self
    }

    /// The bound trial-local persistence scope, when one was bound. The
    /// producer (session runner) registers its actual record/session/call
    /// identities into this shared handle; the writer only reads it.
    pub fn persistence_scope(&self) -> Option<PersistenceSecrets> {
        self.persistence_secrets.clone()
    }

    /// Open create-new files under an existing absolute no-follow directory.
    /// The path is resolved by the writer, never by the measurement worker.
    pub async fn open(
        &self,
        path: &Path,
        mode: TrajectoryMode,
        secrets: SecretValues,
        metadata: Option<Box<dyn TrajectoryMetadataConsumer>>,
    ) -> Result<Rc<TrajectorySink>, TrajectoryError> {
        self.open_in(
            OutputDirectory::Path(path.to_owned()),
            mode,
            secrets,
            metadata,
        )
        .await
    }

    /// Open create-new files beneath original held directory custody, without
    /// resolving its pathname. The writer retains its own cloned descriptor.
    pub async fn open_at(
        &self,
        directory: &File,
        mode: TrajectoryMode,
        secrets: SecretValues,
        metadata: Option<Box<dyn TrajectoryMetadataConsumer>>,
    ) -> Result<Rc<TrajectorySink>, TrajectoryError> {
        let custody = directory
            .try_clone()
            .map_err(|error| TrajectoryError::Io(error.kind()))?;
        self.open_in(OutputDirectory::Held(custody), mode, secrets, metadata)
            .await
    }

    async fn open_in(
        &self,
        directory: OutputDirectory,
        mode: TrajectoryMode,
        secrets: SecretValues,
        metadata: Option<Box<dyn TrajectoryMetadataConsumer>>,
    ) -> Result<Rc<TrajectorySink>, TrajectoryError> {
        #[cfg(not(feature = "test-util"))]
        let TrajectoryStoreBackend::Writer(sender) = &self.backend;
        #[cfg(feature = "test-util")]
        let sender = match &self.backend {
            TrajectoryStoreBackend::Writer(sender) => sender,
            #[cfg(feature = "test-util")]
            TrajectoryStoreBackend::MemoryOff => {
                assert_eq!(
                    mode,
                    TrajectoryMode::Off,
                    "fixture store requires trajectory off"
                );
                assert!(metadata.is_none(), "fixture store cannot project metadata");
                assert!(
                    self.persistence_secrets.is_none(),
                    "fixture store cannot exercise persistence redaction"
                );
                return Ok(TrajectorySink::memory());
            }
        };
        let id = self.next_attempt.get();
        self.next_attempt
            .set(id.checked_add(1).ok_or(TrajectoryError::Closed)?);
        let error = Arc::new(AtomicI32::new(0));
        let (ack, receive) = oneshot::channel();
        // Take cancellation custody before publishing Open. A successful ack
        // does not prove this future resumed and constructed the sink's owner.
        let pending = PendingTrajectoryOpen {
            id,
            release_to: Some(sender),
        };
        sender
            .send(Command::Open {
                id,
                directory,
                mode,
                secrets,
                persistence_secrets: self.persistence_secrets.clone(),
                metadata,
                error: error.clone(),
                ack,
            })
            .map_err(|_| TrajectoryError::Closed)?;
        receive.await.map_err(|_| TrajectoryError::Closed)??;
        let sink = Rc::new(TrajectorySink::Channel(ChannelTrajectorySink::new(
            sender.clone(),
            id,
            error,
        )));
        pending.accept();
        Ok(sink)
    }
}

/// The OS-thread writer. Its hashing and I/O paths assert thread ownership in
/// debug builds; tests exercise the same paths, not an alternative fake writer.
pub(crate) struct TrajectoryWriter {
    owner: ThreadId,
    trials: HashMap<u64, Attempt>,
    write_budget: Option<u64>,
}
impl TrajectoryWriter {
    fn new(write_budget: Option<u64>) -> Self {
        Self {
            owner: thread::current().id(),
            trials: HashMap::new(),
            write_budget,
        }
    }
    fn assert_writer(&self) {
        debug_assert_eq!(
            thread::current().id(),
            self.owner,
            "trajectory I/O/hash on non-writer thread"
        );
    }
    fn run(mut self, mut receiver: mpsc::UnboundedReceiver<Command>) {
        while let Some(command) = receiver.blocking_recv() {
            self.handle(command);
        }
    }

    fn handle(&mut self, command: Command) {
        self.assert_writer();
        match command {
            Command::Open {
                id,
                directory,
                mode,
                secrets,
                persistence_secrets,
                metadata,
                error,
                ack,
            } => {
                let opened = Attempt::open(
                    &directory,
                    mode,
                    secrets,
                    persistence_secrets,
                    error,
                    self.owner,
                );
                let result = match opened {
                    Ok(mut attempt) => {
                        attempt.metadata = metadata.map(MetadataProjection::new);
                        self.trials.insert(id, attempt);
                        Ok(())
                    }
                    Err(e) => Err(TrajectoryError::Io(e.kind())),
                };
                if ack.send(result).is_err() {
                    self.trials.remove(&id);
                }
            }
            Command::Record {
                id,
                record,
                disposition,
            } => {
                if let Some(attempt) = self.trials.get_mut(&id)
                    && attempt.error.load(Ordering::Acquire) == 0
                {
                    match attempt.append(&record, disposition, &mut self.write_budget) {
                        Ok(()) => {
                            if let Some(metadata) = &mut attempt.metadata {
                                metadata.observe(&record);
                            }
                        }
                        Err(error) => store_error(&attempt.error, &error),
                    }
                }
            }
            Command::Close { id, ack } => {
                let result = self
                    .trials
                    .remove(&id)
                    .ok_or(TrajectoryError::Closed)
                    .and_then(|mut attempt| {
                        let metadata = attempt.metadata.take();
                        let result = attempt.close();
                        if let Some(metadata) = metadata {
                            metadata.finish(result.clone());
                        }
                        result
                    });
                let _ = ack.send(result);
            }
            Command::Release { id } => {
                self.trials.remove(&id);
            }
        }
    }
}

/// Seals one payload as a fresh single-blob store under the absolute
/// directory `dir` — `blobs/<sha256>` plus a one-row `blobs.idx` in the same
/// contractual format the trajectory writer produces — and returns its
/// [`BlobRef::Stored`] reference (`blob_seq` 0). [`aiperf_workloads::agent::blobs::FileBlobResolver`]
/// opened on `dir` resolves it with the usual length and digest checks.
///
/// Eval seals a trial's verifier report this way after the trajectory
/// has closed, so the report is addressable without reopening the closed
/// trajectory store. Every open is descriptor-relative and no-follow; the
/// store must not already exist (`blobs/` and `blobs.idx` are create-new),
/// and both files and both directories are fsynced before return.
///
/// # Errors
///
/// Any I/O failure, an existing store, or a relative `dir`.
pub fn seal_single_blob_store(dir: &Path, payload: &[u8]) -> io::Result<BlobRef> {
    seal_into(Directory::open(dir)?, payload)
}

/// Seals one payload as a fresh single-blob store beneath held directory
/// custody — the descriptor-relative form of [`seal_single_blob_store`]:
/// the directory's pathname is never reopened. The layout, integrity and
/// fsync contract are identical.
///
/// # Errors
///
/// Any I/O failure or an existing store.
#[cfg(unix)]
pub fn seal_single_blob_store_at(directory: &std::fs::File, payload: &[u8]) -> io::Result<BlobRef> {
    seal_into(Directory::at(directory)?, payload)
}

/// Verifies one original single-report store beneath held directory custody.
/// `expected_report_sha256` identifies the exact bytes selected by its real
/// publisher, not a reward-file digest. Canonical reserialization can establish
/// typed correspondence only: this check grants no grading, journal, closure,
/// provenance or live-resource authority. The caller checks those independently.
///
/// Payload bytes are hashed with fixed buffers and no report-size cap. Named
/// index/blob/directory correspondence and bytes are rechecked before return;
/// this detects substitution, not atomic exclusion of later same-UID mutation.
///
/// # Errors
///
/// I/O failure, a non-single-store reference/index, redirected entries, changed
/// original bytes, or a report length/digest mismatch. No entries are written.
#[cfg(unix)]
pub fn verify_single_blob_store_at(
    directory: &File,
    reference: &BlobRef,
    expected_report_sha256: &str,
) -> io::Result<()> {
    verify_single_blob_store_with(directory, reference, expected_report_sha256, || Ok(()))
}

#[cfg(unix)]
fn verify_single_blob_store_with(
    directory: &File,
    reference: &BlobRef,
    expected_report_sha256: &str,
    before_ack: impl FnOnce() -> io::Result<()>,
) -> io::Result<()> {
    let directory = Directory::at(directory)?;
    let index = directory.file("blobs.idx", false)?;
    let index_length = index.metadata()?.len();
    let entry = aiperf_workloads::agent::blobs::read_single_blob_index(&index)?;
    let BlobRef::Stored { blob_seq: 0, len } = reference else {
        return Err(io::ErrorKind::InvalidData.into());
    };
    if entry.blob_seq != 0 || entry.len != *len || entry.sha256 != expected_report_sha256 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let index_sha256 = held_file_sha256(&index, index_length)?;
    same_single_store_index(
        &entry,
        &aiperf_workloads::agent::blobs::read_single_blob_index(&index)?,
    )?;
    let blobs = directory.child("blobs", false)?;
    let blob = blobs.file(&entry.sha256, false)?;
    directory.verify_file_entry("blobs.idx", &index)?;
    directory.verify_child_entry("blobs", &blobs)?;
    blobs.verify_file_entry(&entry.sha256, &blob)?;
    if held_file_sha256(&blob, *len)? != expected_report_sha256 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    before_ack()?;
    directory.verify_file_entry("blobs.idx", &index)?;
    directory.verify_child_entry("blobs", &blobs)?;
    blobs.verify_file_entry(&entry.sha256, &blob)?;
    if held_file_sha256(&index, index_length)? != index_sha256
        || held_file_sha256(&blob, *len)? != expected_report_sha256
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    same_single_store_index(
        &entry,
        &aiperf_workloads::agent::blobs::read_single_blob_index(&index)?,
    )?;
    directory.verify_file_entry("blobs.idx", &index)?;
    directory.verify_child_entry("blobs", &blobs)?;
    blobs.verify_file_entry(&entry.sha256, &blob)
}

#[cfg(unix)]
fn same_single_store_index(original: &BlobIndexEntry, actual: &BlobIndexEntry) -> io::Result<()> {
    if original.blob_seq != actual.blob_seq
        || original.len != actual.len
        || original.sha256 != actual.sha256
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(())
}

fn held_file_sha256(file: &File, length: u64) -> io::Result<String> {
    if file.metadata()?.len() != length {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut hash = Sha256::new();
    let mut offset = 0;
    let mut buffer = [0_u8; 64 * 1024];
    while offset < length {
        let bound = (length - offset).min(buffer.len() as u64) as usize;
        let count =
            aiperf_core::fsio::artifact_file::read_held_at(file, &mut buffer[..bound], offset)?;
        if count == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        hash.update(&buffer[..count]);
        offset += count as u64;
    }
    if aiperf_core::fsio::artifact_file::read_held_at(file, &mut buffer[..1], length)? != 0
        || file.metadata()?.len() != length
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn seal_into(directory: Directory, payload: &[u8]) -> io::Result<BlobRef> {
    let blobs = directory.child("blobs", true)?;
    let digest = format!("{:x}", Sha256::digest(payload));
    let len = payload.len() as u64;
    let mut blob = blobs.file(&digest, true)?;
    blob.write_all(payload)?;
    blob.sync_all()?;
    blobs.sync()?;
    let row = BlobIndexEntry {
        blob_seq: 0,
        sha256: digest,
        len,
    };
    let mut json = serde_json::to_vec(&row)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    json.push(b'\n');
    let mut index = directory.file("blobs.idx", true)?;
    index.write_all(&json)?;
    index.sync_all()?;
    directory.sync()?;
    Ok(BlobRef::Stored { blob_seq: 0, len })
}
#[derive(Clone, Copy)]
enum PayloadSemantics {
    ChatMessage,
    ToolCatalog,
    ArbitraryJson,
    Opaque,
}

fn persistence_blob(
    blob: &mut Blob,
    secrets: &SecretValues,
    semantics: PayloadSemantics,
) -> io::Result<bool> {
    let BlobRef::Stored { blob_seq, .. } = blob.reference() else {
        return Ok(false);
    };
    let Some(payload) = blob.payload() else {
        return Ok(false);
    };
    let sanitized = match semantics {
        PayloadSemantics::Opaque => secrets.redact_bytes_with_offsets(payload, &[]).0,
        PayloadSemantics::ChatMessage => {
            let Ok(mut message) =
                serde_json::from_slice::<aiperf_core::model::exchange::wire::ChatMessage>(payload)
            else {
                // A malformed envelope has no trusted field provenance. Keep
                // accounting, not a best-effort JSON projection with broken tags.
                if secrets.redact_bytes_with_offsets(payload, &[]).0 != payload.as_ref() {
                    *blob = Blob::elided(payload.len() as u64);
                    return Ok(true);
                }
                return Ok(false);
            };
            let original = message.clone();
            for text in message
                .content
                .iter_mut()
                .chain(message.reasoning.iter_mut())
            {
                *text = secrets.redact_text(text);
            }
            if let Some(id) = &mut message.tool_call_id {
                redact_call_id(id, secrets)?;
            }
            for call in &mut message.tool_calls {
                redact_call_id(&mut call.id, secrets)?;
                call.function.name = secrets.redact_text(&call.function.name);
                if let Ok(mut arguments) =
                    serde_json::from_str::<serde_json::Value>(&call.function.arguments)
                {
                    if secrets.redact_arbitrary_json(&mut arguments) {
                        call.function.arguments = arguments.to_string();
                    }
                } else {
                    call.function.arguments = secrets.redact_text(&call.function.arguments);
                }
            }
            // Role and invocation kind are enum fields of a validated DTO,
            // never text supplied by a task or provider label.
            if message == original {
                return Ok(false);
            }
            serde_json::to_vec(&message).map_err(|_| io::ErrorKind::InvalidData)?
        }
        PayloadSemantics::ToolCatalog => {
            if secrets.redact_bytes(payload) == payload.as_ref() {
                return Ok(false);
            }
            // Schema keywords/discriminants are not arbitrary secret text.
            // Elide instead of publishing a syntactically valid but unusable
            // tool schema after a short match changes its control vocabulary.
            *blob = Blob::elided(payload.len() as u64);
            return Ok(true);
        }
        PayloadSemantics::ArbitraryJson => {
            match serde_json::from_slice::<serde_json::Value>(payload) {
                Ok(mut value) => {
                    if secrets.redact_arbitrary_json(&mut value) {
                        serde_json::to_vec(&value).map_err(|_| io::ErrorKind::InvalidData)?
                    } else {
                        payload.to_vec()
                    }
                }
                Err(_) => secrets.redact_bytes_with_offsets(payload, &[]).0,
            }
        }
    };
    if sanitized.as_slice() == payload.as_ref() {
        return Ok(false);
    }
    *blob = Blob::stored(blob_seq, Bytes::from(sanitized));
    Ok(true)
}

// Only the writer-owned copy is transformed. The sink's reservation returns
// the original record to the live fold, and stored hashes bind sanitized bytes.
// A run with no secret values borrows the record unchanged: cloning it first
// would copy every record on the write path for nothing.
fn persistence_copy<'a>(
    record: &'a TrajectoryRecord,
    secrets: &SecretValues,
) -> io::Result<Cow<'a, TrajectoryRecord>> {
    if secrets.is_empty() {
        return Ok(Cow::Borrowed(record));
    }
    let mut record = record.clone();
    let mut changed = false;
    let mut sanitize = |blob: &mut Blob, semantics| -> io::Result<()> {
        changed |= persistence_blob(blob, secrets, semantics)?;
        Ok(())
    };
    match &mut record.event {
        TrajectoryEvent::ModelCallPlanned(event) => {
            for blob in &mut event.appended {
                sanitize(blob, PayloadSemantics::ChatMessage)?;
            }
            for blob in &mut event.policy_records {
                sanitize(blob, PayloadSemantics::ArbitraryJson)?;
            }
            if let Some(tools) = &mut event.tools {
                sanitize(tools, PayloadSemantics::ToolCatalog)?;
            }
            // The producer's sampling DTO contains only typed max_tokens and
            // temperature measurements; no task-controlled text is present.
        }
        TrajectoryEvent::ModelCallCompleted(event) => {
            sanitize(&mut event.message, PayloadSemantics::ChatMessage)?;
            for call in &mut event.tool_calls {
                sanitize(&mut call.args, PayloadSemantics::ArbitraryJson)?;
            }
        }
        TrajectoryEvent::FormatError(event) => {
            if let Some(message) = &mut event.message {
                sanitize(message, PayloadSemantics::ChatMessage)?;
            }
            for call in &mut event.tool_calls {
                sanitize(&mut call.args, PayloadSemantics::ArbitraryJson)?;
            }
        }
        TrajectoryEvent::ContextCompaction(event) => {
            // The post-compaction history messages (retained prefix, the
            // question exchange, the handoff): the same message-shaped
            // sanitization as a planned call's appended window.
            for blob in &mut event.history {
                sanitize(blob, PayloadSemantics::ChatMessage)?;
            }
            for blob in &mut event.policy_records {
                sanitize(blob, PayloadSemantics::ArbitraryJson)?;
            }
        }
        TrajectoryEvent::ToolCallPlanned(event) => {
            sanitize(&mut event.args, PayloadSemantics::ArbitraryJson)?
        }
        TrajectoryEvent::ToolCallCompleted(event) => {
            sanitize(&mut event.output, PayloadSemantics::Opaque)?
        }
        _ => {}
    }
    let mut redact = |text: &mut String| {
        let sanitized = secrets.redact_text(text);
        if sanitized != *text {
            *text = sanitized;
            changed = true;
        }
    };
    match &mut record.event {
        TrajectoryEvent::Started(event) => redact(&mut event.session_id),
        TrajectoryEvent::ModelCallCompleted(event) => {
            for call in &mut event.tool_calls {
                redact(&mut call.name);
            }
        }
        TrajectoryEvent::FormatError(event) => {
            for call in &mut event.tool_calls {
                redact(&mut call.name);
            }
        }
        TrajectoryEvent::ToolCallPlanned(event) => redact(&mut event.tool),
        TrajectoryEvent::BudgetRefused(event) => {
            redact(&mut event.cause);
            redact(&mut event.unit);
        }
        _ => {}
    }
    match &mut record.event {
        TrajectoryEvent::Started(event) => {
            if let Some(parent) = &mut event.parent_call {
                changed |= redact_call_id(parent, secrets)?;
            }
        }
        TrajectoryEvent::ModelCallCompleted(event) => {
            for call in &mut event.tool_calls {
                changed |= redact_call_id(&mut call.call_id, secrets)?;
            }
        }
        TrajectoryEvent::FormatError(event) => {
            for call in &mut event.tool_calls {
                changed |= redact_call_id(&mut call.call_id, secrets)?;
            }
        }
        TrajectoryEvent::ToolCallPlanned(event) => {
            changed |= redact_call_id(&mut event.call_id, secrets)?
        }
        TrajectoryEvent::ToolCallCompleted(event) => {
            changed |= redact_call_id(&mut event.call_id, secrets)?
        }
        _ => {}
    }
    if changed {
        record.persistence = Some(PersistenceProvenance::EnvSourcedRedacted);
    }
    Ok(Cow::Owned(record))
}

fn redact_call_id(id: &mut ToolCallId, secrets: &SecretValues) -> io::Result<bool> {
    let sanitized = secrets.redact_text(id.as_str());
    if sanitized == id.as_str() {
        return Ok(false);
    }
    // Repeated short matches can expand beyond the identifier's wire bound.
    // In that case redact the complete persistence-only identifier, rather
    // than refusing storage or truncating a visible marker.
    let sanitized =
        if sanitized.len() > aiperf_core::model::exchange::wire::MAX_CHAT_IDENTIFIER_BYTES {
            "[REDACTED:env-sourced]".to_owned()
        } else {
            sanitized
        };
    *id = ToolCallId::new(sanitized).map_err(|_| io::ErrorKind::InvalidData)?;
    Ok(true)
}

struct Attempt {
    directory: Option<Directory>,
    blobs: Option<Directory>,
    log: Option<File>,
    index: Option<File>,
    mode: TrajectoryMode,
    secrets: SecretValues,
    persistence_secrets: Option<PersistenceSecrets>,
    cut_redactor: TrajectoryRedactor,
    metadata: Option<MetadataProjection>,
    hash: Sha256,
    count: u64,
    entries: HashMap<u32, (String, u64)>,
    // Index unique payloads directly: duplicate lookup must not scan every
    // prior blob sequence while the unbounded submission queue is draining.
    digests: HashMap<String, u64>,
    error: Arc<AtomicI32>,
    owner: ThreadId,
}
impl Attempt {
    fn assert_writer(&self) {
        debug_assert_eq!(
            thread::current().id(),
            self.owner,
            "trajectory I/O/hash on non-writer thread"
        );
    }
    fn open(
        output: &OutputDirectory,
        mode: TrajectoryMode,
        secrets: SecretValues,
        persistence_secrets: Option<PersistenceSecrets>,
        error: Arc<AtomicI32>,
        owner: ThreadId,
    ) -> io::Result<Self> {
        debug_assert_eq!(thread::current().id(), owner);
        // Mint the key before creating anything: an unavailable OS RNG then
        // refuses the attempt without leaving a partial trajectory behind.
        // The key never persists or leaves the redactor, so withheld records'
        // pseudonyms join only within this attempt.
        let key = aiperf_core::rng::os_entropy::bytes::<32>().map_err(io::Error::other)?;
        let cut_redactor = TrajectoryRedactor::ephemeral(key);
        // Off creates nothing; Summary writes only the log (references without
        // payloads), so the blob store and index exist only in Full.
        let (directory, blobs, log, index) = match mode {
            TrajectoryMode::Off => (None, None, None, None),
            TrajectoryMode::Summary => {
                let directory = output.open()?;
                let log = directory.file("trajectory.jsonl", true)?;
                (Some(directory), None, Some(log), None)
            }
            TrajectoryMode::Full => {
                let directory = output.open()?;
                let blobs = directory.child("blobs", true)?;
                let log = directory.file("trajectory.jsonl", true)?;
                let index = directory.file("blobs.idx", true)?;
                (Some(directory), Some(blobs), Some(log), Some(index))
            }
        };
        Ok(Self {
            directory,
            blobs,
            log,
            index,
            mode,
            secrets,
            persistence_secrets,
            cut_redactor,
            metadata: None,
            hash: Sha256::new(),
            count: 0,
            entries: HashMap::new(),
            digests: HashMap::new(),
            error,
            owner,
        })
    }
    fn withhold_cut_records(
        &mut self,
        original: &TrajectoryRecord,
        retained: &mut Cow<'_, TrajectoryRecord>,
        disposition: Option<PersistenceDisposition>,
    ) -> io::Result<()> {
        let registered = self
            .persistence_secrets
            .as_ref()
            .map(|scope| scope.record_privacy(original.seq))
            .transpose()?
            .unwrap_or_default();
        if disposition.is_some_and(|action| {
            registered != PersistenceDisposition::Unchanged && registered != action
        }) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let action = disposition.unwrap_or(registered);
        match action {
            PersistenceDisposition::Unchanged => return Ok(()),
            PersistenceDisposition::ToolOutput => {
                let retained = retained.to_mut();
                let (
                    TrajectoryEvent::ToolCallCompleted(source),
                    TrajectoryEvent::ToolCallCompleted(copy),
                ) = (&original.event, &mut retained.event)
                else {
                    return Err(io::ErrorKind::InvalidData.into());
                };
                let len = match source.output.reference() {
                    BlobRef::Stored { len, .. } | BlobRef::Elided { len } => len,
                };
                copy.output = Blob::elided(len);
            }
            PersistenceDisposition::History => {
                // The history-carrying windows: a planned call's appended
                // messages, and a compaction's post-compaction history (the
                // summary exchange derives from the same possibly-cut
                // history, so it withholds exactly like one).
                let retained = retained.to_mut();
                match (&original.event, &mut retained.event) {
                    (
                        TrajectoryEvent::ModelCallPlanned(source),
                        TrajectoryEvent::ModelCallPlanned(copy),
                    ) => {
                        for (source, blob) in source
                            .appended
                            .iter()
                            .chain(&source.policy_records)
                            .zip(copy.appended.iter_mut().chain(&mut copy.policy_records))
                        {
                            let len = match source.reference() {
                                BlobRef::Stored { len, .. } | BlobRef::Elided { len } => len,
                            };
                            *blob = Blob::elided(len);
                        }
                    }
                    (
                        TrajectoryEvent::ContextCompaction(source),
                        TrajectoryEvent::ContextCompaction(copy),
                    ) => {
                        for (source, blob) in source
                            .history
                            .iter()
                            .chain(&source.policy_records)
                            .zip(copy.history.iter_mut().chain(&mut copy.policy_records))
                        {
                            let len = match source.reference() {
                                BlobRef::Stored { len, .. } | BlobRef::Elided { len } => len,
                            };
                            *blob = Blob::elided(len);
                        }
                    }
                    _ => return Err(io::ErrorKind::InvalidData.into()),
                }
            }
            PersistenceDisposition::Whole => self.cut_redactor.redact_record(retained.to_mut()),
        }
        retained.to_mut().persistence = Some(PersistenceProvenance::EnvSourcedRedacted);
        Ok(())
    }

    fn append(
        &mut self,
        record: &TrajectoryRecord,
        disposition: Option<PersistenceDisposition>,
        budget: &mut Option<u64>,
    ) -> io::Result<()> {
        self.assert_writer();
        if record.seq != self.count {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if self.mode != TrajectoryMode::Off {
            let secrets = match &self.persistence_secrets {
                Some(scope) => std::borrow::Cow::Owned(self.secrets.union(&scope.snapshot()?)),
                None => std::borrow::Cow::Borrowed(&self.secrets),
            };
            let mut retained = persistence_copy(record, &secrets)?;
            drop(secrets);
            self.withhold_cut_records(record, &mut retained, disposition)?;
            let record: &TrajectoryRecord = retained.as_ref();
            let mut json = serde_json::to_vec(record).map_err(|_| io::ErrorKind::InvalidData)?;
            json.push(b'\n');
            if json.len() > MAX_INLINE_RECORD_BYTES {
                return Err(io::ErrorKind::InvalidData.into());
            }
            if self.mode == TrajectoryMode::Full {
                for blob in record.blobs() {
                    // A cut record's elided reference deliberately has no
                    // payload to persist; the log row keeps its typed Elided
                    // identity and length. Stored references still reject a
                    // missing or malformed payload.
                    if matches!(blob.reference(), BlobRef::Elided { .. }) {
                        continue;
                    }
                    self.persist_blob(blob, budget)?;
                }
            }
            let log = self.log.as_mut().ok_or(io::ErrorKind::InvalidData)?;
            write_bytes(log, &json, budget)?;
            self.hash.update(&json);
        }
        self.count += 1;
        Ok(())
    }
    fn persist_blob(&mut self, blob: &Blob, budget: &mut Option<u64>) -> io::Result<()> {
        self.assert_writer();
        let BlobRef::Stored { blob_seq, len } = blob.reference() else {
            return Err(io::ErrorKind::InvalidData.into());
        };
        let payload = blob.payload().ok_or(io::ErrorKind::InvalidData)?;
        if payload.len() as u64 != len {
            return Err(io::ErrorKind::InvalidData.into());
        }
        // The writer never emits a blob its own index readers refuse:
        // an oversized payload fails
        // closed here, classified `TrajectoryStorage` infrastructure, rather
        // than silently producing evidence inspect/export cannot read.
        if len > MAX_BLOB_PAYLOAD_BYTES {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let digest = format!("{:x}", Sha256::digest(payload));
        if let Some(existing) = self.entries.get(&blob_seq) {
            return if existing == &(digest, len) {
                Ok(())
            } else {
                Err(io::ErrorKind::InvalidData.into())
            };
        }
        // References are allocated densely, but a record may mention args after
        // its message; index order is first encounter, not numeric sorting.
        let blobs = self.blobs.as_ref().ok_or(io::ErrorKind::InvalidData)?;
        if let Some(previous_len) = self.digests.get(&digest) {
            if *previous_len != len {
                return Err(io::ErrorKind::InvalidData.into());
            }
        } else {
            // Unknown existing files are never accepted as dedup candidates.
            let mut file = blobs.file(&digest, true)?;
            write_bytes(&mut file, payload, budget)?;
            self.digests.insert(digest.clone(), len);
        }
        // Durability belongs to the consuming close/ack boundary, not every
        // blob submission. Close syncs every unique file before acknowledging.
        let row = BlobIndexEntry {
            blob_seq,
            sha256: digest.clone(),
            len,
        };
        let mut json = serde_json::to_vec(&row)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        json.push(b'\n');
        write_bytes(
            self.index.as_mut().ok_or(io::ErrorKind::InvalidData)?,
            &json,
            budget,
        )?;
        self.entries.insert(blob_seq, (digest, len));
        Ok(())
    }
    fn close(self) -> Result<TrajectoryRef, TrajectoryError> {
        self.assert_writer();
        let error = self.error.load(Ordering::Acquire);
        if error != 0 {
            return Err(error_from_code(error));
        }
        let sync = || -> io::Result<()> {
            // No-follow reopen bounds descriptors independently of session
            // length. Validate the held file's complete indexed identity before
            // syncing it: a same-length regular-file replacement must fail too.
            if let Some(blobs) = &self.blobs {
                for (digest, len) in &self.digests {
                    let file = blobs.file(digest, false)?;
                    if held_file_sha256(&file, *len)? != *digest {
                        return Err(io::ErrorKind::InvalidData.into());
                    }
                    file.sync_all()?;
                }
            }
            if let Some(log) = &self.log {
                log.sync_all()?;
            }
            if let Some(index) = &self.index {
                index.sync_all()?;
            }
            if let Some(blobs) = &self.blobs {
                blobs.sync()?;
            }
            if let Some(directory) = &self.directory {
                directory.sync()?;
            }
            Ok(())
        };
        if let Err(error) = sync() {
            store_error(&self.error, &error);
            return Err(TrajectoryError::Io(error.kind()));
        }
        Ok(TrajectoryRef {
            // Off writes nothing: like the memory sink it makes no hash claim
            // rather than acking an empty-stream digest over a nonexistent log.
            sha256: if self.mode == TrajectoryMode::Off {
                String::new()
            } else {
                format!("{:x}", self.hash.finalize())
            },
            records: self.count,
        })
    }
}
fn write_bytes(file: &mut File, bytes: &[u8], budget: &mut Option<u64>) -> io::Result<()> {
    if let Some(remaining) = budget {
        if bytes.len() as u64 > *remaining {
            return Err(io::Error::from_raw_os_error(libc::ENOSPC));
        }
        *remaining -= bytes.len() as u64;
    }
    file.write_all(bytes)
}
// Kind-only errors carry no OS code; negative sentinels keep their kind so a
// later submit/close observes the real failure category instead of `Other`.
const KIND_ONLY_INVALID_DATA: i32 = -1;
const KIND_ONLY_INVALID_INPUT: i32 = -2;
const KIND_ONLY_UNSUPPORTED: i32 = -3;
const KIND_ONLY_OTHER: i32 = i32::MIN;

fn store_error(slot: &AtomicI32, error: &io::Error) {
    let code = error.raw_os_error().unwrap_or_else(|| match error.kind() {
        io::ErrorKind::InvalidData => KIND_ONLY_INVALID_DATA,
        io::ErrorKind::InvalidInput => KIND_ONLY_INVALID_INPUT,
        io::ErrorKind::Unsupported => KIND_ONLY_UNSUPPORTED,
        _ => KIND_ONLY_OTHER,
    });
    slot.store(code, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_command_lane_accepts_an_undrained_burst_in_dense_order() {
        use futures::FutureExt;

        // `TrajectoryStore::start` uses this exact constructor. No writer is
        // attached, so the 2048 submissions cannot complete by draining
        // behind the producer's back.
        let (sender, mut receiver) = trajectory_command_lane();
        let sink = TrajectorySink::Channel(ChannelTrajectorySink::new(
            sender,
            7,
            Arc::new(AtomicI32::new(0)),
        ));
        for index in 0..2048 {
            let seq = sink
                .submit(private_tool_record(AgentPath::root(), index, false))
                .now_or_never()
                .expect("an undrained unbounded queue never parks submission")
                .unwrap();
            assert_eq!(seq, index as u64);
        }
        for seq in 0..2048 {
            let Command::Record { id, record, .. } = receiver.try_recv().unwrap() else {
                panic!("expected queued record");
            };
            assert_eq!(id, 7);
            assert_eq!(record.seq, seq);
        }
        assert!(receiver.try_recv().is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn held_output_directory_is_not_reopened_after_label_replacement() {
        let root = tempfile::tempdir().unwrap();
        let label = root.path().join("step-0");
        std::fs::create_dir(&label).unwrap();
        let custody = File::open(&label).unwrap();
        let original = root.path().join("original-step");
        std::fs::rename(&label, &original).unwrap();
        std::fs::create_dir(&label).unwrap();
        let store = TrajectoryStore::new();
        let sink = store
            .open_at(&custody, TrajectoryMode::Summary, Default::default(), None)
            .await
            .unwrap();
        sink.close().await.unwrap();
        assert!(original.join("trajectory.jsonl").is_file());
        assert!(!label.join("trajectory.jsonl").exists());
        assert!(
            store
                .open_at(&custody, TrajectoryMode::Summary, Default::default(), None)
                .await
                .is_err(),
            "the held original still enforces create-new collision checks"
        );
    }

    enum ProbeBehavior {
        Continue,
        Break,
        Panic,
    }

    type ProbeCompletion = (
        Vec<TrajectoryMetadata>,
        Result<TrajectoryRef, TrajectoryError>,
    );

    struct MetadataProbe {
        records: Vec<TrajectoryMetadata>,
        behavior: ProbeBehavior,
        finished: oneshot::Sender<ProbeCompletion>,
    }

    impl TrajectoryMetadataConsumer for MetadataProbe {
        fn observe(&mut self, metadata: TrajectoryMetadata) -> ControlFlow<()> {
            if matches!(self.behavior, ProbeBehavior::Panic) {
                panic!("injected metadata projection failure");
            }
            self.records.push(metadata);
            if matches!(self.behavior, ProbeBehavior::Break) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }

        fn finish(self: Box<Self>, result: Result<TrajectoryRef, TrajectoryError>) {
            let _ = self.finished.send((self.records, result));
        }
    }

    fn metadata_probe(
        behavior: ProbeBehavior,
    ) -> (
        Box<dyn TrajectoryMetadataConsumer>,
        oneshot::Receiver<ProbeCompletion>,
    ) {
        let (finished, receiver) = oneshot::channel();
        (
            Box::new(MetadataProbe {
                records: Vec::new(),
                behavior,
                finished,
            }),
            receiver,
        )
    }

    fn private_tool_record(path: AgentPath, at_ns: i64, is_completed: bool) -> TrajectoryRecord {
        use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
        let call_id = ToolCallId::new("PRIVATE-TOOL-IDENTITY").unwrap();
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path,
            at_ns,
            event: if is_completed {
                TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                    call_id,
                    termination: aiperf_core::model::agent::tool::ToolTermination::Running {
                        after_ns: 5,
                    },
                    output: Blob::stored(1, Bytes::from_static(b"PRIVATE-TOOL-OUTPUT")),
                    raw_output_bytes: 19,
                    duration_ns: 7,
                })
            } else {
                TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                    call_id,
                    tool: "PRIVATE-TOOL-NAME".to_owned(),
                    args: Blob::stored(0, Bytes::from_static(b"PRIVATE-TOOL-ARGS")),
                })
            },
        }
    }

    #[cfg(feature = "test-util")]
    #[test]
    fn in_memory_off_store_needs_no_runtime_or_writer_acknowledgment() {
        futures::executor::block_on(async {
            let store = TrajectoryStore::in_memory_off();
            for _ in 0..2 {
                let sink = store
                    .open(
                        Path::new("unused-memory-fixture"),
                        TrajectoryMode::Off,
                        SecretValues::default(),
                        None,
                    )
                    .await
                    .unwrap();
                assert!(matches!(&*sink, TrajectorySink::Memory(_)));
                assert_eq!(
                    sink.submit(private_tool_record(AgentPath::root(), 0, false))
                        .await
                        .unwrap(),
                    0
                );
                assert_eq!(
                    sink.submit(private_tool_record(AgentPath::root(), 1, true))
                        .await
                        .unwrap(),
                    1
                );
                let closed = sink.close().await.unwrap();
                assert!(closed.sha256.is_empty());
                assert_eq!(closed.records, 2);
            }
        });
    }

    #[cfg(feature = "test-util")]
    #[test]
    fn in_memory_off_store_refuses_persistence_and_metadata_claims() {
        for mode in [TrajectoryMode::Summary, TrajectoryMode::Full] {
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    futures::executor::block_on(TrajectoryStore::in_memory_off().open(
                        Path::new("unused-memory-fixture"),
                        mode,
                        SecretValues::default(),
                        None,
                    ))
                }))
                .is_err()
            );
        }
        let (consumer, _) = metadata_probe(ProbeBehavior::Continue);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                futures::executor::block_on(TrajectoryStore::in_memory_off().open(
                    Path::new("unused-memory-fixture"),
                    TrajectoryMode::Off,
                    SecretValues::default(),
                    Some(consumer),
                ))
            }))
            .is_err()
        );
        let store = TrajectoryStore::in_memory_off()
            .with_persistence_secrets(PersistenceSecrets::default());
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                futures::executor::block_on(store.open(
                    Path::new("unused-memory-fixture"),
                    TrajectoryMode::Off,
                    SecretValues::default(),
                    None,
                ))
            }))
            .is_err()
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn metadata_uses_original_records_from_both_submission_paths_and_waits_for_close() {
        for mode in [
            TrajectoryMode::Off,
            TrajectoryMode::Summary,
            TrajectoryMode::Full,
        ] {
            let directory = tempfile::tempdir().unwrap();
            let store = TrajectoryStore::new();
            let (consumer, mut finished) = metadata_probe(ProbeBehavior::Continue);
            let sink = store
                .open(
                    directory.path(),
                    mode,
                    SecretValues::new(["PRIVATE".to_owned()]),
                    Some(consumer),
                )
                .await
                .unwrap();
            sink.submit(private_tool_record(AgentPath::root(), 9, false))
                .await
                .unwrap();
            let mut reservation = sink.reserve().unwrap();
            reservation
                .send(&mut private_tool_record(
                    AgentPath::root().child(0),
                    10,
                    false,
                ))
                .unwrap();
            reservation
                .send(&mut private_tool_record(
                    AgentPath::root().child(0),
                    11,
                    true,
                ))
                .unwrap();
            sink.submit(private_tool_record(AgentPath::root(), 12, true))
                .await
                .unwrap();
            assert!(matches!(
                finished.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            let reference = sink.close().await.unwrap();
            let (records, closed) = finished.await.unwrap();
            assert_eq!(closed, Ok(reference.clone()));
            assert_eq!(reference.records, 4);
            assert_eq!(
                records
                    .iter()
                    .map(|record| (record.seq, record.at_ns))
                    .collect::<Vec<_>>(),
                vec![(0, 9), (1, 10), (2, 11), (3, 12)]
            );
            for (index, planned_seq) in [(2, 1), (3, 0)] {
                assert!(
                    matches!(records[index].event, TrajectoryMetadataEvent::ToolCallCompleted { planned_seq: Some(seq), termination: aiperf_core::model::agent::tool::ToolTermination::Running { after_ns: 5 }, duration_ns: 7 } if seq == planned_seq)
                );
            }
            assert!(!format!("{records:?}").contains("PRIVATE"));
            if mode == TrajectoryMode::Off {
                assert!(reference.sha256.is_empty());
                assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
            } else {
                assert!(!reference.sha256.is_empty());
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn metadata_break_or_panic_does_not_stop_trajectory_persistence() {
        for behavior in [ProbeBehavior::Break, ProbeBehavior::Panic] {
            let has_panic = matches!(behavior, ProbeBehavior::Panic);
            let directory = tempfile::tempdir().unwrap();
            let store = TrajectoryStore::new();
            let (consumer, finished) = metadata_probe(behavior);
            let sink = store
                .open(
                    directory.path(),
                    TrajectoryMode::Summary,
                    SecretValues::default(),
                    Some(consumer),
                )
                .await
                .unwrap();
            sink.submit(private_tool_record(AgentPath::root(), 1, false))
                .await
                .unwrap();
            sink.submit(private_tool_record(AgentPath::root(), 2, true))
                .await
                .unwrap();
            let reference = sink.close().await.unwrap();
            assert_eq!(reference.records, 2);
            assert_eq!(
                std::fs::read_to_string(directory.path().join("trajectory.jsonl"))
                    .unwrap()
                    .lines()
                    .count(),
                2
            );
            let completion = finished.await;
            if has_panic {
                assert!(completion.is_err());
            } else {
                let (records, closed) = completion.unwrap();
                assert_eq!(records.len(), 1);
                assert_eq!(closed, Ok(reference));
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn metadata_never_observes_a_failed_append_or_reports_a_successful_close() {
        let directory = tempfile::tempdir().unwrap();
        let store = TrajectoryStore::with_write_limit(0);
        let (consumer, finished) = metadata_probe(ProbeBehavior::Continue);
        let sink = store
            .open(
                directory.path(),
                TrajectoryMode::Summary,
                SecretValues::default(),
                Some(consumer),
            )
            .await
            .unwrap();
        sink.submit(private_tool_record(AgentPath::root(), 1, false))
            .await
            .unwrap();
        let error = sink.close().await.unwrap_err();
        let (records, closed) = finished.await.unwrap();
        assert!(records.is_empty());
        assert_eq!(closed, Err(error));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn metadata_release_and_failed_open_never_finalize_as_complete() {
        let directory = tempfile::tempdir().unwrap();
        let store = TrajectoryStore::new();
        let (consumer, finished) = metadata_probe(ProbeBehavior::Continue);
        let sink = store
            .open(
                directory.path(),
                TrajectoryMode::Off,
                SecretValues::default(),
                Some(consumer),
            )
            .await
            .unwrap();
        sink.submit(private_tool_record(AgentPath::root(), 1, false))
            .await
            .unwrap();
        drop(sink);
        assert!(finished.await.is_err());
        let file = directory.path().join("not-a-directory");
        std::fs::write(&file, b"preserve").unwrap();
        let (consumer, finished) = metadata_probe(ProbeBehavior::Continue);
        assert!(
            store
                .open(
                    &file,
                    TrajectoryMode::Summary,
                    SecretValues::default(),
                    Some(consumer)
                )
                .await
                .is_err()
        );
        assert!(finished.await.is_err());
        assert_eq!(std::fs::read(file).unwrap(), b"preserve");
    }

    #[test]
    fn cancelled_open_drops_projection_before_a_later_close_command() {
        let directory = tempfile::tempdir().unwrap();
        let (consumer, finished) = metadata_probe(ProbeBehavior::Continue);
        let (sender, receiver) = mpsc::unbounded_channel();
        let (open_ack, opened) = oneshot::channel();
        drop(opened);
        assert!(
            sender
                .send(Command::Open {
                    id: 0,
                    directory: OutputDirectory::Path(directory.path().to_path_buf()),
                    mode: TrajectoryMode::Off,
                    secrets: SecretValues::default(),
                    persistence_secrets: None,
                    metadata: Some(consumer),
                    error: Arc::new(AtomicI32::new(0)),
                    ack: open_ack,
                })
                .is_ok(),
            "open command fits"
        );
        let (close_ack, closed) = oneshot::channel();
        assert!(
            sender
                .send(Command::Close {
                    id: 0,
                    ack: close_ack,
                })
                .is_ok(),
            "close command fits"
        );
        drop(sender);
        TrajectoryWriter::new(None).run(receiver);
        assert_eq!(
            closed.blocking_recv().unwrap(),
            Err(TrajectoryError::Closed)
        );
        assert!(finished.blocking_recv().is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancellation_after_successful_open_ack_releases_custody() {
        use std::{future::Future, task::Poll};

        let directory = tempfile::tempdir().unwrap();
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let store = TrajectoryStore {
            backend: TrajectoryStoreBackend::Writer(sender.clone()),
            next_attempt: Cell::new(0),
            persistence_secrets: None,
        };
        let mut writer = TrajectoryWriter::new(None);
        let (consumer, mut finished) = metadata_probe(ProbeBehavior::Continue);
        let mut opening = Box::pin(store.open(
            directory.path(),
            TrajectoryMode::Off,
            SecretValues::default(),
            Some(consumer),
        ));
        let first_poll = std::future::poll_fn(|cx| Poll::Ready(opening.as_mut().poll(cx))).await;
        assert!(first_poll.is_pending());
        writer.handle(receiver.try_recv().unwrap());
        assert!(
            writer.trials.contains_key(&0),
            "ack was delivered successfully"
        );
        assert!(sender.send(Command::Release { id: u64::MAX }).is_ok());

        // Do not poll the successful acknowledgment: cancel in exactly the
        // interval where no TrajectorySink exists to send its own Release.
        drop(opening);
        writer.handle(receiver.try_recv().unwrap());
        writer.handle(receiver.try_recv().unwrap());
        assert!(writer.trials.is_empty());
        assert!(matches!(
            finished.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
    }

    #[test]
    fn persistence_copy_without_secrets_preserves_record_and_shared_payload() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
        let record = TrajectoryRecord {
            persistence: Some(PersistenceProvenance::EnvSourcedRedacted),
            seq: 7,
            path: AgentPath::root(),
            at_ns: 11,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: ToolCallId::new("c1").unwrap(),
                tool: "bash".to_owned(),
                args: Blob::stored(3, Bytes::from_static(b"public")),
            }),
        };
        let copy = persistence_copy(&record, &SecretValues::new([])).unwrap();
        // No secret values: the writer borrows the record instead of cloning it.
        assert!(matches!(&copy, Cow::Borrowed(_)));
        assert_eq!(
            serde_json::to_value(copy.as_ref()).unwrap(),
            serde_json::to_value(&record).unwrap()
        );
        let TrajectoryEvent::ToolCallPlanned(original) = &record.event else {
            panic!("planned");
        };
        let TrajectoryEvent::ToolCallPlanned(copied) = &copy.as_ref().event else {
            panic!("planned");
        };
        assert_eq!(
            original.args.payload().unwrap().as_ptr(),
            copied.args.payload().unwrap().as_ptr()
        );
    }

    #[test]
    fn persistence_copy_redacts_budget_labels_without_changing_live_record() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::BudgetRefusedEvent;

        let canary = "CANARY-budget-secret";
        let record = TrajectoryRecord {
            persistence: None,
            seq: 1,
            path: AgentPath::root(),
            at_ns: 2_000,
            event: TrajectoryEvent::BudgetRefused(BudgetRefusedEvent {
                cause: format!("cause-{canary}"),
                unit: format!("unit-{canary}"),
                requested: 4_096,
                committed: 12_000,
                limit: Some(16_384),
                remaining: Some(4_384),
            }),
        };
        let secrets = SecretValues::new([canary.to_owned()]);
        let sanitized = persistence_copy(&record, &secrets).expect("persistence copy");
        let TrajectoryEvent::BudgetRefused(refused) = &sanitized.as_ref().event else {
            panic!("budget_refused record");
        };
        assert_eq!(refused.cause, "cause-[REDACTED:env-sourced]");
        assert_eq!(refused.unit, "unit-[REDACTED:env-sourced]");
        assert_eq!(refused.requested, 4_096);
        assert_eq!(refused.committed, 12_000);
        assert_eq!(refused.limit, Some(16_384));
        assert_eq!(refused.remaining, Some(4_384));
        assert_eq!(
            sanitized.persistence,
            Some(PersistenceProvenance::EnvSourcedRedacted)
        );
        let serialized = serde_json::to_string(sanitized.as_ref()).expect("serialize");
        assert!(!serialized.contains(canary), "{serialized}");
        assert_eq!(record.persistence, None);
        let TrajectoryEvent::BudgetRefused(original) = &record.event else {
            panic!("original budget_refused record");
        };
        assert_eq!(original.cause, format!("cause-{canary}"));
        assert_eq!(original.unit, format!("unit-{canary}"));
    }

    #[test]
    fn persistence_copy_redacts_provider_identifiers_without_changing_live_record() {
        use aiperf_core::model::agent::tool::ToolTermination;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
        let secrets = SecretValues::new(["s".to_owned()]);
        let call_id = ToolCallId::new("s".repeat(256)).expect("bounded original");
        let record = TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: call_id.clone(),
                tool: "s".to_owned(),
                args: Blob::stored(0, Bytes::from_static(b"s")),
            }),
        };
        let sanitized = persistence_copy(&record, &secrets).expect("copy");
        let TrajectoryEvent::ToolCallPlanned(event) = &sanitized.as_ref().event else {
            panic!("planned");
        };
        assert_eq!(event.call_id.as_str(), "[REDACTED:env-sourced]");
        assert_eq!(event.tool, "[REDACTED:env-sourced]");
        assert_eq!(
            sanitized.persistence,
            Some(PersistenceProvenance::EnvSourcedRedacted)
        );
        let TrajectoryEvent::ToolCallPlanned(original) = &record.event else {
            panic!("planned");
        };
        assert_eq!(original.call_id, call_id);
        assert_eq!(original.args.payload().unwrap().as_ref(), b"s");
        let completed = TrajectoryRecord {
            event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id,
                termination: ToolTermination::Exited { code: 0 },
                output: Blob::stored(0, Bytes::from_static(b"public")),
                raw_output_bytes: 6,
                duration_ns: 0,
            }),
            ..record
        };
        let sanitized = persistence_copy(&completed, &secrets).expect("completed copy");
        let TrajectoryEvent::ToolCallCompleted(event) = sanitized.into_owned().event else {
            panic!("completed");
        };
        assert_eq!(event.call_id.as_str(), "[REDACTED:env-sourced]");
    }

    #[test]
    fn observed_one_byte_cut_preserves_typed_trajectory_controls_and_accounting() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallIndex;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ChatRole;
        use aiperf_core::model::exchange::wire::ToolCallKind;
        // Real cut after the first byte of a private value, not an invented
        // all-substring mask. Applying this fixture does not enable the held
        // trial-wide fragment consumer in production.
        let fragment = SecretValues::new(["ab-private".to_owned()])
            .fragments_at_cut(b"a", 1)
            .unwrap();
        let payload = Bytes::from_static(br#"{"role":"assistant","content":"a","tool_calls":[{"id":"call-0","type":"function","function":{"name":"bash","arguments":"{\"value\":\"a\"}"}}]}"#);
        let sampling = Bytes::from_static(br#"{"max_tokens":1,"temperature":1.0}"#);
        let record = TrajectoryRecord {
            persistence: None, seq: 0, path: AgentPath::root(), at_ns: 11,
            event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(0),
                appended: vec![Blob::stored(0, payload.clone())],
                tools: Some(Blob::stored(1, Bytes::from_static(br#"[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}]"#))),
                policy_records: vec![Blob::stored(
                    3,
                    Bytes::from_static(br#"{"private":"a","nested":{"text":"a"}}"#),
                )],
                sampling: Blob::stored(2, sampling.clone()), max_output_tokens: Some(1),
            }),
        };
        let projected = persistence_copy(&record, &fragment).unwrap();
        let encoded = serde_json::to_vec(projected.as_ref()).unwrap();
        let decoded: TrajectoryRecord = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded.seq, 0);
        assert_eq!(decoded.at_ns, 11);
        let TrajectoryEvent::ModelCallPlanned(event) = &projected.as_ref().event else {
            panic!("planned");
        };
        let message: ChatMessage =
            serde_json::from_slice(event.appended[0].payload().unwrap()).unwrap();
        assert_eq!(message.role, ChatRole::Assistant);
        assert_eq!(message.tool_calls[0].kind, ToolCallKind::Function);
        assert_eq!(
            message.content.as_deref(),
            Some(aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE)
        );
        let sidecar: serde_json::Value =
            serde_json::from_slice(event.policy_records[0].payload().unwrap()).unwrap();
        // Host sidecars are arbitrary JSON, not trusted chat-schema keys:
        // the observed private fragment is redacted in keys as well as values.
        assert_eq!(
            sidecar,
            serde_json::json!({
                "priv[REDACTED:env-sourced]te": aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE,
                "nested": {"text": aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE},
            })
        );
        assert!(matches!(
            event.tools.as_ref().unwrap().reference(),
            BlobRef::Elided { .. }
        ));
        assert_eq!(event.sampling.payload().unwrap(), &sampling);
        assert_eq!(event.max_output_tokens, Some(1));
        let TrajectoryEvent::ModelCallPlanned(original) = &record.event else {
            panic!("planned");
        };
        assert_eq!(original.appended[0].payload().unwrap(), &payload);
        assert_eq!(
            original.policy_records[0].payload().unwrap().as_ref(),
            br#"{"private":"a","nested":{"text":"a"}}"#
        );
    }

    #[test]
    fn cut_records_elide_payload_and_pseudonymize_echoed_labels_with_stable_joins() {
        use aiperf_core::model::agent::tool::ToolTermination;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallIndex;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
        let scope = PersistenceSecrets::new(SecretValues::new(["ab-private".into()]));
        scope
            .register_tool_owner(7, "fixture-session", "call-cut")
            .unwrap();
        scope.capture_command_cut("cmd", b"a", 1).unwrap();
        scope
            .retain_tool_output(Some(7), "call-cut", "cmd", b"a", &[])
            .unwrap();
        // Explicit immutable producer decisions exercise the writer projector;
        // synchronous native producer binding remains a separate closure gate.
        use aiperf_core::model::exchange::redact::PersistenceDisposition;
        for (seq, action) in [
            (1, PersistenceDisposition::ToolOutput),
            (2, PersistenceDisposition::History),
            (3, PersistenceDisposition::Whole),
            (4, PersistenceDisposition::Whole),
        ] {
            scope.mark_record(seq, action).unwrap();
        }
        let directory = tempfile::tempdir().unwrap();
        let mut writer = Attempt::open(
            &OutputDirectory::Path(directory.path().to_path_buf()),
            TrajectoryMode::Off,
            Default::default(),
            Some(scope),
            Arc::new(AtomicI32::new(0)),
            thread::current().id(),
        )
        .unwrap();
        let make = |seq, event| TrajectoryRecord {
            persistence: None,
            seq,
            path: AgentPath::root(),
            at_ns: 7,
            event,
        };
        let output = make(
            1,
            TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id: ToolCallId::new("call-cut").unwrap(),
                termination: ToolTermination::Exited { code: 0 },
                output: Blob::stored(0, Bytes::from_static(b"a")),
                raw_output_bytes: 900,
                duration_ns: 11,
            }),
        );
        let mut retained = Cow::Owned(output.clone());
        writer
            .withhold_cut_records(&output, &mut retained, None)
            .unwrap();
        let TrajectoryEvent::ToolCallCompleted(copy) = &retained.event else {
            panic!("tool");
        };
        assert_eq!(copy.call_id.as_str(), "call-cut");
        assert_eq!(copy.raw_output_bytes, 900);
        assert_eq!(copy.output.reference(), BlobRef::Elided { len: 1 });
        assert_eq!(
            retained.persistence,
            Some(PersistenceProvenance::EnvSourcedRedacted)
        );
        let TrajectoryEvent::ToolCallCompleted(live) = &output.event else {
            panic!("tool");
        };
        assert_eq!(
            live.output.payload().unwrap().as_ref(),
            b"a",
            "model observation is unchanged"
        );
        let planned = make(
            2,
            TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(1),
                appended: vec![Blob::stored(
                    1,
                    Bytes::from_static(
                        br#"{"role":"tool","tool_call_id":"call-cut","content":"a"}"#,
                    ),
                )],
                policy_records: vec![Blob::stored(5, Bytes::from_static(br#"{"private":"a"}"#))],
                tools: None,
                sampling: Blob::stored(2, Bytes::from_static(b"{}")),
                max_output_tokens: None,
            }),
        );
        let mut planned_copy = Cow::Owned(planned.clone());
        writer
            .withhold_cut_records(&planned, &mut planned_copy, None)
            .unwrap();
        assert_eq!(
            planned_copy.persistence,
            Some(PersistenceProvenance::EnvSourcedRedacted)
        );
        let TrajectoryEvent::ModelCallPlanned(event) = &planned_copy.event else {
            panic!("planned");
        };
        assert!(matches!(
            event.appended[0].reference(),
            BlobRef::Elided { .. }
        ));
        assert!(matches!(
            event.policy_records[0].reference(),
            BlobRef::Elided { .. }
        ));
        let id = ToolCallId::new("echo-a").unwrap();
        let completed = make(
            3,
            TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(1),
                message: Blob::stored(
                    3,
                    Bytes::from_static(br#"{"role":"assistant","content":"a"}"#),
                ),
                tool_calls: vec![ToolCallHeader {
                    call_id: id.clone(),
                    name: "a".into(),
                    args: Blob::stored(4, Bytes::from_static(br#"{"value":"a"}"#)),
                }],
                finish: aiperf_core::model::exchange::measure::FinishReason::ToolCalls,
                usage: Default::default(),
                record_uuid: uuid::Uuid::from_u128(10),
            }),
        );
        let mut retained = Cow::Owned(completed.clone());
        writer
            .withhold_cut_records(&completed, &mut retained, None)
            .unwrap();
        let serialized = serde_json::to_vec(retained.as_ref()).unwrap();
        let decoded: TrajectoryRecord = serde_json::from_slice(&serialized).unwrap();
        assert_eq!(
            decoded.persistence,
            Some(PersistenceProvenance::EnvSourcedRedacted)
        );
        let TrajectoryEvent::ModelCallCompleted(copy) = &retained.event else {
            panic!("model");
        };
        assert!(copy.tool_calls[0].name.starts_with("hmac-sha256:"));
        assert!(copy.tool_calls[0].args.payload().is_none());
        assert_eq!(copy.record_uuid, uuid::Uuid::from_u128(10));
        let projected_id = copy.tool_calls[0].call_id.clone();
        let next = make(
            4,
            TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: id,
                tool: "a".into(),
                args: Blob::stored(4, Bytes::from_static(br#"{"value":"a"}"#)),
            }),
        );
        let mut copy = Cow::Owned(next.clone());
        writer.withhold_cut_records(&next, &mut copy, None).unwrap();
        let TrajectoryEvent::ToolCallPlanned(copy) = copy.into_owned().event else {
            panic!("planned");
        };
        assert_eq!(copy.call_id, projected_id);
        assert!(copy.tool.starts_with("hmac-sha256:"));
        let TrajectoryEvent::ModelCallCompleted(live) = completed.event else {
            panic!("model");
        };
        assert_eq!(live.tool_calls[0].name, "a");
        assert!(live.message.payload().is_some());
    }

    #[test]
    fn each_attempt_redacts_cut_records_under_its_own_key() {
        // Joins hold within one attempt and never across two: a shared or
        // reused key would let pseudonyms from separate attempts be linked.
        let directory = tempfile::tempdir().unwrap();
        let open = || {
            Attempt::open(
                &OutputDirectory::Path(directory.path().to_path_buf()),
                TrajectoryMode::Off,
                Default::default(),
                None,
                Arc::new(AtomicI32::new(0)),
                thread::current().id(),
            )
            .unwrap()
        };
        let (first, second) = (open(), open());
        let identity = "echo/private-task/rep-0/trial-0";
        let pseudonym = first.cut_redactor.redact_identity(identity);
        assert!(!pseudonym.contains("private-task"), "{pseudonym}");
        assert_eq!(
            pseudonym,
            first.cut_redactor.redact_identity(identity),
            "stable within one attempt"
        );
        assert_ne!(
            pseudonym,
            second.cut_redactor.redact_identity(identity),
            "a second attempt must not reuse the first attempt's key"
        );
    }

    #[test]
    fn latched_errors_round_trip_their_kind() {
        // OS-coded errors keep their code-derived kind (ENOSPC -> Storage-full
        // class), and kind-only errors keep their exact kind through the slot.
        let slot = AtomicI32::new(0);
        store_error(&slot, &io::Error::from_raw_os_error(libc::ENOSPC));
        assert_eq!(
            error_from_code(slot.load(Ordering::Acquire)),
            TrajectoryError::Io(io::Error::from_raw_os_error(libc::ENOSPC).kind())
        );
        for kind in [
            io::ErrorKind::InvalidData,
            io::ErrorKind::InvalidInput,
            io::ErrorKind::Unsupported,
        ] {
            let slot = AtomicI32::new(0);
            store_error(&slot, &io::Error::from(kind));
            assert_eq!(
                error_from_code(slot.load(Ordering::Acquire)),
                TrajectoryError::Io(kind),
                "kind-only {kind:?} must survive the slot"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_sealed_single_blob_store_resolves_and_never_overwrites() {
        use aiperf_workloads::agent::blobs::{BlobResolver, FileBlobResolver};
        let root = tempfile::tempdir().expect("tempdir");
        let dir = root
            .path()
            .canonicalize()
            .expect("absolute")
            .join("verify-0");
        std::fs::create_dir(&dir).expect("store directory");
        let payload = br#"{"kind":"verified","reward":1.0}"#;
        let reference = seal_single_blob_store(&dir, payload).expect("sealed");
        assert_eq!(
            reference,
            BlobRef::Stored {
                blob_seq: 0,
                len: payload.len() as u64
            }
        );
        let resolver = FileBlobResolver::open(&dir).expect("the resolver opens the store");
        assert_eq!(
            resolver.resolve(&reference).expect("resolves"),
            &payload[..]
        );
        assert!(
            seal_single_blob_store(&dir, b"other").is_err(),
            "an existing store is never overwritten"
        );
        assert!(
            seal_single_blob_store(Path::new("relative"), payload).is_err(),
            "a relative directory is refused"
        );
    }

    #[cfg(unix)]
    #[test]
    fn held_single_blob_seal_keeps_original_directory_when_path_is_replaced() {
        use aiperf_workloads::agent::blobs::{BlobResolver, FileBlobResolver};
        let root = tempfile::tempdir().unwrap();
        let original = root.path().join("original");
        let moved = root.path().join("moved");
        std::fs::create_dir(&original).unwrap();
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(&original).unwrap();
        std::fs::rename(&original, &moved).unwrap();
        std::fs::create_dir(&original).unwrap();
        std::fs::write(original.join("foreign"), b"untouched").unwrap();
        let payload = br#"{"kind":"verified","reward":0.0}"#;
        let reference = seal_single_blob_store_at(&held, payload).unwrap();
        assert_eq!(
            reference,
            BlobRef::Stored {
                blob_seq: 0,
                len: payload.len() as u64
            }
        );
        let resolver = FileBlobResolver::open(&moved).unwrap();
        assert_eq!(resolver.resolve(&reference).unwrap(), &payload[..]);
        assert!(!original.join("blobs").exists());
        assert!(!original.join("blobs.idx").exists());
        assert_eq!(
            std::fs::read(original.join("foreign")).unwrap(),
            b"untouched"
        );
        assert!(seal_single_blob_store_at(&held, b"replacement").is_err());
        assert_eq!(resolver.resolve(&reference).unwrap(), &payload[..]);
    }

    #[cfg(unix)]
    #[test]
    fn held_single_blob_seal_refuses_redirected_store_without_following_it() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join("blobs")).unwrap();
        assert!(seal_single_blob_store_at(&held, b"report").is_err());
        assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);
        assert!(!root.path().join("blobs.idx").exists());
    }

    #[cfg(unix)]
    #[test]
    fn the_writer_refuses_a_blob_beyond_the_shared_reader_bound() {
        // Envelope alignment: the writer fails closed rather than
        // emit evidence the index reader would refuse whole.
        let root = tempfile::tempdir().expect("tempdir");
        let dir = root
            .path()
            .canonicalize()
            .expect("absolute")
            .join("trial-0");
        std::fs::create_dir(&dir).expect("attempt directory");
        let mut attempt = Attempt::open(
            &OutputDirectory::Path(dir.clone()),
            TrajectoryMode::Full,
            Default::default(),
            None,
            Arc::new(AtomicI32::new(0)),
            thread::current().id(),
        )
        .expect("the store opens");
        let mut budget = None;
        let oversized = Blob::stored(
            0,
            Bytes::from(vec![0u8; MAX_BLOB_PAYLOAD_BYTES as usize + 1]),
        );
        assert!(
            attempt.persist_blob(&oversized, &mut budget).is_err(),
            "a payload over MAX_BLOB_PAYLOAD_BYTES fails closed at the writer"
        );
        assert!(
            !dir.join("blobs").exists()
                || std::fs::read_dir(dir.join("blobs")).is_ok_and(|mut d| d.next().is_none()),
            "a refused payload leaves no blob bytes behind"
        );
        let at_bound = Blob::stored(0, Bytes::from_static(b"payload"));
        attempt
            .persist_blob(&at_bound, &mut budget)
            .expect("an in-envelope payload persists");
    }
}
