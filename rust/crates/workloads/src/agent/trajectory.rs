// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trajectory sink vocabulary and deterministic in-memory recording.
//!
//! The engine owns the writer thread and durable store. This module owns the
//! worker-facing sink, sequencing, command and blob-index contracts shared by
//! that writer and by replay.

use crate::agent::trajectory_fs::Directory;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::TrajectoryError;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::TrajectoryRef;
use aiperf_core::model::agent::trajectory::metadata::TrajectoryMetadata;
use aiperf_core::model::exchange::redact::PersistenceDisposition;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_core::model::exchange::redact::SecretValues;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::cell::{Cell, RefCell};
use std::fs::File;
use std::io;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{
    Arc,
    atomic::{AtomicI32, Ordering},
};
use tokio::sync::{mpsc, oneshot};

/// One host-selected, writer-owned projection of original payload-free metadata.
/// Implementations return promptly without I/O and own their existing bounded
/// retention policy. Projection failure never changes trajectory persistence.
pub trait TrajectoryMetadataConsumer: Send {
    /// Observe an appended record. Break disables further observations while
    /// retaining this consumer for the original close outcome.
    fn observe(&mut self, metadata: TrajectoryMetadata) -> ControlFlow<()>;

    /// Receive the actual close/sync result, before its acknowledgment is sent.
    /// Release, cancelled open and writer shutdown drop the consumer instead;
    /// they never manufacture a successful close callback.
    fn finish(self: Box<Self>, result: Result<TrajectoryRef, TrajectoryError>);
}

/// Production sink: an unbounded sender with worker-local allocation/close state.
#[doc(hidden)]
pub struct ChannelTrajectorySink {
    sender: mpsc::UnboundedSender<Command>,
    id: u64,
    error: Arc<AtomicI32>,
    closed: Cell<bool>,
    close_sent: Cell<bool>,
    next_blob: Cell<u32>,
    next_seq: Cell<u64>,
}
impl ChannelTrajectorySink {
    #[doc(hidden)]
    pub fn new(sender: mpsc::UnboundedSender<Command>, id: u64, error: Arc<AtomicI32>) -> Self {
        Self {
            sender,
            id,
            error,
            closed: Cell::new(false),
            close_sent: Cell::new(false),
            next_blob: Cell::new(0),
            next_seq: Cell::new(0),
        }
    }

    fn check(&self) -> Result<(), TrajectoryError> {
        let code = self.error.load(Ordering::Acquire);
        if code != 0 {
            return Err(error_from_code(code));
        }
        if self.closed.get() {
            return Err(TrajectoryError::Closed);
        }
        Ok(())
    }
}

/// Test-only in-memory recorder; no durable checksum is claimed (empty SHA).
#[derive(Default)]
pub struct MemoryTrajectorySink {
    records: RefCell<Vec<TrajectoryRecord>>,
    closed: Cell<bool>,
    next_blob: Cell<u32>,
    next_seq: Cell<u64>,
}
impl MemoryTrajectorySink {
    /// Read a snapshot of the in-memory records, including their payloads.
    pub fn records(&self) -> Vec<TrajectoryRecord> {
        self.records.borrow().clone()
    }
}

/// The two supported sinks. No trait-object/object-safety adapter is needed.
///
/// One sink serves one trial: the root session and every delegated child
/// share it, so it owns the trial-wide dense `seq` (and `blob_seq`). Each
/// record's `seq` is assigned at submission, in the same synchronous step that
/// enqueues it, so the writer receives records in `seq` order however the
/// sessions interleave.
pub enum TrajectorySink {
    /// Production writer-thread sink.
    Channel(ChannelTrajectorySink),
    /// In-memory test sink.
    Memory(MemoryTrajectorySink),
}
impl Drop for TrajectorySink {
    fn drop(&mut self) {
        if let Self::Channel(sink) = self {
            if sink.close_sent.get() {
                return;
            }
            // Best-effort: hand the writer the release without waiting. Covers
            // never-closed sinks; a dead writer leaves nothing to release.
            let _ = sink.sender.send(Command::Release { id: sink.id });
        }
    }
}
impl TrajectorySink {
    /// Create the test sink.
    pub fn memory() -> Rc<Self> {
        Rc::new(Self::Memory(MemoryTrajectorySink::default()))
    }
    /// Assign a dense blob sequence with cheap Bytes ownership, without hashing.
    pub fn blob(&self, payload: Bytes) -> Result<Blob, TrajectoryError> {
        let next = match self {
            Self::Channel(s) => &s.next_blob,
            Self::Memory(s) => &s.next_blob,
        };
        let seq = next.get();
        next.set(seq.checked_add(1).ok_or(TrajectoryError::Closed)?);
        Ok(Blob::stored(seq, payload))
    }
    /// Assign the trial's next dense `seq`. Callers stamp and enqueue in
    /// one synchronous step (no await between), so concurrently live sessions
    /// can never enqueue out of `seq` order.
    fn next_seq(&self) -> Result<u64, TrajectoryError> {
        let next = match self {
            Self::Channel(s) => &s.next_seq,
            Self::Memory(s) => &s.next_seq,
        };
        let seq = next.get();
        next.set(seq.checked_add(1).ok_or(TrajectoryError::Closed)?);
        Ok(seq)
    }
    /// Submit a record, assigning its trial-wide `seq`, and return that
    /// `seq`. The queue is unbounded, so submission never suspends.
    pub async fn submit(&self, mut record: TrajectoryRecord) -> Result<u64, TrajectoryError> {
        match self {
            Self::Channel(sink) => {
                sink.check()?;
                record.seq = self.next_seq()?;
                let seq = record.seq;
                sink.sender
                    .send(Command::Record {
                        id: sink.id,
                        record: Box::new(record),
                        disposition: None,
                    })
                    .map_err(|_| TrajectoryError::Closed)?;
                Ok(seq)
            }
            Self::Memory(sink) => {
                if sink.closed.get() {
                    return Err(TrajectoryError::Closed);
                }
                record.seq = self.next_seq()?;
                let seq = record.seq;
                sink.records.borrow_mut().push(record);
                Ok(seq)
            }
        }
    }
    /// Open a synchronous send window after checking the sink's current state.
    /// Unbounded submission never reserves queue slots or records a sink stall.
    #[doc(hidden)]
    pub fn reserve(&self) -> Result<Reservation<'_>, TrajectoryError> {
        match self {
            Self::Channel(sink) => sink.check()?,
            Self::Memory(sink) if sink.closed.get() => return Err(TrajectoryError::Closed),
            Self::Memory(_) => {}
        }
        Ok(Reservation { sink: self })
    }
    /// Close once and await the writer's checksum/fsync acknowledgment. A clone
    /// cannot reopen the sink, and latched write errors win over Closed.
    pub async fn close(self: Rc<Self>) -> Result<TrajectoryRef, TrajectoryError> {
        match &*self {
            Self::Channel(sink) => {
                if sink.closed.replace(true) {
                    sink.check()?;
                    return Err(TrajectoryError::Closed);
                }
                let (ack, receive) = oneshot::channel();
                sink.sender
                    .send(Command::Close { id: sink.id, ack })
                    .map_err(|_| TrajectoryError::Closed)?;
                // The writer removes the trial once Close is queued.
                sink.close_sent.set(true);
                receive.await.map_err(|_| TrajectoryError::Closed)?
            }
            Self::Memory(sink) => {
                if sink.closed.replace(true) {
                    return Err(TrajectoryError::Closed);
                }
                Ok(TrajectoryRef {
                    sha256: String::new(),
                    records: sink.records.borrow().len() as u64,
                })
            }
        }
    }
}

#[doc(hidden)]
pub struct Reservation<'a> {
    sink: &'a TrajectorySink,
}
impl Reservation<'_> {
    /// Assign `record` its trial-wide `seq` (stamped in place, so the
    /// caller folds exactly what was enqueued) and enqueue a copy.
    #[doc(hidden)]
    pub fn send(&mut self, record: &mut TrajectoryRecord) -> Result<(), TrajectoryError> {
        self.send_inner(record, None)
    }
    /// Assign the final trial-wide `seq`, register the producer's immutable
    /// writer action against exactly that sequence, then enqueue — one
    /// synchronous step, so an interleaved session can neither persist the
    /// record before its mark nor leave the mark naming a provisional
    /// sequence. The command also carries the action directly: withholding
    /// never depends on the producer and writer sharing an optional scope.
    #[doc(hidden)]
    pub fn send_marked(
        &mut self,
        record: &mut TrajectoryRecord,
        scope: Option<&PersistenceSecrets>,
        action: PersistenceDisposition,
    ) -> Result<(), TrajectoryError> {
        self.send_inner(record, Some((scope, action)))
    }
    fn send_inner(
        &mut self,
        record: &mut TrajectoryRecord,
        mark: Option<(Option<&PersistenceSecrets>, PersistenceDisposition)>,
    ) -> Result<(), TrajectoryError> {
        match self.sink {
            TrajectorySink::Channel(sink) => {
                sink.check()?;
                record.seq = self.sink.next_seq()?;
                if let Some((Some(scope), action)) = mark {
                    scope
                        .mark_record(record.seq, action)
                        .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
                }
                sink.sender
                    .send(Command::Record {
                        id: sink.id,
                        record: Box::new(record.clone()),
                        disposition: mark.map(|(_, action)| action),
                    })
                    .map_err(|_| TrajectoryError::Closed)?;
                sink.check()
            }
            TrajectorySink::Memory(sink) => {
                if sink.closed.get() {
                    return Err(TrajectoryError::Closed);
                }
                record.seq = self.sink.next_seq()?;
                if let Some((Some(scope), action)) = mark {
                    scope
                        .mark_record(record.seq, action)
                        .map_err(|_| TrajectoryError::Io(std::io::ErrorKind::InvalidData))?;
                }
                sink.records.borrow_mut().push(record.clone());
                Ok(())
            }
        }
    }
}

#[doc(hidden)]
pub enum OutputDirectory {
    Path(PathBuf),
    /// Held descriptor custody; only the unix arm of `open` can use it, while
    /// `open_at` still constructs the variant on every platform.
    #[cfg_attr(not(unix), allow(dead_code))]
    Held(File),
}

impl OutputDirectory {
    #[doc(hidden)]
    pub fn open(&self) -> io::Result<crate::agent::trajectory_fs::Directory> {
        match self {
            Self::Path(path) => Directory::open(path),
            #[cfg(unix)]
            Self::Held(directory) => Directory::at(directory),
            #[cfg(not(unix))]
            Self::Held(_) => Err(io::ErrorKind::Unsupported.into()),
        }
    }
}

#[doc(hidden)]
pub enum Command {
    Open {
        id: u64,
        directory: OutputDirectory,
        mode: TrajectoryMode,
        secrets: SecretValues,
        persistence_secrets: Option<PersistenceSecrets>,
        metadata: Option<Box<dyn TrajectoryMetadataConsumer>>,
        error: Arc<AtomicI32>,
        ack: oneshot::Sender<Result<(), TrajectoryError>>,
    },
    Record {
        id: u64,
        record: Box<TrajectoryRecord>,
        /// Immutable producer decision; travels even without a shared scope.
        disposition: Option<PersistenceDisposition>,
    },
    Close {
        id: u64,
        ack: oneshot::Sender<Result<TrajectoryRef, TrajectoryError>>,
    },
    /// Best-effort release of writer-side trial state when the last sink
    /// handle drops without a close (an aborted trial drops the
    /// sink deliberately). Queued records still drain first; the trial's
    /// files are then dropped without a close sync or ack.
    Release { id: u64 },
}

/// One JSONL index row. Field order and lowercase hex digests are contractual.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct BlobIndexEntry {
    pub blob_seq: u32,
    pub sha256: String,
    pub len: u64,
}

// Kind-only errors carry no OS code; negative sentinels keep their kind so a
// later submit/close observes the real failure category instead of `Other`.
const KIND_ONLY_INVALID_DATA: i32 = -1;
const KIND_ONLY_INVALID_INPUT: i32 = -2;
const KIND_ONLY_UNSUPPORTED: i32 = -3;

#[doc(hidden)]
pub fn error_from_code(code: i32) -> TrajectoryError {
    TrajectoryError::Io(match code {
        KIND_ONLY_INVALID_DATA => io::ErrorKind::InvalidData,
        KIND_ONLY_INVALID_INPUT => io::ErrorKind::InvalidInput,
        KIND_ONLY_UNSUPPORTED => io::ErrorKind::Unsupported,
        c if c > 0 => io::Error::from_raw_os_error(c).kind(),
        _ => io::ErrorKind::Other,
    })
}
#[doc(hidden)]
pub fn trajectory_command_lane() -> (
    mpsc::UnboundedSender<Command>,
    mpsc::UnboundedReceiver<Command>,
) {
    mpsc::unbounded_channel()
}
