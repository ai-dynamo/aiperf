// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One run-owned thread for ordinary selected/native output, not execution evidence.
//!
//! Producers transfer owned terminal captures in call order. Acceptance is neither
//! processing nor durability. Required execution journals and post-run batch owners
//! do not use this queue. Pending captures are deliberately unbounded; diagnostics
//! count logical payload bytes, not RSS or unique shared allocations.

use anyhow::Context;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use aiperf_core::fsio::results_root::{
    PreparedResultsRoot, PublicationAbort, SelectedPublicationState, SelectedPublicationStatus,
};
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::metrics::accumulator::RecordMetricValues;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_results::records::record_lane::RecordArtifactLane;
use aiperf_results::records::record_lane::RecordArtifactRows;
use aiperf_results::records::selected_outputs::{SelectedOutputsHighWater, SelectedOutputsSpool};
use aiperf_results::records::writers::OutputsWallClock;
use anyhow::Result;
use tokio::sync::{mpsc, oneshot, watch};

pub const BACKLOG_WARN_BYTES: usize = 64 * 1024 * 1024;
const BACKLOG_REARM_BYTES: usize = 32 * 1024 * 1024;

/// An accepted queue position, scoped to an output owner rather than execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceptedRecordId {
    pub owner: u64,
    pub sequence: u64,
    pub uuid: uuid::Uuid,
}

/// First fatal ordinary-output failure; it never changes a provider outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputFailure {
    pub owner: Option<u64>,
    pub record: Option<AcceptedRecordId>,
    pub stage: &'static str,
    pub origin_thread: Option<Arc<str>>,
    pub message: Arc<str>,
}

impl OutputFailure {
    fn new(owner: Option<u64>, stage: &'static str, message: impl Into<Arc<str>>) -> Self {
        Self {
            owner,
            record: None,
            stage,
            origin_thread: std::thread::current().name().map(Arc::from),
            message: message.into(),
        }
    }
}

impl fmt::Display for OutputFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ordinary output {} failed", self.stage)?;
        if let Some(thread) = &self.origin_thread {
            write!(f, " on {thread}")?;
        }
        write!(f, ": {}", self.message)
    }
}

impl std::error::Error for OutputFailure {}

/// An unsuccessful submission retains its capture instead of claiming acceptance.
pub struct RejectedRecord {
    pub failure: OutputFailure,
    pub captured: CapturedRecord,
    /// Original native projection; selected submissions always retain `None`.
    pub record_values: Option<RecordMetricValues>,
}

impl fmt::Debug for RejectedRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RejectedRecord")
            .field("failure", &self.failure)
            .finish_non_exhaustive()
    }
}

pub struct QueuedRecord {
    captured: CapturedRecord,
    values: Option<RecordMetricValues>,
}

impl QueuedRecord {
    pub fn reject(self, failure: OutputFailure) -> Box<RejectedRecord> {
        Box::new(RejectedRecord {
            failure,
            captured: self.captured,
            record_values: self.values,
        })
    }

    pub fn retained_payload_bytes(&self) -> usize {
        self.captured
            .retained_payload_bytes()
            .saturating_add(record_values_payload_bytes(self.values.as_ref()))
    }
}

// Logical owned entries, excluding allocator overhead and spare vector capacity.
pub fn record_values_payload_bytes(values: Option<&RecordMetricValues>) -> usize {
    values.map_or(0, |values| std::mem::size_of_val(values.as_slice()))
}

/// Run-level record-command diagnostics, not request counts or coverage proof.
/// Pending includes the active write. Independently relaxed snapshots need not
/// reconcile while commands race; final owner receipts remain authoritative.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutputBacklog {
    /// Cumulative accepted record commands, not requests or artifact rows.
    pub accepted_record_commands: u64,
    /// Commands fully processed, including intentional format filtering.
    pub processed_record_commands: u64,
    /// Accepted record commands still queued or being written.
    pub pending_records: usize,
    /// Payload bytes retained by pending record commands.
    pub retained_payload_bytes: usize,
    /// Maximum observed pending record commands.
    pub high_water_records: usize,
    /// Maximum observed retained payload bytes.
    pub high_water_payload_bytes: usize,
}

/// Identity/range coverage plus successful append counts. Not a durable receipt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutputReceipt {
    /// Original output producer identity.
    pub owner: u64,
    /// Accepted records in producer FIFO order.
    pub accepted_records: u64,
    /// Records fully processed by the original writer.
    pub processed_records: u64,
    /// Digest binding accepted FIFO positions to request identities.
    pub identity_digest: [u8; 32],
    /// Successful native artifact append counts.
    pub native_rows: RecordArtifactRows,
    /// Selected output rows retained by the writer.
    pub selected_rows: u64,
    /// Records intentionally filtered from selected output.
    pub selected_filtered: u64,
    /// True only after the native writer's actual flush/footer succeeded.
    pub is_flushed: bool,
    /// Source coverage acknowledged only after actual sequential spool intake.
    pub absorbed: Vec<OutputReceipt>,
}

/// Actual rooted installation and sync result, independent of run success.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedPublicationReceipt {
    pub high_water: SelectedOutputsHighWater,
    /// Original processed and acknowledged source coverage.
    pub coverage: OutputReceipt,
    pub path: PathBuf,
    pub status: SelectedPublicationStatus,
    /// Whether the original publication established its directory-sync proof.
    pub has_directory_sync: bool,
}

/// A failed or canceled run may still have an irreversibly published artifact.
#[derive(Debug)]
pub struct SelectedPublicationError {
    pub failure: OutputFailure,
    pub status: SelectedPublicationStatus,
    pub published: Option<SelectedPublicationReceipt>,
}

impl fmt::Display for SelectedPublicationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (publication {:?})", self.failure, self.status)?;
        if let Some(receipt) = &self.published {
            write!(
                f,
                "; committed artifact receipt retained (directory_sync={})",
                receipt.has_directory_sync
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for SelectedPublicationError {}

type PublicationResult = Result<Option<SelectedPublicationReceipt>, Box<SelectedPublicationError>>;

/// A stopped selected capture retains the run's fatal/revocation authority.
/// The spool is private: census, intake and publication must transfer this
/// capability rather than extracting file handles and discarding that authority.
/// It is neither a publication authorization nor a durable receipt.
pub struct StoppedSelectedOutput {
    spool: SelectedOutputsSpool,
    shared: Arc<Shared>,
    receipt: OutputReceipt,
    custody: SelectedCustody,
}

// Lives in the stopped capability, not inside an async body: even dropping an
// unpolled intake/publication future must visibly lose unreconciled custody.
struct SelectedCustody {
    shared: Arc<Shared>,
    is_resolved: bool,
}

impl SelectedCustody {
    fn new(shared: Arc<Shared>, has_fragment: bool) -> Self {
        let is_resolved = if has_fragment {
            if add_pending(&shared.pending_selected, 1).is_some() {
                false
            } else {
                shared.fail(OutputFailure::new(
                    None,
                    "coverage",
                    "stopped selected capability count overflow",
                ));
                true
            }
        } else {
            true
        };
        Self {
            shared,
            is_resolved,
        }
    }

    fn resolve(&mut self) {
        if !self.is_resolved {
            self.shared.pending_selected.fetch_sub(1, Ordering::AcqRel);
            self.is_resolved = true;
        }
    }
}

impl Drop for SelectedCustody {
    fn drop(&mut self) {
        if !self.is_resolved {
            if std::thread::panicking() {
                self.shared.publication.mark_panicked();
                self.shared.fail(OutputFailure::new(
                    None,
                    "panic",
                    "selected output custody unwound during panic",
                ));
            } else {
                self.shared.fail(OutputFailure::new(
                    None,
                    "custody",
                    "stopped selected output dropped before acknowledged intake or publication",
                ));
            }
            self.resolve();
        }
    }
}

impl StoppedSelectedOutput {
    /// Inspect fragment presence only while this run still permits output use.
    /// Publication must additionally linearize its commit against run revocation.
    pub fn has_fragment(&self) -> Result<bool, OutputFailure> {
        self.ensure_live()?;
        Ok(self.spool.has_fragment())
    }

    fn ensure_live(&self) -> Result<(), OutputFailure> {
        if self.shared.has_failed.load(Ordering::Acquire) {
            Err(self.shared.failure())
        } else {
            Ok(())
        }
    }

    // No production escape hatch exposes the spool or unguarded serialized bytes.
    // publish_selected retains this guarded capability through rooted commit.
    #[cfg(test)]
    fn render_for_test(mut self, bytes: &mut Vec<u8>) -> Result<(), OutputFailure> {
        self.ensure_live()?;
        self.spool.finish(bytes).map_err(|error| {
            let failure = OutputFailure::new(None, "serialization", error.to_string());
            self.shared.fail(failure.clone());
            failure
        })?;
        self.custody.resolve();
        if self.shared.has_failed.load(Ordering::Acquire) {
            Err(self.shared.failure())
        } else {
            Ok(())
        }
    }
}

/// Drained rows and a guarded selected capability, never a bare stopped spool.
pub struct DrainedOutput {
    /// Original final processing receipt.
    pub receipt: OutputReceipt,
    pub selected: Option<StoppedSelectedOutput>,
}

/// A failure can expose a successful prefix, never a successful partial artifact.
#[derive(Debug)]
pub struct OutputDrainError {
    pub failure: OutputFailure,
    pub receipt: Option<OutputReceipt>,
}

impl fmt::Display for OutputDrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.failure, f)
    }
}

impl std::error::Error for OutputDrainError {}

type DrainResult = Result<DrainedOutput, Box<OutputDrainError>>;

struct Shared {
    next_owner: AtomicU64,
    is_stopping: AtomicBool,
    has_failed: AtomicBool,
    failure: watch::Sender<Option<OutputFailure>>,
    accepted_record_commands: AtomicU64,
    processed_record_commands: AtomicU64,
    pending_records: AtomicUsize,
    pending_bytes: AtomicUsize,
    high_water_records: AtomicUsize,
    high_water_bytes: AtomicUsize,
    pending_selected: AtomicUsize,
    has_warned: AtomicBool,
    publication: SelectedPublicationState,
    published: Mutex<Option<SelectedPublicationReceipt>>,
    #[cfg(test)]
    native_publication_gate: Mutex<Option<(NativePublicationTestPoint, NativePublicationTestGate)>>,
}

impl Shared {
    fn publication_error(&self, failure: OutputFailure) -> Box<SelectedPublicationError> {
        self.fail(failure.clone());
        Box::new(SelectedPublicationError {
            failure,
            status: self.publication.status(),
            published: self.published.lock().ok().and_then(|slot| slot.clone()),
        })
    }

    fn fail(&self, failure: OutputFailure) {
        let _ = self.publication.revoke();
        // One writer normally reports failure; panic/shutdown detection may race it.
        // Publish the value before the flag so a producer observing the flag can
        // always retrieve the first cause. send_if_modified serializes contenders.
        self.failure.send_if_modified(|slot| {
            if slot.is_some() {
                false
            } else {
                *slot = Some(failure);
                true
            }
        });
        self.has_failed.store(true, Ordering::Release);
    }

    fn failed(&self, failure: OutputFailure) -> OutputFailure {
        self.fail(failure.clone());
        failure
    }

    fn failure(&self) -> OutputFailure {
        self.failure.borrow().clone().unwrap_or_else(|| {
            OutputFailure::new(None, "delivery", "ordinary output worker is unavailable")
        })
    }

    fn backlog(&self) -> OutputBacklog {
        OutputBacklog {
            accepted_record_commands: self.accepted_record_commands.load(Ordering::Relaxed),
            processed_record_commands: self.processed_record_commands.load(Ordering::Relaxed),
            pending_records: self.pending_records.load(Ordering::Relaxed),
            retained_payload_bytes: self.pending_bytes.load(Ordering::Relaxed),
            high_water_records: self.high_water_records.load(Ordering::Relaxed),
            high_water_payload_bytes: self.high_water_bytes.load(Ordering::Relaxed),
        }
    }
}

struct PayloadCharge {
    shared: Arc<Shared>,
    bytes: usize,
}

fn add_pending(counter: &AtomicUsize, amount: usize) -> Option<usize> {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(amount)?;
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(next),
            Err(actual) => current = actual,
        }
    }
}

fn increment_commands(counter: &AtomicU64) -> Result<(), OutputFailure> {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1).ok_or_else(|| {
            OutputFailure::new(
                None,
                "backlog",
                "cumulative output record-command counter overflow",
            )
        })?;
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(()),
            Err(actual) => current = actual,
        }
    }
}

impl PayloadCharge {
    fn new(shared: Arc<Shared>, bytes: usize) -> Result<Self, OutputFailure> {
        let records = add_pending(&shared.pending_records, 1)
            .ok_or_else(|| OutputFailure::new(None, "backlog", "pending output count overflow"))?;
        let pending = match add_pending(&shared.pending_bytes, bytes) {
            Some(pending) => pending,
            None => {
                shared.pending_records.fetch_sub(1, Ordering::Relaxed);
                return Err(OutputFailure::new(
                    None,
                    "backlog",
                    "pending output payload bytes overflow",
                ));
            }
        };
        shared
            .high_water_records
            .fetch_max(records, Ordering::Relaxed);
        shared
            .high_water_bytes
            .fetch_max(pending, Ordering::Relaxed);
        if pending >= BACKLOG_WARN_BYTES && !shared.has_warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                pending_records = records,
                retained_payload_bytes = pending,
                "ordinary output backlog exceeded 64 MiB; pending payload storage is unbounded"
            );
        }
        Ok(Self { shared, bytes })
    }
}

impl Drop for PayloadCharge {
    fn drop(&mut self) {
        self.shared.pending_records.fetch_sub(1, Ordering::Relaxed);
        let before = self
            .shared
            .pending_bytes
            .fetch_sub(self.bytes, Ordering::Relaxed);
        if before - self.bytes < BACKLOG_REARM_BYTES {
            self.shared.has_warned.store(false, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputKind {
    Native,
    Selected,
}

/// Sendable preparation handle; no worker-local capture or writer crosses threads.
#[derive(Clone)]
pub struct OutputWorkerHandle {
    sender: mpsc::UnboundedSender<Command>,
    shared: Arc<Shared>,
    // Virtual clocks have no external OS-wake event. They execute the identical
    // concrete command processor at explicit dispatch/drain boundaries instead.
    inline: Option<Arc<Mutex<InlineWriter>>>,
}

/// Sole thread/join owner. Run finalization must explicitly call shutdown.
pub struct OutputWorker {
    handle: OutputWorkerHandle,
    thread: Option<JoinHandle<()>>,
    has_joined: bool,
}

impl OutputWorker {
    /// Starts the actual threaded writer rather than the virtual inline processor.
    #[cfg(any(test, feature = "test-util"))]
    pub fn start() -> Result<Self, OutputFailure> {
        Self::start_for_clock(false)
    }

    /// Start the actual writer selected by the supplied clock classification.
    pub fn start_for_clock(is_virtual: bool) -> Result<Self, OutputFailure> {
        let (sender, receiver) = mpsc::unbounded_channel();
        let (failure, _) = watch::channel(None);
        let shared = Arc::new(Shared {
            next_owner: AtomicU64::new(0),
            is_stopping: AtomicBool::new(false),
            has_failed: AtomicBool::new(false),
            failure,
            accepted_record_commands: AtomicU64::new(0),
            processed_record_commands: AtomicU64::new(0),
            pending_records: AtomicUsize::new(0),
            pending_bytes: AtomicUsize::new(0),
            high_water_records: AtomicUsize::new(0),
            high_water_bytes: AtomicUsize::new(0),
            pending_selected: AtomicUsize::new(0),
            has_warned: AtomicBool::new(false),
            publication: SelectedPublicationState::new(),
            published: Mutex::new(None),
            #[cfg(test)]
            native_publication_gate: Mutex::new(None),
        });
        if is_virtual {
            return Ok(Self {
                handle: OutputWorkerHandle {
                    sender,
                    shared,
                    inline: Some(Arc::new(Mutex::new(InlineWriter {
                        receiver,
                        owners: HashMap::new(),
                        is_stopped: false,
                        is_run_writer: true,
                    }))),
                },
                thread: None,
                has_joined: false,
            });
        }
        let writer_shared = shared.clone();
        let thread = std::thread::Builder::new()
            .name("aiperf-output".into())
            .spawn(move || {
                if catch_unwind(AssertUnwindSafe(|| run_writer(receiver, &writer_shared))).is_err()
                {
                    writer_shared.fail(OutputFailure::new(
                        None,
                        "panic",
                        "ordinary output worker panicked",
                    ));
                }
            })
            .map_err(|error| OutputFailure::new(None, "startup", error.to_string()))?;
        Ok(Self {
            handle: OutputWorkerHandle {
                sender,
                shared,
                inline: None,
            },
            thread: Some(thread),
            has_joined: false,
        })
    }

    /// Retains the original writer's preparation and command handle.
    pub fn handle(&self) -> OutputWorkerHandle {
        self.handle.clone()
    }

    /// Joins the actual writer thread and returns its final command backlog.
    pub async fn shutdown(mut self) -> Result<OutputBacklog, OutputFailure> {
        self.handle
            .shared
            .is_stopping
            .store(true, Ordering::Release);
        if self.handle.sender.send(Command::Shutdown).is_err() {
            self.handle.shared.fail(self.handle.shared.failure());
        }
        self.handle.dispatch_inline();
        if let Some(thread) = self.thread.take() {
            match tokio::task::spawn_blocking(move || thread.join()).await {
                Ok(Ok(())) => {}
                _ => self.handle.shared.fail(OutputFailure::new(
                    None,
                    "join",
                    "ordinary output worker join failed",
                )),
            }
        }
        self.has_joined = true;
        if self.handle.shared.has_failed.load(Ordering::Acquire) {
            Err(self.handle.shared.failure())
        } else {
            Ok(self.handle.shared.backlog())
        }
    }
}

impl Drop for OutputWorker {
    fn drop(&mut self) {
        if !self.has_joined {
            self.handle.shared.fail(OutputFailure::new(
                None,
                "join",
                "output join custody dropped before reconciliation",
            ));
            self.handle
                .shared
                .is_stopping
                .store(true, Ordering::Release);
            let _ = self.handle.sender.send(Command::Shutdown);
        }
    }
}

impl OutputWorkerHandle {
    #[cfg(any(test, feature = "test-util"))]
    pub fn pending_selected_for_test(&self) -> usize {
        self.shared.pending_selected.load(Ordering::Acquire)
    }

    /// Report processor infrastructure failure through the original run supervisor.
    pub fn fail_processor(&self, message: impl Into<Arc<str>>) {
        self.shared.publication.revoke();
        let current = std::thread::current();
        let name = current.name().unwrap_or("unnamed");
        let message: Arc<str> = message.into();
        self.shared.fail(OutputFailure::new(
            None,
            "record processor",
            format!("{name}: {message}"),
        ));
    }

    /// Whether two writer handles share the exact run publication and failure authority.
    pub fn shares_authority(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }

    /// Creates a processor-local inline writer under the run's output authority.
    ///
    /// The returned writer has its own command queue and owners, but shares owner
    /// allocation, failure, selected custody and the single publication decision.
    /// Shutting down a local writer must not stop other writers in the run.
    pub fn inline_writer(&self) -> OutputWorkerHandle {
        let (sender, receiver) = mpsc::unbounded_channel();
        OutputWorkerHandle {
            sender,
            shared: self.shared.clone(),
            inline: Some(Arc::new(Mutex::new(InlineWriter {
                receiver,
                owners: HashMap::new(),
                is_stopped: false,
                is_run_writer: false,
            }))),
        }
    }

    /// Closes only this processor's writer after every adopted owner drained.
    pub fn finish_inline_writer(&self) -> Result<(), OutputFailure> {
        if self.inline.is_none() {
            return Err(self.shared.failed(OutputFailure::new(
                None,
                "close",
                "processor output writer is not inline",
            )));
        }
        self.sender
            .send(Command::Shutdown)
            .map_err(|_| self.shared.failure())?;
        self.dispatch_inline();
        if self.shared.has_failed.load(Ordering::Acquire) {
            Err(self.shared.failure())
        } else {
            Ok(())
        }
    }

    fn dispatch_inline(&self) {
        dispatch_inline(&self.inline, &self.shared);
    }

    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::unwrap_used,
        reason = "test-util fixture: a failure here aborts the calling test"
    )]
    pub fn fail_next_write_for_test(&self) {
        self.sender.send(Command::FailNextWrite).ok().unwrap();
        self.dispatch_inline();
    }

    pub fn publication_status(&self) -> SelectedPublicationStatus {
        self.shared.publication.status()
    }

    /// Clone the actual retained publication facts without inferring execution success.
    pub fn publication_receipt(&self) -> Option<SelectedPublicationReceipt> {
        self.shared
            .published
            .lock()
            .ok()
            .and_then(|slot| slot.clone())
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn publication_gate_for_test(
        &self,
        point: aiperf_core::fsio::results_root::PublicationTestPoint,
    ) -> (oneshot::Receiver<()>, std::sync::mpsc::Sender<()>) {
        self.shared.publication.gate_for_test(point)
    }

    /// Pauses the actual threaded writer and returns its identity and release/fault channel.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn gate_for_test(
        &self,
    ) -> Result<(std::thread::ThreadId, std::sync::mpsc::Sender<bool>), OutputFailure> {
        if self.inline.is_some() {
            return Err(OutputFailure::new(
                None,
                "test gate",
                "a stalled-writer gate requires the real threaded backend",
            ));
        }
        let (entered, wait) = oneshot::channel();
        let (release, receiver) = std::sync::mpsc::channel();
        self.sender
            .send(Command::Gate {
                entered,
                release: receiver,
            })
            .map_err(|_| self.shared.failure())?;
        Ok((wait.await.map_err(|_| self.shared.failure())?, release))
    }

    /// Immediate supervisor notification; callers must observe this alongside execution.
    /// Subscribe to the actual writer's retained failure latch.
    pub fn failures(&self) -> watch::Receiver<Option<OutputFailure>> {
        self.shared.failure.subscribe()
    }

    /// Reads the original writer's independently relaxed command and payload snapshot.
    pub fn backlog(&self) -> OutputBacklog {
        self.shared.backlog()
    }

    pub async fn publish_selected(
        &self,
        source: DrainedOutput,
        root: Arc<PreparedResultsRoot>,
        relative: PathBuf,
    ) -> PublicationResult {
        let mut custody = OperationCustody::new(self.shared.clone(), "publication");
        let (complete, wait) = oneshot::channel();
        self.sender
            .send(Command::PublishSelected {
                source: Box::new(source),
                root,
                relative,
                complete,
            })
            .map_err(|_| self.shared.publication_error(self.shared.failure()))?;
        self.dispatch_inline();
        let received = wait.await;
        custody.is_resolved = true;
        let result = received.map_err(|_| self.shared.publication_error(self.shared.failure()))?;
        if self.shared.has_failed.load(Ordering::Acquire) {
            return Err(self.shared.publication_error(self.shared.failure()));
        }
        result
    }

    fn reserve_owner(&self) -> Result<u64, OutputFailure> {
        if self.shared.has_failed.load(Ordering::Acquire)
            || self.shared.is_stopping.load(Ordering::Acquire)
        {
            return Err(self.shared.failure());
        }
        let mut current = self.shared.next_owner.load(Ordering::Relaxed);
        loop {
            let next = current.checked_add(1).ok_or_else(|| {
                OutputFailure::new(None, "setup", "output owner identity overflow")
            })?;
            match self.shared.next_owner.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(current),
                Err(actual) => current = actual,
            }
        }
    }

    /// Transfer a lane constructed at its existing pre-traffic setup boundary.
    /// Constructor IO/errors remain synchronous there; active record IO does not.
    pub fn adopt_native(
        &self,
        lane: RecordArtifactLane,
        metrics: MetricsConfig,
    ) -> Result<OutputProducer, OutputFailure> {
        let has_records_writer = lane.has_records_writer();
        self.adopt(
            Writer::Native {
                lane: Box::new(lane),
                metrics,
            },
            OutputKind::Native,
            has_records_writer,
        )
    }

    /// Adopt already-authorized, root/collision/scratch-validated capabilities.
    /// No fallible IO remains at installation: FIFO puts this owned spool before
    /// any record or close command, without blocking synchronous worker setup.
    pub fn adopt_selected(
        &self,
        spool: SelectedOutputsSpool,
        metrics: MetricsConfig,
        wall_clock: Option<OutputsWallClock>,
    ) -> Result<OutputProducer, OutputFailure> {
        self.adopt(
            Writer::Selected {
                spool,
                metrics,
                wall_clock,
            },
            OutputKind::Selected,
            false,
        )
    }

    fn adopt(
        &self,
        writer: Writer,
        kind: OutputKind,
        has_records_writer: bool,
    ) -> Result<OutputProducer, OutputFailure> {
        let owner = self.reserve_owner()?;
        self.sender
            .send(Command::Adopt {
                owner,
                writer: Box::new(writer),
            })
            .map_err(|_| self.shared.failure())?;
        self.dispatch_inline();
        Ok(OutputProducer {
            owner,
            kind,
            has_records_writer,
            shared: self.shared.clone(),
            inline: self.inline.clone(),
            state: Rc::new(RefCell::new(ProducerState {
                sender: Some(self.sender.clone()),
                accepted: 0,
                identities: blake3::Hasher::new(),
            })),
        })
    }
}

struct ProducerState {
    sender: Option<mpsc::UnboundedSender<Command>>,
    accepted: u64,
    identities: blake3::Hasher,
}

/// Reactor-local revocable producer; clones share the same close/sequence gate.
#[derive(Clone)]
pub struct OutputProducer {
    owner: u64,
    kind: OutputKind,
    has_records_writer: bool,
    shared: Arc<Shared>,
    inline: Option<Arc<Mutex<InlineWriter>>>,
    state: Rc<RefCell<ProducerState>>,
}

fn identity(hasher: &mut blake3::Hasher, id: AcceptedRecordId) {
    hasher.update(&id.sequence.to_le_bytes());
    hasher.update(id.uuid.as_bytes());
}

impl OutputProducer {
    /// Whether this producer's run has a records JSONL lane; fixed at lane adoption.
    pub fn has_records_writer(&self) -> bool {
        self.has_records_writer
    }

    /// No caller may invoke this until its existing per-turn authority check passed.
    /// Selected-only text is moved out synchronously, even if delivery is rejected.
    pub fn submit_selected(
        &self,
        captured: &mut CapturedRecord,
    ) -> Result<AcceptedRecordId, Box<RejectedRecord>> {
        let snapshot = CapturedRecord {
            uuid: captured.uuid,
            x_correlation_id: captured.x_correlation_id.clone(),
            output: captured.output.take_selected_capture(),
            raw: None,
            ingest: captured.ingest.clone(),
        };
        let record = QueuedRecord {
            captured: snapshot,
            values: None,
        };
        if self.kind != OutputKind::Selected {
            return Err(record.reject(OutputFailure::new(
                Some(self.owner),
                "submission",
                "selected capture submitted to a native output owner",
            )));
        }
        self.enqueue(record)
    }

    /// Transfer one native capture and its optional authoritative row projection.
    pub fn submit(
        &self,
        captured: CapturedRecord,
        values: Option<RecordMetricValues>,
    ) -> Result<AcceptedRecordId, Box<RejectedRecord>> {
        let record = QueuedRecord { captured, values };
        if self.kind != OutputKind::Native {
            return Err(record.reject(OutputFailure::new(
                Some(self.owner),
                "submission",
                "native capture submitted to a selected output owner",
            )));
        }
        self.enqueue(record)
    }

    #[expect(
        clippy::unreachable,
        reason = "invariant: a failed send returns the Record command built just above"
    )]
    pub fn enqueue(&self, record: QueuedRecord) -> Result<AcceptedRecordId, Box<RejectedRecord>> {
        let mut state = self.state.borrow_mut();
        let failure = if self.shared.has_failed.load(Ordering::Acquire)
            || self.shared.is_stopping.load(Ordering::Acquire)
        {
            Some(self.shared.failure())
        } else if state.sender.is_none() {
            Some(OutputFailure::new(
                Some(self.owner),
                "submission",
                "output owner is closed",
            ))
        } else {
            None
        };
        if let Some(failure) = failure {
            return Err(record.reject(failure));
        }
        let Some(next) = state.accepted.checked_add(1) else {
            return Err(record.reject(OutputFailure::new(
                Some(self.owner),
                "submission",
                "output sequence overflow",
            )));
        };
        let id = AcceptedRecordId {
            owner: self.owner,
            sequence: state.accepted,
            uuid: record.captured.uuid,
        };
        let Some(sender) = &state.sender else {
            return Err(record.reject(OutputFailure::new(
                Some(self.owner),
                "submission",
                "output owner is closed",
            )));
        };
        let charge = match PayloadCharge::new(self.shared.clone(), record.retained_payload_bytes())
        {
            Ok(charge) => charge,
            Err(failure) => {
                self.shared.fail(failure.clone());
                return Err(record.reject(failure));
            }
        };
        let command = Command::Record {
            id,
            payload: ChargedRecord {
                record: Box::new(record),
                charge,
            },
        };
        if let Err(error) = sender.send(command) {
            let failure = self.shared.failure();
            self.shared.fail(failure.clone());
            if let Command::Record { payload, .. } = error.0 {
                let ChargedRecord { record, charge } = payload;
                drop(charge);
                return Err((*record).reject(failure));
            }
            unreachable!("record send returned a different command");
        }
        state.accepted = next;
        identity(&mut state.identities, id);
        if let Err(failure) = increment_commands(&self.shared.accepted_record_commands) {
            self.shared.fail(failure);
        }
        drop(state);
        dispatch_inline(&self.inline, &self.shared);
        Ok(id)
    }

    /// Fail run-wide output authority, including already-drained capabilities.
    /// This cannot undo a filesystem commit or acknowledge durability.
    pub fn abort(&self) -> PublicationAbort {
        let outcome = self.shared.publication.revoke();
        self.shared.fail(OutputFailure::new(
            Some(self.owner),
            "revocation",
            "output owner was revoked",
        ));
        outcome
    }

    /// Copy one guarded stopped shard on the same writer and acknowledge intake.
    pub async fn absorb_selected(
        &self,
        source: DrainedOutput,
    ) -> Result<OutputReceipt, OutputFailure> {
        let mut custody = OperationCustody::new(self.shared.clone(), "intake");
        let sender = self.state.borrow().sender.clone().ok_or_else(|| {
            self.shared.failed(OutputFailure::new(
                Some(self.owner),
                "intake",
                "selected coordinator is closed",
            ))
        })?;
        let (complete, wait) = oneshot::channel();
        sender
            .send(Command::AbsorbSelected {
                owner: self.owner,
                source: Box::new(source),
                complete,
            })
            .map_err(|_| self.shared.failure())?;
        dispatch_inline(&self.inline, &self.shared);
        let result = wait.await.map_err(|_| self.shared.failure());
        custody.is_resolved = true;
        result?
    }

    /// Synchronous close-and-transfer. Safe during worker Drop; never waits for IO.
    pub fn close(&self) -> Result<PendingOutputDrain, OutputFailure> {
        let mut state = self.state.borrow_mut();
        let sender = state.sender.take().ok_or_else(|| {
            OutputFailure::new(Some(self.owner), "close", "output owner is already closed")
        })?;
        let (complete, wait) = oneshot::channel();
        let accepted = state.accepted;
        let digest = *state.identities.finalize().as_bytes();
        sender
            .send(Command::Close {
                owner: self.owner,
                complete,
            })
            .map_err(|_| self.shared.failure())?;
        Ok(PendingOutputDrain {
            owner: self.owner,
            accepted,
            digest,
            wait: Some(wait),
            is_resolved: false,
            shared: self.shared.clone(),
            inline: self.inline.clone(),
        })
    }
}

impl Drop for OutputProducer {
    fn drop(&mut self) {
        if Rc::strong_count(&self.state) == 1
            && let Some(sender) = self.state.borrow_mut().sender.take()
        {
            self.shared.fail(OutputFailure::new(
                Some(self.owner),
                "close",
                "last output producer dropped without drain custody",
            ));
            let (complete, _) = oneshot::channel();
            let _ = sender.send(Command::Close {
                owner: self.owner,
                complete,
            });
        }
    }
}

/// Sendable custody for a closed owner. Graph census transfers this, not a fake spool.
pub struct PendingOutputDrain {
    owner: u64,
    accepted: u64,
    digest: [u8; 32],
    wait: Option<oneshot::Receiver<DrainResult>>,
    is_resolved: bool,
    shared: Arc<Shared>,
    inline: Option<Arc<Mutex<InlineWriter>>>,
}

impl PendingOutputDrain {
    pub async fn drain(mut self) -> DrainResult {
        let Some(wait) = self.wait.take() else {
            return Err(Box::new(OutputDrainError {
                failure: self.shared.failure(),
                receipt: None,
            }));
        };
        dispatch_inline(&self.inline, &self.shared);
        let received = wait.await;
        self.is_resolved = true;
        let result = received.map_err(|_| OutputDrainError {
            failure: self.shared.failure(),
            receipt: None,
        })?;
        let receipt = match &result {
            Ok(done) => &done.receipt,
            Err(error) => {
                if let Some(receipt) = &error.receipt {
                    receipt
                } else {
                    return result;
                }
            }
        };
        if receipt.owner != self.owner
            || receipt.accepted_records != self.accepted
            || receipt.identity_digest != self.digest
        {
            let failure = OutputFailure::new(
                Some(self.owner),
                "coverage",
                "output acceptance identities do not match drained coverage",
            );
            self.shared.fail(failure.clone());
            return Err(Box::new(OutputDrainError {
                failure,
                receipt: Some(receipt.clone()),
            }));
        }
        if result.is_ok() && self.shared.has_failed.load(Ordering::Acquire) {
            return Err(Box::new(OutputDrainError {
                failure: self.shared.failure(),
                receipt: Some(receipt.clone()),
            }));
        }
        result
    }
}

impl Drop for PendingOutputDrain {
    fn drop(&mut self) {
        if !self.is_resolved {
            self.shared.fail(OutputFailure::new(
                Some(self.owner),
                "drain",
                "output drain custody dropped before reconciliation",
            ));
        }
    }
}

/// Cancellation loses acknowledgement custody, never the actual publication fact.
struct OperationCustody {
    shared: Arc<Shared>,
    stage: &'static str,
    is_resolved: bool,
}

impl OperationCustody {
    fn new(shared: Arc<Shared>, stage: &'static str) -> Self {
        Self {
            shared,
            stage,
            is_resolved: false,
        }
    }
}

impl Drop for OperationCustody {
    fn drop(&mut self) {
        if !self.is_resolved {
            self.shared.fail(OutputFailure::new(
                None,
                self.stage,
                "output operation acknowledgement custody dropped",
            ));
        }
    }
}

// Field order reclaims the complete payload before its backlog charge, including
// unwinding and commands skipped after an earlier writer failure.
struct ChargedRecord {
    record: Box<QueuedRecord>,
    charge: PayloadCharge,
}

enum Command {
    AbsorbSelected {
        owner: u64,
        source: Box<DrainedOutput>,
        complete: oneshot::Sender<Result<OutputReceipt, OutputFailure>>,
    },
    PublishSelected {
        source: Box<DrainedOutput>,
        root: Arc<PreparedResultsRoot>,
        relative: PathBuf,
        complete: oneshot::Sender<PublicationResult>,
    },
    Adopt {
        owner: u64,
        // Setup-only allocation keeps every queued record command compact.
        writer: Box<Writer>,
    },
    Record {
        id: AcceptedRecordId,
        payload: ChargedRecord,
    },
    Close {
        owner: u64,
        complete: oneshot::Sender<DrainResult>,
    },
    Shutdown,
    #[cfg(any(test, feature = "test-util"))]
    FailNextWrite,
    #[cfg(test)]
    RenderSelected {
        selected: Box<StoppedSelectedOutput>,
        complete: oneshot::Sender<Result<Vec<u8>, OutputFailure>>,
    },
    #[cfg(any(test, feature = "test-util"))]
    Gate {
        entered: oneshot::Sender<std::thread::ThreadId>,
        release: std::sync::mpsc::Receiver<bool>,
    },
}

enum Writer {
    Native {
        lane: Box<RecordArtifactLane>,
        metrics: MetricsConfig,
    },
    Selected {
        spool: SelectedOutputsSpool,
        metrics: MetricsConfig,
        wall_clock: Option<OutputsWallClock>,
    },
}

struct Owner {
    writer: Writer,
    receipt: OutputReceipt,
    identities: blake3::Hasher,
    #[cfg(any(test, feature = "test-util"))]
    fails_next_write: bool,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativePublicationTestPoint {
    BeforeAuthorize,
    AfterAuthorize,
}

#[cfg(test)]
struct NativePublicationTestGate {
    entered: oneshot::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

#[cfg(test)]
fn native_publication_gate_for_test(
    shared: &Arc<Shared>,
    point: NativePublicationTestPoint,
) -> (oneshot::Receiver<()>, std::sync::mpsc::Sender<()>) {
    let (entered, wait) = oneshot::channel();
    let (release, receiver) = std::sync::mpsc::channel();
    *shared
        .native_publication_gate
        .lock()
        .expect("native publication gate lock") = Some((
        point,
        NativePublicationTestGate {
            entered,
            release: receiver,
        },
    ));
    (wait, release)
}

#[cfg(test)]
fn wait_native_publication_gate(
    shared: &Arc<Shared>,
    point: NativePublicationTestPoint,
) -> Result<()> {
    let gate = {
        let mut slot = shared
            .native_publication_gate
            .lock()
            .expect("native publication gate lock");
        if slot
            .as_ref()
            .is_some_and(|(configured, _)| *configured == point)
        {
            slot.take().map(|(_, gate)| gate)
        } else {
            None
        }
    };
    if let Some(gate) = gate {
        let _ = gate.entered.send(());
        gate.release
            .recv()
            .context("native publication test controller dropped")?;
    }
    Ok(())
}

impl Owner {
    fn record(
        &mut self,
        id: AcceptedRecordId,
        captured: &mut CapturedRecord,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            id.sequence == self.receipt.accepted_records && id.uuid == captured.uuid,
            "output acceptance sequence or request identity is invalid"
        );
        self.receipt.accepted_records += 1;
        identity(&mut self.identities, id);
        Ok(())
    }

    fn write(
        &mut self,
        captured: &mut CapturedRecord,
        values: Option<&RecordMetricValues>,
    ) -> anyhow::Result<()> {
        #[cfg(any(test, feature = "test-util"))]
        if std::mem::take(&mut self.fails_next_write) {
            return Err(std::io::Error::other("injected output writer IO failure").into());
        }
        match &mut self.writer {
            Writer::Native { lane, metrics } => {
                let result = lane.write_with_record_values(captured, metrics, values);
                let rows = match &result {
                    Ok(rows) => *rows,
                    Err(error) => error.rows,
                };
                let total = &mut self.receipt.native_rows;
                total.records += rows.records;
                total.raw += rows.raw;
                total.csv += rows.csv;
                total.outputs += rows.outputs;
                total.parquet += rows.parquet;
                total.records_filtered += rows.records_filtered;
                total.csv_filtered += rows.csv_filtered;
                total.parquet_filtered += rows.parquet_filtered;
                result?;
            }
            Writer::Selected {
                spool,
                metrics,
                wall_clock,
            } => {
                spool.append_record(captured, metrics, wall_clock.as_ref())?;
                if captured.ingest.phase == Phase::Profiling {
                    self.receipt.selected_rows += 1;
                } else {
                    self.receipt.selected_filtered += 1;
                }
            }
        }
        self.receipt.processed_records += 1;
        Ok(())
    }

    fn finish(mut self, shared: &Arc<Shared>) -> DrainResult {
        let _panic_signal = PanicSignal(shared);
        self.receipt.identity_digest = *self.identities.finalize().as_bytes();
        if shared.has_failed.load(Ordering::Acquire) {
            return Err(Box::new(OutputDrainError {
                failure: shared.failure(),
                receipt: Some(self.receipt),
            }));
        }
        let finish = match &mut self.writer {
            Writer::Native { lane, .. } => lane.finish_with_authorization(|| {
                #[cfg(test)]
                wait_native_publication_gate(shared, NativePublicationTestPoint::BeforeAuthorize)?;
                anyhow::ensure!(
                    !shared.has_failed.load(Ordering::Acquire),
                    "native outputs publication revoked before commit"
                );
                #[cfg(test)]
                wait_native_publication_gate(shared, NativePublicationTestPoint::AfterAuthorize)?;
                Ok(())
            }),
            Writer::Selected { spool, .. } => spool.stop_processor(),
        };
        if let Err(error) = finish {
            let failure = OutputFailure::new(Some(self.receipt.owner), "finish", error.to_string());
            shared.fail(failure.clone());
            return Err(Box::new(OutputDrainError {
                failure,
                receipt: Some(self.receipt),
            }));
        }
        let selected = match self.writer {
            Writer::Native { .. } => {
                self.receipt.is_flushed = true;
                None
            }
            Writer::Selected { spool, .. } => {
                let custody = SelectedCustody::new(shared.clone(), spool.has_fragment());
                Some(StoppedSelectedOutput {
                    spool,
                    shared: shared.clone(),
                    receipt: self.receipt.clone(),
                    custody,
                })
            }
        };
        if shared.has_failed.load(Ordering::Acquire) {
            return Err(Box::new(OutputDrainError {
                failure: shared.failure(),
                receipt: Some(self.receipt),
            }));
        }
        Ok(DrainedOutput {
            receipt: self.receipt,
            selected,
        })
    }
}

struct PanicSignal<'a>(&'a Shared);

impl Drop for PanicSignal<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.publication.mark_panicked();
            self.0.fail(OutputFailure::new(
                None,
                "panic",
                "ordinary output worker panicked",
            ));
        }
    }
}

struct InlineWriter {
    receiver: mpsc::UnboundedReceiver<Command>,
    owners: HashMap<u64, Owner>,
    is_stopped: bool,
    is_run_writer: bool,
}

impl InlineWriter {
    fn dispatch(&mut self, shared: &Arc<Shared>) {
        if self.is_stopped {
            return;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let _panic_signal = PanicSignal(shared);
            while let Ok(command) = self.receiver.try_recv() {
                if !process_command(command, &mut self.owners, shared) {
                    reconcile_writer_shutdown(&self.owners, shared, self.is_run_writer);
                    self.is_stopped = true;
                    break;
                }
            }
        }));
        if result.is_err() {
            self.is_stopped = true;
        }
        if self.is_stopped {
            self.receiver.close();
            while self.receiver.try_recv().is_ok() {}
            self.owners.clear();
        }
    }
}

fn dispatch_inline(inline: &Option<Arc<Mutex<InlineWriter>>>, shared: &Arc<Shared>) {
    if let Some(inline) = inline {
        match inline.lock() {
            Ok(mut writer) => writer.dispatch(shared),
            Err(_) => shared.fail(OutputFailure::new(
                None,
                "panic",
                "inline output processor lock poisoned",
            )),
        }
    }
}

fn run_writer(mut receiver: mpsc::UnboundedReceiver<Command>, shared: &Arc<Shared>) {
    // Signal before unwinding drops pending acknowledgements and owned payloads.
    let _panic_signal = PanicSignal(shared);
    let mut owners = HashMap::<u64, Owner>::new();
    while let Some(command) = receiver.blocking_recv() {
        if !process_command(command, &mut owners, shared) {
            break;
        }
    }
    reconcile_shutdown(&owners, shared);
}

fn process_command(
    command: Command,
    owners: &mut HashMap<u64, Owner>,
    shared: &Arc<Shared>,
) -> bool {
    match command {
        #[cfg(any(test, feature = "test-util"))]
        Command::FailNextWrite => {
            for owner in owners.values_mut() {
                owner.fails_next_write = true;
            }
        }
        Command::AbsorbSelected {
            owner,
            source,
            complete,
        } => {
            let result = absorb_selected(owner, *source, owners, shared);
            if let Err(failure) = &result {
                shared.fail(failure.clone());
            }
            if complete.send(result).is_err() {
                shared.fail(OutputFailure::new(
                    Some(owner),
                    "intake",
                    "selected intake receiver dropped",
                ));
            }
        }
        Command::PublishSelected {
            source,
            root,
            relative,
            complete,
        } => {
            let result = publish_selected(*source, &root, &relative, shared);
            if let Err(error) = &result {
                shared.fail(error.failure.clone());
            }
            if complete.send(result).is_err() {
                shared.fail(OutputFailure::new(
                    None,
                    "publication",
                    "selected publication receiver dropped",
                ));
            }
        }
        Command::Adopt { owner, writer } => {
            owners.insert(
                owner,
                Owner {
                    writer: *writer,
                    receipt: OutputReceipt {
                        owner,
                        ..Default::default()
                    },
                    identities: blake3::Hasher::new(),
                    #[cfg(any(test, feature = "test-util"))]
                    fails_next_write: false,
                },
            );
        }
        Command::Record { id, mut payload } => {
            if let Some(owner) = owners.get_mut(&id.owner) {
                let QueuedRecord { captured, values } = payload.record.as_mut();
                let result = owner.record(id, captured).and_then(|()| {
                    if shared.has_failed.load(Ordering::Acquire) {
                        Ok(())
                    } else {
                        owner.write(captured, values.as_ref())?;
                        increment_commands(&shared.processed_record_commands)?;
                        Ok(())
                    }
                });
                if let Err(error) = result {
                    let mut failure =
                        OutputFailure::new(Some(id.owner), "write", error.to_string());
                    failure.record = Some(id);
                    shared.fail(failure);
                }
            } else {
                shared.fail(OutputFailure::new(
                    Some(id.owner),
                    "delivery",
                    "record reached a missing or closed output owner",
                ));
            }
            drop(payload);
        }
        Command::Close { owner, complete } => {
            let result = owners
                .remove(&owner)
                .map(|owner| owner.finish(shared))
                .unwrap_or_else(|| {
                    Err(Box::new(OutputDrainError {
                        failure: OutputFailure::new(
                            Some(owner),
                            "close",
                            "output owner is missing",
                        ),
                        receipt: None,
                    }))
                });
            if complete.send(result).is_err() {
                shared.fail(OutputFailure::new(
                    Some(owner),
                    "drain",
                    "output completion receiver was dropped",
                ));
            }
        }
        Command::Shutdown => return false,
        #[cfg(test)]
        Command::RenderSelected { selected, complete } => {
            let mut bytes = Vec::new();
            let result = (*selected).render_for_test(&mut bytes).map(|()| bytes);
            let _ = complete.send(result);
        }
        #[cfg(any(test, feature = "test-util"))]
        Command::Gate { entered, release } => {
            let _ = entered.send(std::thread::current().id());
            assert!(
                !release.recv().unwrap_or(false),
                "injected output worker panic"
            );
        }
    }
    true
}

fn selected_source(
    source: DrainedOutput,
    shared: &Arc<Shared>,
) -> Result<StoppedSelectedOutput, OutputFailure> {
    let selected = source.selected.ok_or_else(|| {
        shared.failed(OutputFailure::new(
            Some(source.receipt.owner),
            "coverage",
            "native drain supplied as selected output",
        ))
    })?;
    if !Arc::ptr_eq(&selected.shared, shared) || selected.receipt != source.receipt {
        return Err(shared.failed(OutputFailure::new(
            Some(source.receipt.owner),
            "coverage",
            "selected drain authority or receipt mismatch",
        )));
    }
    selected.ensure_live()?;
    if source.receipt.accepted_records != source.receipt.processed_records {
        return Err(shared.failed(OutputFailure::new(
            Some(source.receipt.owner),
            "coverage",
            "selected drain has incomplete processing coverage",
        )));
    }
    Ok(selected)
}

fn absorb_selected(
    owner: u64,
    source: DrainedOutput,
    owners: &mut HashMap<u64, Owner>,
    shared: &Arc<Shared>,
) -> Result<OutputReceipt, OutputFailure> {
    let _panic_signal = PanicSignal(shared);
    let mut source = selected_source(source, shared)?;
    let target = owners.get_mut(&owner).ok_or_else(|| {
        shared.failed(OutputFailure::new(
            Some(owner),
            "intake",
            "selected coordinator is missing or closed",
        ))
    })?;
    let Writer::Selected { spool, .. } = &mut target.writer else {
        return Err(shared.failed(OutputFailure::new(
            Some(owner),
            "intake",
            "selected shard supplied to a native owner",
        )));
    };
    spool.absorb(source.spool).map_err(|error| {
        shared.failed(OutputFailure::new(Some(owner), "intake", error.to_string()))
    })?;
    target.receipt.absorbed.push(source.receipt.clone());
    source.custody.resolve();
    Ok(source.receipt)
}

fn publish_selected(
    source: DrainedOutput,
    root: &PreparedResultsRoot,
    relative: &std::path::Path,
    shared: &Arc<Shared>,
) -> PublicationResult {
    let _panic_signal = PanicSignal(shared);
    let mut source =
        selected_source(source, shared).map_err(|failure| shared.publication_error(failure))?;
    if !source
        .has_fragment()
        .map_err(|failure| shared.publication_error(failure))?
    {
        shared.publication.skip_empty().map_err(|error| {
            shared.publication_error(OutputFailure::new(None, "publication", error.to_string()))
        })?;
        source.custody.resolve();
        return Ok(None);
    }
    let mut high_water = None;
    let path = root
        .publish_selected_artifact_stream(relative, &shared.publication, |writer| {
            high_water = Some(source.spool.finish(writer)?);
            Ok(())
        })
        .map_err(|error| {
            shared.publication_error(OutputFailure::new(
                None,
                "publication",
                format!("{error:#}"),
            ))
        })?;
    let high_water = high_water.ok_or_else(|| {
        shared.publication_error(OutputFailure::new(
            None,
            "publication",
            "selected serialization supplied no completion coverage",
        ))
    })?;
    let receipt = SelectedPublicationReceipt {
        high_water,
        coverage: source.receipt,
        path,
        status: shared.publication.status(),
        has_directory_sync: cfg!(unix),
    };
    *shared
        .published
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(receipt.clone());
    source.custody.resolve();
    if shared.has_failed.load(Ordering::Acquire) {
        return Err(shared.publication_error(shared.failure()));
    }
    Ok(Some(receipt))
}

fn reconcile_shutdown(owners: &HashMap<u64, Owner>, shared: &Arc<Shared>) {
    reconcile_writer_shutdown(owners, shared, true);
}

fn reconcile_writer_shutdown(
    owners: &HashMap<u64, Owner>,
    shared: &Arc<Shared>,
    is_run_writer: bool,
) {
    if is_run_writer && shared.pending_selected.load(Ordering::Acquire) != 0 {
        shared.fail(OutputFailure::new(
            None,
            "shutdown",
            "stopped selected capabilities remain unreconciled",
        ));
    }
    if !owners.is_empty() {
        shared.fail(OutputFailure::new(
            None,
            "shutdown",
            "output owners remain unclosed; coverage is incomplete",
        ));
    }
}

#[cfg(test)]
mod tests;

/// Already-resolved artifact paths for the streaming per-record lane.
///
/// The caller derives these: the single-thread path resolves them against the
/// run artifact directory, and each sharded worker derives its own per-shard
/// temp path. Only the lane construction is shared.
#[derive(Clone, Debug, Default)]
pub struct RecordLanePaths {
    /// Final `records.jsonl` destination with the run-origin wall-clock mapping
    /// its rich `trace_data` projection needs. The caller derives
    /// the mapping via `PreparedNativeSidecarResources::records_wall_clock`.
    pub records: Option<aiperf_results::records::RecordArtifact>,
    /// Final `raw.jsonl` destination with the run-origin wall-clock mapping
    /// its metadata epoch timestamps need.
    pub raw: Option<aiperf_results::records::RecordArtifact>,
    /// Final per-record CSV destination.
    pub records_csv: Option<PathBuf>,
    /// Final per-record Parquet destination.
    pub records_parquet: Option<aiperf_results::records::RecordArtifact>,
    /// Final `outputs.json` destination with its run-origin wall-clock mapping.
    pub outputs: Option<aiperf_results::records::OutputsArtifact>,
    /// Whether per-record artifacts include transport-timing trace columns.
    pub include_trace: bool,
}

impl RecordLanePaths {
    /// Construct and adopt a streaming lane on its actual owner before traffic.
    pub fn open(
        &self,
        is_exact_fold: bool,
        is_selected: bool,
        metrics: &MetricsConfig,
        contract: aiperf_core::model::report::profile_contract::ProfileArtifactContract,
        output: Option<&super::output_worker::OutputWorkerHandle>,
    ) -> Result<Option<super::output_worker::OutputProducer>> {
        if !is_exact_fold {
            return Ok(None);
        }
        RecordArtifactLane::new(
            self.records.clone(),
            self.raw.clone(),
            self.records_csv.clone(),
            self.records_parquet.clone(),
            if is_selected {
                None
            } else {
                self.outputs.clone()
            },
            self.include_trace,
            aiperf_core::model::metrics::RecordMetricPolicy::of(metrics),
            contract,
        )?
        .map(|lane| {
            output
                .context("hot native record lane lacks its run-owned output worker")?
                .adopt_native(lane, metrics.clone())
                .map_err(Into::into)
        })
        .transpose()
    }
}
