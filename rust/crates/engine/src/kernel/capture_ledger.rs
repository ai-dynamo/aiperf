// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private, loss-accounted accepted-UUID and disposition ledger.
//!
//! This module is the
//! body-free writer over an already-granted, already-validated descriptor; the
//! grant and binding validation belong to the native CLI.
//!
//! Stream closure proves only producer closure and delivery. A consumer must
//! independently reconcile UUIDs and dispositions against public records; a
//! footer or a terminal status never establishes HTTP EOF or parser success.
//!
//! An ordinary profile constructs nothing here: without an entered
//! [`LedgerScope`] no producer exists and no fact is ever built.
//!
//! The fact vocabulary and the [`LedgerSink`] seam the scheduling runtime
//! reports through are `aiperf_workloads::scheduling::ledger_facts`; this
//! module owns only the writer thread, its bounded queue and the thread-local
//! scope, and [`LedgerProducer`] is the engine's sink.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::{fs::File, io::Write};

use aiperf_core::host_probe::process_memory::KernelProcessIdentity;
use aiperf_workloads::scheduling::ledger_facts::{LedgerFact, LedgerSink};
use crossbeam_channel::{Receiver, Sender, bounded};
use serde::Serialize;

/// Ledger stream schema identifier, written in the header.
pub const LEDGER_SCHEMA_VERSION: &str = "aiperf.private-disposition-ledger.v1";

const QUEUE_CAPACITY: usize = 65_536;

/// The launch binding validated by the native parent and engine.
///
/// The CLI constructs this only after every launch-binding check has
/// passed; `arm` and `launch_receipt_id` remain opaque external labels.
#[derive(Clone, Debug, Serialize)]
pub struct LedgerBinding {
    /// The run's resolved benchmark identifier.
    pub benchmark_id: String,
    /// Trial/arm namespace owned by the external proof harness.
    pub arm: String,
    /// External launch receipt identifier; not a self-attested revision.
    pub launch_receipt_id: String,
    /// SHA-256 of the complete executable bytes both processes ran.
    pub executable_sha256: String,
    /// The native parent the launcher attested and the parent confirmed.
    pub launcher_attested_process: KernelProcessIdentity,
    /// This engine process, observed at adoption.
    pub engine_process: KernelProcessIdentity,
}

#[derive(Debug, Serialize)]
struct SequencedFact {
    sequence: u64,
    #[serde(flatten)]
    fact: LedgerFact,
}

#[derive(Default)]
struct DeliveryState {
    attempted: AtomicU64,
    lost: AtomicU64,
    overflowed: AtomicBool,
    owner_closed: AtomicBool,
}

/// Coordinator-local producer; every clone extends the closure barrier.
///
/// Deliberately not `Send`: enqueue order and sequence order have one issuer.
#[derive(Clone)]
pub struct LedgerProducer {
    sender: Sender<SequencedFact>,
    state: Arc<DeliveryState>,
    local: PhantomData<Rc<()>>,
}

impl LedgerSink for LedgerProducer {
    /// Try to retain one fact without waiting for the writer or changing a run.
    ///
    /// False is a proof-delivery failure, not a benchmark or transport error.
    fn observe(&self, fact: LedgerFact) -> bool {
        // Every clone is `!Send`, so one thread performs every update; the
        // writer thread only reads these counters after producer EOF.
        let previous = self.state.attempted.load(Ordering::Relaxed);
        let Some(sequence) = previous.checked_add(1) else {
            self.state.overflowed.store(true, Ordering::Relaxed);
            return false;
        };
        self.state.attempted.store(sequence, Ordering::Relaxed);
        let sent = self.sender.try_send(SequencedFact { sequence, fact });
        if sent.is_err() {
            // Bounded by `attempted`, itself checked above, so it cannot wrap.
            self.state.lost.fetch_add(1, Ordering::Relaxed);
        }
        sent.is_ok()
    }
}

/// Delivery facts from a successfully flushed stream, not acceptance.
#[derive(Debug, Serialize)]
pub struct LedgerCompletion {
    /// Explicit owner close, every producer closed and every fact written.
    pub stream_complete: bool,
    /// Explicit finish, distinct from an owner's implicit drop during failure.
    pub owner_closed: bool,
    /// Sequence exhaustion invalidated delivery without wrapping identifiers.
    pub sequence_overflowed: bool,
    /// Attempted facts, including queue loss.
    pub attempted: u64,
    /// Facts actually written.
    pub written: u64,
    /// Explicit enqueue loss, independent of benchmark counters.
    pub lost: u64,
    /// Written `phase_attached` facts; zero means no phase was attested.
    pub phases_attached: u64,
    /// Written accepted-credit facts; equal counts are not identity proof.
    pub accepted: u64,
    /// Written final-disposition facts; reconcile their UUIDs independently.
    pub dispositions: u64,
}

/// Why the writer produced no successful footer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LedgerWriteError {
    /// Serializing or writing a row failed.
    #[error("private disposition ledger write failed")]
    Write,
    /// The final flush failed.
    #[error("private disposition ledger flush failed")]
    Flush,
}

/// Owned writer lifetime, created only for an explicitly granted sink.
pub struct CaptureLedger {
    producer: LedgerProducer,
    completion: std::sync::mpsc::Receiver<Result<LedgerCompletion, LedgerWriteError>>,
}

/// The owner's bounded view of the writer's end.
#[derive(Debug)]
pub enum LedgerClose {
    /// The writer flushed a footer; inspect `stream_complete`.
    Delivered(LedgerCompletion),
    /// A row write or the final flush failed; no success footer exists.
    WriteFailed(LedgerWriteError),
    /// The deadline passed first, typically because a producer survived.
    TimedOut,
    /// The writer thread ended without reporting.
    WriterLost,
}

impl CaptureLedger {
    /// Start a finite nonblocking writer over a granted, validated descriptor.
    ///
    /// No path is opened here. No body, header, URL, provider error or
    /// credential is representable in the fact vocabulary.
    ///
    /// # Errors
    ///
    /// Fails only when the writer thread cannot be spawned.
    pub fn start(file: File, binding: LedgerBinding) -> std::io::Result<Self> {
        let (sender, receiver) = bounded(QUEUE_CAPACITY);
        let state = Arc::new(DeliveryState::default());
        let writer_state = state.clone();
        let (done, completion) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("capture-ledger".into())
            .spawn(move || {
                let mut writer = std::io::BufWriter::new(file);
                let result = write_stream(&mut writer, &binding, &receiver, &writer_state);
                let _ = done.send(result);
            })?;
        Ok(Self {
            producer: LedgerProducer {
                sender,
                state,
                local: PhantomData,
            },
            completion,
        })
    }

    /// Install this ledger for scheduled phases built on this thread.
    ///
    /// The scope borrows the ledger, so [`Self::close`] cannot run while a
    /// scope still holds its producer.
    #[must_use]
    pub fn enter_scope(&self) -> LedgerScope<'_> {
        SCOPED.with(|scoped| *scoped.borrow_mut() = Some(self.producer.clone()));
        LedgerScope {
            _ledger: PhantomData,
        }
    }

    /// Close the owner's producer and expose the writer's eventual completion.
    ///
    /// Every enrolled producer must also drop. The caller bounds its wait;
    /// missing completion never implies success and must not suppress normal
    /// benchmark artifacts or alter their accounting.
    pub fn close(self) -> std::sync::mpsc::Receiver<Result<LedgerCompletion, LedgerWriteError>> {
        self.producer
            .state
            .owner_closed
            .store(true, Ordering::Release);
        drop(self.producer);
        self.completion
    }

    /// [`Self::close`], then wait at most `deadline` for the writer.
    pub fn close_and_wait(self, deadline: std::time::Duration) -> LedgerClose {
        match self.close().recv_timeout(deadline) {
            Ok(Ok(completion)) => LedgerClose::Delivered(completion),
            Ok(Err(error)) => LedgerClose::WriteFailed(error),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => LedgerClose::TimedOut,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => LedgerClose::WriterLost,
        }
    }
}

thread_local! {
    static SCOPED: RefCell<Option<LedgerProducer>> = const { RefCell::new(None) };
}

/// An entered ledger installation for the current thread.
pub struct LedgerScope<'a> {
    _ledger: PhantomData<(&'a CaptureLedger, Rc<()>)>,
}

impl Drop for LedgerScope<'_> {
    fn drop(&mut self) {
        SCOPED.with(|scoped| scoped.borrow_mut().take());
    }
}

/// A producer for the ledger installed on this thread, if any.
pub fn scoped_producer() -> Option<LedgerProducer> {
    SCOPED.with(|scoped| scoped.borrow().clone())
}

fn write_json_line(
    writer: &mut impl Write,
    value: &impl Serialize,
) -> Result<(), LedgerWriteError> {
    serde_json::to_writer(&mut *writer, value).map_err(|_| LedgerWriteError::Write)?;
    writer.write_all(b"\n").map_err(|_| LedgerWriteError::Write)
}

fn write_stream(
    writer: &mut impl Write,
    binding: &LedgerBinding,
    receiver: &Receiver<SequencedFact>,
    state: &DeliveryState,
) -> Result<LedgerCompletion, LedgerWriteError> {
    write_json_line(
        writer,
        &serde_json::json!({
            "kind": "header",
            "schema_version": LEDGER_SCHEMA_VERSION,
            "binding": binding,
            "clock_namespace": "injected_native_clock_ns",
            "capabilities": {
                "accepted_uuid": true,
                "cancellation_scope": true,
                "final_disposition": true,
                "body_eof": false,
                "parser_completion": false,
                "physical_disconnect": false,
                "worker_ack": false,
            },
            "identity_reconciliation": "consumer_required",
        }),
    )?;
    let mut written = 0_u64;
    let mut phases_attached = 0_u64;
    let mut accepted = 0_u64;
    let mut dispositions = 0_u64;
    for row in receiver {
        write_json_line(writer, &row)?;
        written += 1;
        match row.fact {
            LedgerFact::PhaseAttached { .. } => phases_attached += 1,
            LedgerFact::Accepted { .. } => accepted += 1,
            LedgerFact::Disposition { .. } => dispositions += 1,
            LedgerFact::CancellationIntent { .. } => {}
        }
    }
    // Channel EOF means every actual producer has dropped, not HTTP body EOF.
    let attempted = state.attempted.load(Ordering::Relaxed);
    let lost = state.lost.load(Ordering::Relaxed);
    let owner_closed = state.owner_closed.load(Ordering::Acquire);
    let sequence_overflowed = state.overflowed.load(Ordering::Relaxed);
    let result = LedgerCompletion {
        stream_complete: owner_closed && lost == 0 && written == attempted && !sequence_overflowed,
        owner_closed,
        sequence_overflowed,
        attempted,
        written,
        lost,
        phases_attached,
        accepted,
        dispositions,
    };
    write_json_line(
        writer,
        &serde_json::json!({"kind": "footer", "producers_closed": true, "delivery": result}),
    )?;
    writer.flush().map_err(|_| LedgerWriteError::Flush)?;
    Ok(result)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
    use aiperf_workloads::scheduling::ledger_facts::{
        CancellationScope, DispositionOrigin, RecordDisposition,
    };
    use uuid::Uuid;

    pub(crate) fn binding() -> LedgerBinding {
        let process = KernelProcessIdentity {
            pid: 7,
            boot_id: "00000000-0000-0000-0000-000000000000".into(),
            start_ticks: 11,
        };
        LedgerBinding {
            benchmark_id: "fixed-run".into(),
            arm: "native".into(),
            launch_receipt_id: "fixture".into(),
            executable_sha256: "0".repeat(64),
            launcher_attested_process: process.clone(),
            engine_process: process,
        }
    }

    pub(crate) fn rows(path: &std::path::Path) -> Vec<serde_json::Value> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn channel(capacity: usize) -> (LedgerProducer, Receiver<SequencedFact>, Arc<DeliveryState>) {
        let (sender, receiver) = bounded(capacity);
        let state = Arc::new(DeliveryState::default());
        (
            LedgerProducer {
                sender,
                state: state.clone(),
                local: PhantomData,
            },
            receiver,
            state,
        )
    }

    fn accepted(uuid: Uuid) -> LedgerFact {
        LedgerFact::Accepted {
            phase_index: 1,
            credit_id: 9,
            uuid,
            issued_clock_ns: 40,
            issuer_origin_clock_ns: 10,
        }
    }

    #[test]
    fn closed_metadata_stream_keeps_identity_and_never_claims_body_eof() {
        let (producer, receiver, state) = channel(4);
        let uuid = Uuid::from_u128(42);
        assert!(producer.observe(accepted(uuid)));
        assert!(producer.observe(LedgerFact::CancellationIntent {
            phase_index: 1,
            scope: CancellationScope::Phase
        }));
        assert!(producer.observe(LedgerFact::Disposition {
            phase_index: 1,
            uuid,
            disposition: RecordDisposition::Discarded,
            origin: DispositionOrigin::ReturnedCredit,
            terminal: Some(ReplayTerminalStatus::Canceled)
        }));
        drop(producer);
        let mut bytes = Vec::new();
        state.owner_closed.store(true, Ordering::Release);
        let result = write_stream(&mut bytes, &binding(), &receiver, &state).unwrap();
        assert!(result.stream_complete);
        assert_eq!(
            (
                result.attempted,
                result.written,
                result.accepted,
                result.dispositions
            ),
            (3, 3, 1, 1)
        );
        let rows: Vec<serde_json::Value> = std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0]["schema_version"], LEDGER_SCHEMA_VERSION);
        assert_eq!(rows[0]["capabilities"]["body_eof"], false);
        assert_eq!(rows[0]["capabilities"]["parser_completion"], false);
        assert_eq!(rows[0]["binding"]["engine_process"]["start_ticks"], 11);
        assert_eq!(rows[1]["uuid"], uuid.to_string());
        assert_eq!(rows[1]["sequence"], 1);
        assert_eq!(rows[2]["scope"], "phase");
        assert_eq!(rows[3]["uuid"], uuid.to_string());
        assert_eq!(rows[3]["terminal"], "canceled");
        assert_eq!(rows[3]["disposition"], "discarded");
        assert_eq!(rows[3]["origin"], "returned_credit");
        assert_eq!(rows[4]["producers_closed"], true);
    }

    #[test]
    fn owned_writer_flushes_the_real_file_after_all_producers_close() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let ledger = CaptureLedger::start(file.reopen().unwrap(), binding()).unwrap();
        {
            let _scope = ledger.enter_scope();
            let producer = scoped_producer().unwrap();
            assert!(producer.observe(accepted(Uuid::from_u128(42))));
        }
        assert!(scoped_producer().is_none());
        let result = ledger.close().recv().unwrap().unwrap();
        assert!(result.stream_complete);
        let rows = rows(file.path());
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1]["uuid"], Uuid::from_u128(42).to_string());
        assert_eq!(rows[2]["delivery"]["written"], 1);
        // A delivered accepted-only stream still requires identity reconciliation.
        assert_eq!(rows[2]["delivery"]["dispositions"], 0);
        assert_eq!(rows[2]["delivery"]["phases_attached"], 0);
        assert_eq!(rows[0]["identity_reconciliation"], "consumer_required");
    }

    #[test]
    fn surviving_producer_withholds_the_footer_until_it_drops() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let ledger = CaptureLedger::start(file.reopen().unwrap(), binding()).unwrap();
        let survivor = {
            let _scope = ledger.enter_scope();
            scoped_producer().unwrap()
        };
        let completion = ledger.close();
        assert!(matches!(
            completion.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        drop(survivor);
        let result = completion.recv().unwrap().unwrap();
        assert!(result.stream_complete);
    }

    #[test]
    fn bounded_close_reports_a_surviving_producer_as_incomplete() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let ledger = CaptureLedger::start(file.reopen().unwrap(), binding()).unwrap();
        let survivor = {
            let _scope = ledger.enter_scope();
            scoped_producer().unwrap()
        };
        // The survivor still holds the closure barrier, so no footer can exist.
        assert!(matches!(
            ledger.close_and_wait(std::time::Duration::ZERO),
            LedgerClose::TimedOut
        ));
        drop(survivor);
    }

    #[test]
    fn implicit_owner_drop_does_not_confirm_successful_finish() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let CaptureLedger {
            producer,
            completion,
        } = CaptureLedger::start(file.reopen().unwrap(), binding()).unwrap();
        drop(producer);
        let result = completion.recv().unwrap().unwrap();
        assert!(!result.owner_closed);
        assert!(!result.stream_complete);
    }

    #[test]
    fn queue_loss_is_explicit_and_does_not_become_successful_closure() {
        let (producer, receiver, state) = channel(1);
        assert!(producer.observe(accepted(Uuid::from_u128(1))));
        assert!(!producer.observe(accepted(Uuid::from_u128(2))));
        drop(producer);
        let mut bytes = Vec::new();
        state.owner_closed.store(true, Ordering::Release);
        let result = write_stream(&mut bytes, &binding(), &receiver, &state).unwrap();
        assert!(!result.stream_complete);
        assert_eq!((result.attempted, result.written, result.lost), (2, 1, 1));
    }

    #[test]
    fn sequence_exhaustion_is_explicit_and_never_wraps() {
        let (producer, receiver, state) = channel(1);
        state.attempted.store(u64::MAX, Ordering::Relaxed);
        assert!(!producer.observe(accepted(Uuid::from_u128(1))));
        drop(producer);
        let mut bytes = Vec::new();
        state.owner_closed.store(true, Ordering::Release);
        let result = write_stream(&mut bytes, &binding(), &receiver, &state).unwrap();
        assert!(result.sequence_overflowed);
        assert!(!result.stream_complete);
        assert_eq!(result.written, 0);
    }

    #[test]
    fn cloned_producer_prevents_false_producer_eof() {
        let (producer, receiver, _) = channel(1);
        let other = producer.clone();
        drop(producer);
        assert!(matches!(
            receiver.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty)
        ));
        drop(other);
        assert!(matches!(
            receiver.try_recv(),
            Err(crossbeam_channel::TryRecvError::Disconnected)
        ));
    }

    #[test]
    fn failed_output_does_not_fabricate_a_success_footer() {
        struct Failed;
        impl Write for Failed {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("fixture"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let (producer, receiver, state) = channel(1);
        drop(producer);
        assert_eq!(
            write_stream(&mut Failed, &binding(), &receiver, &state).unwrap_err(),
            LedgerWriteError::Write
        );
    }
}
