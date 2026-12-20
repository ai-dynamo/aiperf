// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The velo-backed worker-group↔controller transport.
//!
//! Realizes the [`WorkerGroupClient`] / [`ControllerTransport`] seam over the shared Velo
//! messaging framework. The named handlers on the controller carry the whole
//! protocol; every one authenticates the actual connection-attributed source
//! through the run's [`AdmittedSessionGuard`] before looking at a payload:
//!
//! - [`HANDLER_PREFLIGHT`] (unary): one immutable worker-group capability report.
//!   Its fingerprint-bound receipt follows preflight accounting and, only for
//!   success, deferred START arrival. Exact retries reanswer the committed result;
//!   conflicting reports cannot replace it. Silent trials retry within one
//!   preflight registration horizon.
//! - [`HANDLER_HEARTBEAT`] (unary): a worker group's terminal
//!   [`WorkerGroupMessage::Heartbeat`], acknowledged only after bounded-channel
//!   enqueue, before the worker group may send its terminal partition.
//! - [`HANDLER_LIVE_SNAPSHOT`] (unary): a worker group's periodic
//!   [`WorkerGroupMessage::LiveSnapshot`], acknowledged with an authenticated receipt
//!   only after controller admission and bounded-channel enqueue; sent in
//!   addition to (never in place of) [`HANDLER_HEARTBEAT`]'s end-of-run
//!   aggregate.
//! - [`HANDLER_PHASE_SIGNAL`] (unary): a worker group's named
//!   [`WorkerGroupMessage::PhaseSignal`], Pending in bounded custody until the
//!   controller commits accounting and hooks.
//! - [`HANDLER_PARTITION`] (unary): a worker group's final [`crate::distributed::shard::RecordsShardPartition`]; the
//!   reply is an authenticated [`WorkerGroupAck`].
//! - [`HANDLER_STORE_PARTITION`] (unary): a worker group's final
//!   [`ColumnStorePartition`](crate::distributed::shard::ColumnStorePartition); the
//!   reply is an authenticated [`WorkerGroupAck`].
//! - [`HANDLER_WORKER_GROUP_FINALIZED`] (unary): a worker group's process-terminal
//!   completion signal — every artifact-dir write it will ever make precedes the
//!   frame — which the co-located controller's scratch-release barrier counts.
//!
//! The join exchange itself (metadata, challenge, admission) is owned by
//! `crate::distributed::run_admission`; these handlers see only committed admitted
//! sessions, and trust no peer identity carried inside a payload. All bodies
//! are `rmp-serde` carried as velo **raw** payloads (see the module docs on
//! `super`) so t-digest `+inf` and NaN metric values survive the wire.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::ensure;
use bytes::Bytes;
use tokio::sync::Notify;
use tokio::sync::{mpsc, oneshot};
use velo::{Context, Handler, PeerInfo, Velo};

use super::{
    ControllerTransport, HANDLER_CAPTURE_BUNDLE, HANDLER_CAPTURE_CHUNK, HANDLER_CONTROL_PUSH,
    HANDLER_CONTROL_READY, HANDLER_HEARTBEAT, HANDLER_LIVE_SNAPSHOT, HANDLER_OTEL_DRAIN_COMPLETE,
    HANDLER_PARTITION, HANDLER_PHASE_SIGNAL, HANDLER_PREFLIGHT, HANDLER_REPORT_COMMITTED,
    HANDLER_REQUEST_CHECKPOINT_BUNDLE, HANDLER_REQUEST_CHECKPOINT_CHUNK, HANDLER_STORE_PARTITION,
    HANDLER_TERMINAL_PARTITION_CHUNK, HANDLER_TOKENIZER_READY, HANDLER_WORKER_GROUP_FINALIZED,
    Inbound, OtelDrainComplete, WorkerGroupAck, WorkerGroupClient, WorkerGroupFinalized,
    WorkerGroupMessage, WorkerGroupPartitionShip, WorkerGroupPartitionShipRef,
    WorkerGroupStorePartitionShip, WorkerGroupStorePartitionShipRef, WorkerGroupTransportError,
};
use crate::distributed::admitted_session::{
    AdmittedIncarnation, AdmittedPayload, AdmittedSessionGuard,
};
use crate::distributed::chunk::DEFAULT_CHUNK_BYTES;
use crate::distributed::credit::velo::{
    VeloCreditCommandSink, VeloCreditEventSource, VeloWorkerGroupCreditClient,
};
use crate::distributed::join::MemberId;
use crate::distributed::join::mac::MacPurpose;
use crate::distributed::partition_chunk::{
    TerminalPartitionChunkV1, TerminalPartitionKind, chunk_terminal_partition,
};
use crate::distributed::phaser::{
    GateArrivalRejection, PROCESS_FINALIZED_GATE_ID, PhaseTransition, Phaser,
};
use crate::distributed::run_admission::{ControllerAdmission, START_GATE_ID};
use crate::distributed::worker_group::live::{
    MAX_DISTRIBUTED_LIVE_FRAME_BYTES, ReportCommittedV1, TokenizerReadyV1, WorkerGroupControlAckV2,
    WorkerGroupControlDrain, WorkerGroupControlReadyV2, WorkerGroupControlV2,
    WorkerGroupLiveReceiptV2,
};

fn encode(error: impl std::fmt::Display) -> WorkerGroupTransportError {
    WorkerGroupTransportError::Encode(error.to_string())
}
fn decode(error: impl std::fmt::Display) -> WorkerGroupTransportError {
    WorkerGroupTransportError::Decode(error.to_string())
}
fn io(error: impl std::fmt::Display) -> WorkerGroupTransportError {
    WorkerGroupTransportError::Io(error.to_string())
}

/// Atomic owner of finalization arrivals and their outcome-bearing verdicts.
/// Take this lock before entering the phaser, never in the opposite order. A
/// controller snapshot then cannot overtake an accepted arrival, even if a
/// concurrent member excusal completes the gate before this arrival returns.
#[derive(Default)]
struct FinalizedWorkerVerdicts {
    exit_codes: parking_lot::Mutex<std::collections::BTreeMap<u32, i32>>,
    #[cfg(test)]
    after_arrival: Option<Box<dyn Fn() + Send + Sync>>,
}

impl FinalizedWorkerVerdicts {
    fn record(
        &self,
        phaser: &Phaser,
        worker_group_id: u32,
        exit_code: i32,
    ) -> Result<(), GateArrivalRejection> {
        let mut done = self.exit_codes.lock();
        phaser.arrive(PROCESS_FINALIZED_GATE_ID, worker_group_id)?;
        #[cfg(test)]
        if let Some(after_arrival) = &self.after_arrival {
            after_arrival();
        }
        done.entry(worker_group_id)
            .and_modify(|previous| {
                // A genuine failure is sticky. Success and cooperative
                // cancellation remain provisional until the last authenticated
                // incarnation verdict, so a successor's real failure cannot hide.
                if matches!(*previous, 0 | 130) {
                    *previous = exit_code;
                }
            })
            .or_insert(exit_code);
        phaser.complete_gate(PROCESS_FINALIZED_GATE_ID);
        Ok(())
    }

    fn snapshot(&self) -> std::collections::BTreeMap<u32, i32> {
        self.exit_codes.lock().clone()
    }
}

/// Receipt-ledger slot base for terminal-partition chunks.
///
/// The capture stream owns slots `2` (bundle) and `3 + index` (chunk), and one
/// worker group ships both streams in a single run, so partition chunks take a
/// disjoint range. `MAX_CHUNKS_PER_TRANSFER` bounds the offset, so the highest
/// slot stays well inside `u32`.
const TERMINAL_PARTITION_CHUNK_SLOT_BASE: u32 = 1 << 20;

struct TerminalReceipt {
    incarnation: AdmittedIncarnation,
    fingerprint: [u8; 32],
}

/// Fingerprints are committed atomically with bounded-channel custody. No pending
/// entry survives cancellation, and an exact retry never reaches accounting twice
/// within one incarnation. A successor replaces the predecessor's candidate slot;
/// whether either candidate is accepted remains the controller's decision.
#[derive(Default)]
struct TerminalReceipts {
    fingerprints: parking_lot::Mutex<std::collections::BTreeMap<(u32, u32), TerminalReceipt>>,
    #[cfg(feature = "test-util")]
    reply_fault: parking_lot::Mutex<FinalizationReplyFault>,
    #[cfg(feature = "test-util")]
    reply_delay: Arc<OnceLock<ReceiptDelay>>,
}

impl TerminalReceipts {
    async fn enqueue(
        &self,
        key: (u32, u32),
        guard: &AdmittedSessionGuard,
        opened: &AdmittedPayload,
        message: WorkerGroupMessage,
        sender: &mpsc::Sender<Result<Inbound<WorkerGroupMessage>, WorkerGroupTransportError>>,
    ) -> anyhow::Result<()> {
        let mut hasher = blake3::Hasher::new();
        // Records/store share one terminal slot but must never alias by encoding.
        hasher.update(&[u8::from(matches!(
            &message,
            WorkerGroupMessage::StorePartition(_)
        ))]);
        hasher.update(&opened.payload);
        let fingerprint = *hasher.finalize().as_bytes();
        let permit = sender
            .reserve()
            .await
            .map_err(|_| anyhow::anyhow!("controller terminal collection channel unavailable"))?;
        guard
            .with_current_incarnation(opened.member, &opened.incarnation, || {
                let mut fingerprints = self.fingerprints.lock();
                if let Some(previous) = fingerprints.get(&key)
                    && previous.incarnation.same(&opened.incarnation)
                {
                    ensure!(
                        previous.fingerprint == fingerprint,
                        "conflicting terminal retry"
                    );
                } else {
                    fingerprints.insert(
                        key,
                        TerminalReceipt {
                            incarnation: opened.incarnation.clone(),
                            fingerprint,
                        },
                    );
                    permit.send(Ok(Inbound::authenticated(
                        opened.incarnation.clone(),
                        message,
                    )));
                }
                Ok(())
            })
            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))??;
        #[cfg(feature = "test-util")]
        {
            let fault = {
                let mut fault = self.reply_fault.lock();
                let current = *fault;
                if matches!(current, FinalizationReplyFault::DelayOnce) {
                    *fault = FinalizationReplyFault::None;
                }
                current
            };
            if matches!(
                fault,
                FinalizationReplyFault::DelayOnce | FinalizationReplyFault::DelayAll
            ) {
                injected_receipt_delay(&self.reply_delay).await?;
            }
        }
        Ok(())
    }
}

/// Reserve without holding admission custody, then linearize enqueue against fencing.
async fn enqueue_current<T>(
    guard: &AdmittedSessionGuard,
    member: MemberId,
    incarnation: &AdmittedIncarnation,
    payload: T,
    sender: &mpsc::Sender<Result<Inbound<T>, WorkerGroupTransportError>>,
) -> anyhow::Result<()> {
    let permit = sender
        .reserve()
        .await
        .map_err(|_| anyhow::anyhow!("controller collection channel unavailable"))?;
    guard
        .with_current_incarnation(member, incarnation, || {
            permit.send(Ok(Inbound::authenticated(incarnation.clone(), payload)));
        })
        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))
}

/// Live presentation remains nonblocking but uses the same exact admission fence.
fn try_enqueue_current<T>(
    guard: &AdmittedSessionGuard,
    member: MemberId,
    incarnation: &AdmittedIncarnation,
    payload: T,
    sender: &mpsc::Sender<Result<Inbound<T>, WorkerGroupTransportError>>,
) -> anyhow::Result<()> {
    guard
        .with_current_incarnation(member, incarnation, || {
            sender.try_send(Ok(Inbound::authenticated(incarnation.clone(), payload)))
        })
        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?
        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))
}

struct OtelDrainBarrier {
    released: parking_lot::Mutex<Box<[bool]>>,
    completed: parking_lot::Mutex<Box<[bool]>>,
    notify: Notify,
}

impl OtelDrainBarrier {
    fn new(worker_group_count: u32) -> Self {
        Self {
            released: vec![false; worker_group_count as usize]
                .into_boxed_slice()
                .into(),
            completed: vec![false; worker_group_count as usize]
                .into_boxed_slice()
                .into(),
            notify: Notify::new(),
        }
    }

    fn release(&self, worker_group_id: u32) -> Result<(), WorkerGroupTransportError> {
        let mut released = self.released.lock();
        let slot = released.get_mut(worker_group_id as usize).ok_or({
            WorkerGroupTransportError::Authentication("OTLP report release is out of range")
        })?;
        *slot = true;
        Ok(())
    }

    fn complete(&self, worker_group_id: u32) -> Result<(), WorkerGroupTransportError> {
        if !self
            .released
            .lock()
            .get(worker_group_id as usize)
            .copied()
            .ok_or({
                WorkerGroupTransportError::Authentication(
                    "OTLP drain acknowledgement is out of range",
                )
            })?
        {
            return Err(WorkerGroupTransportError::Authentication(
                "OTLP drain acknowledgement arrived before report release",
            ));
        }
        let mut completed = self.completed.lock();
        let slot = completed.get_mut(worker_group_id as usize).ok_or({
            WorkerGroupTransportError::Authentication("OTLP drain acknowledgement is out of range")
        })?;
        *slot = true;
        drop(completed);
        self.notify.notify_waiters();
        Ok(())
    }

    async fn await_all(&self) {
        loop {
            let notified = self.notify.notified();
            let all_released_completed = {
                let released = self.released.lock();
                let completed = self.completed.lock();
                released
                    .iter()
                    .zip(completed.iter())
                    .all(|(released, complete)| !released || *complete)
            };
            if all_released_completed {
                return;
            }
            notified.await;
        }
    }
}

#[cfg(feature = "test-util")]
type ReceiptDelay =
    Arc<dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send + Sync>;

#[cfg(feature = "test-util")]
async fn injected_receipt_delay(delay: &OnceLock<ReceiptDelay>) -> anyhow::Result<()> {
    let pause = delay
        .get()
        .ok_or_else(|| anyhow::anyhow!("receipt-loss fixture has no authored delay"))?;
    pause().await;
    Ok(())
}

type WorkerGroupControlRoutes = Arc<parking_lot::Mutex<Box<[Option<(String, PeerInfo)>]>>>;

/// Feature-only reply corruption/loss choices for real transport integration proof.
#[cfg(feature = "test-util")]
#[doc(hidden)]
#[derive(Clone, Copy, Default)]
pub enum FinalizationReplyFault {
    #[default]
    None,
    DelayOnce,
    DelayAll,
    Nonempty,
    Unauthenticated,
    Reject,
}

/// Feature-only receipt observation and authored fault state.
#[cfg(feature = "test-util")]
#[doc(hidden)]
#[derive(Default)]
pub struct FinalizationReplyTest {
    /// Authored malformed/lost receipt mode.
    pub fault: FinalizationReplyFault,
    /// Actual framed request digests observed by the production handler.
    pub requests: Vec<[u8; 32]>,
}

/// The controller's velo endpoint: installs the admission exchange once and
/// registers the application handlers, exposing a merged [`ControllerTransport::recv`]
/// stream of every admitted worker group's decoded messages.
pub struct VeloControllerTransport {
    /// Held so the velo instance (and thus its registered handlers) outlives the
    /// transport; dropping it tears the messaging plane down.
    velo: Arc<Velo>,
    /// The frozen admission plan: roster, join transaction and START phaser.
    admission: Arc<ControllerAdmission>,
    /// This controller's process-lifetime admitted roster. Only committed
    /// sessions are visible to the application handlers.
    guard: Arc<AdmittedSessionGuard>,
    control_routes: WorkerGroupControlRoutes,
    control_ready: Arc<Notify>,
    /// Worker groups that have signalled process-terminal completion (every
    /// artifact-dir write precedes the signal). Version-tracked through a
    /// [`watch`] so a completion landing between the barrier's set check and its
    /// `.await` still wakes it — the same lost-wakeup guard the artifact-plane
    /// completion barrier uses.
    finalized: tokio::sync::watch::Sender<std::collections::BTreeMap<u32, i32>>,
    /// The subset of `finalized` whose frame arrived while the member was still
    /// a live finalization participant (before any excusal). Only these exit
    /// codes decide the run: a frame that lands after its sender was excused is
    /// a disclosed degradation and must not make the outcome depend on arrival
    /// timing, while a member that finalized a failure and was excluded later
    /// (for example by a cancellation that outlived its exit) is still judged.
    judged_exit_codes: Arc<FinalizedWorkerVerdicts>,
    live_benchmark_id: Arc<OnceLock<String>>,
    otel_drains: Arc<OtelDrainBarrier>,
    #[cfg(feature = "test-util")]
    terminal_receipts: Arc<TerminalReceipts>,
    receiver: mpsc::Receiver<Result<Inbound<WorkerGroupMessage>, WorkerGroupTransportError>>,
    /// The controller's inbound credit lane, live from bind so no worker
    /// group's first credit event can race handler publication. Taken once by
    /// whoever drives the credit router (`run_distributed`'s issuer, for a
    /// controller-owned-routing run); until then its bounded channel simply
    /// holds what arrives.
    credit_events: Option<VeloCreditEventSource>,
    preflight: Arc<aiperf_workloads::graph::supplement::GraphWorkerGroupPreflightBarrier>,
    /// Immutable tokenizer decisions replayed to an admitted successor at preflight.
    tokenizer_ready: Arc<parking_lot::Mutex<Box<[Option<Bytes>]>>>,
    phase_receipts: Arc<super::phase_receipts::PhaseReceipts>,
    marker_floors: Arc<super::marker_floors::MarkerFloorRendezvous>,
    #[cfg(feature = "test-util")]
    drop_preflight_reply: Arc<std::sync::atomic::AtomicBool>,
    #[cfg(feature = "test-util")]
    drop_phase_reply: Arc<std::sync::atomic::AtomicBool>,
    #[cfg(feature = "test-util")]
    finalization_reply_test: Arc<parking_lot::Mutex<FinalizationReplyTest>>,
    #[cfg(feature = "test-util")]
    receipt_delay: Arc<OnceLock<ReceiptDelay>>,
}

impl VeloControllerTransport {
    /// Install the admission exchange on `velo` exactly once, register the
    /// application handlers, and return the controller transport. The admission
    /// plan is already frozen: every application route authenticates the actual
    /// connection-attributed source against the admission's committed roster,
    /// never a peer identity claimed inside a payload.
    pub(crate) fn bind_controller(
        velo: Arc<Velo>,
        admission: Arc<ControllerAdmission>,
    ) -> Result<Self, WorkerGroupTransportError> {
        admission.install(&velo).map_err(io)?;
        #[cfg(feature = "test-util")]
        let receipt_delay = Arc::new(OnceLock::new());
        let guard = Arc::clone(admission.guard());
        let phaser = admission.phaser().clone();
        let worker_group_count = admission.planned_count();
        phaser
            .open_gate_deferred(
                PROCESS_FINALIZED_GATE_ID,
                PhaseTransition::GateCompleted(PROCESS_FINALIZED_GATE_ID),
            )
            .map_err(io)?;
        let (sender, receiver) = mpsc::channel(1024);
        let control_ready = Arc::new(Notify::new());
        let preflight = Arc::new(
            aiperf_workloads::graph::supplement::GraphWorkerGroupPreflightBarrier::new(
                worker_group_count,
            ),
        );
        let otel_drains = Arc::new(OtelDrainBarrier::new(worker_group_count));
        let terminal_receipts = Arc::new(TerminalReceipts {
            #[cfg(feature = "test-util")]
            reply_delay: receipt_delay.clone(),
            ..Default::default()
        });
        let control_routes = Arc::new(parking_lot::Mutex::new(
            (0..worker_group_count)
                .map(|_| None)
                .collect::<Vec<Option<(String, PeerInfo)>>>()
                .into_boxed_slice(),
        ));
        let finalized = tokio::sync::watch::Sender::new(std::collections::BTreeMap::new());
        let judged_exit_codes = Arc::new(FinalizedWorkerVerdicts::default());
        let live_benchmark_id = Arc::new(OnceLock::new());

        // control_ready (unary): one admitted worker group's persistent control
        // receiver route. The payload's peer claim must decode to the committed
        // session peer; the route table records only that committed route.
        let ready_guard = Arc::clone(&guard);
        let ready_routes = control_routes.clone();
        let ready_notify = control_ready.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_CONTROL_READY, move |ctx: Context| {
                let guard = Arc::clone(&ready_guard);
                let routes = ready_routes.clone();
                let notify = ready_notify.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::ControlReady, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let ready: WorkerGroupControlReadyV2 =
                        rmp_serde::from_slice(&opened.payload)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let peer: PeerInfo = rmp_serde::from_slice(&ready.peer)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    if ready.protocol_version != 2
                        || ready.benchmark_id.is_empty()
                        || opened.member != MemberId::WorkerGroup(ready.worker_group_id)
                        || peer != opened.peer
                        || ready.peer.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES
                    {
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    }
                    let worker_group_id = ready.worker_group_id;
                    {
                        let mut routes = routes.lock();
                        let slot = routes
                            .get_mut(worker_group_id as usize)
                            .ok_or_else(|| anyhow::anyhow!("AdmissionRejected"))?;
                        *slot = Some((ready.benchmark_id, opened.peer.clone()));
                    }
                    tracing::debug!(worker_group_id, "authenticated worker control route ready");
                    notify.notify_waiters();
                    let reply = guard
                        .submit_controller(
                            opened.member,
                            MacPurpose::ControlReady,
                            Bytes::new(),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // finalized (unary, ack'd): one worker group's process-terminal completion
        // signal — every artifact-dir write it will ever make precedes this frame.
        // The controller's co-located-scratch release barrier counts these.
        let finalized_sender = finalized.clone();
        let judged_sender = judged_exit_codes.clone();
        let finalized_guard = Arc::clone(&guard);
        let finalized_phaser = phaser.clone();
        #[cfg(feature = "test-util")]
        let finalization_reply_test =
            Arc::new(parking_lot::Mutex::new(FinalizationReplyTest::default()));
        #[cfg(feature = "test-util")]
        let finalized_test = finalization_reply_test.clone();
        #[cfg(feature = "test-util")]
        let finalized_delay = receipt_delay.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_WORKER_GROUP_FINALIZED, move |ctx: Context| {
                let finalized = finalized_sender.clone();
                let judged = judged_sender.clone();
                let guard = Arc::clone(&finalized_guard);
                let phaser = finalized_phaser.clone();
                #[cfg(feature = "test-util")]
                let finalized_test = finalized_test.clone();
                #[cfg(feature = "test-util")]
                let reply_delay = finalized_delay.clone();
                async move {
                    #[cfg(feature = "test-util")]
                    let fault = {
                        let mut test = finalized_test.lock();
                        test.requests.push(*blake3::hash(&ctx.payload).as_bytes());
                        let fault = test.fault;
                        if matches!(fault, FinalizationReplyFault::DelayOnce) {
                            test.fault = FinalizationReplyFault::None;
                        }
                        fault
                    };
                    let opened = guard
                        .open_worker(MacPurpose::WorkerGroupFinalized, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let frame: WorkerGroupFinalized = rmp_serde::from_slice(&opened.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    if opened.member != MemberId::WorkerGroup(frame.worker_group_id) {
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    }
                    #[cfg(feature = "test-util")]
                    if matches!(fault, FinalizationReplyFault::Reject) {
                        anyhow::bail!("AdmissionRejected");
                    }
                    let worker_group_id = frame.worker_group_id;
                    // Raw writer evidence is retained even after excusal or abort.
                    // Quorum relief alone must never authorize source deletion.
                    let exit_code = frame.exit_code;
                    guard
                        .record_process_verdict(
                            &opened.incarnation,
                            exit_code,
                            frame.interrupted_by_sigterm,
                            || {
                                finalized.send_modify(|done| {
                                    done.insert(worker_group_id, exit_code);
                                });
                                if frame.interrupted_by_sigterm {
                                    return Ok(());
                                }
                                match judged.record(&phaser, worker_group_id, exit_code) {
                                    Ok(())
                                    | Err(
                                        GateArrivalRejection::MemberExcused { .. }
                                        | GateArrivalRejection::PhaserFinalized { .. },
                                    ) => Ok(()),
                                    Err(_) => Err(anyhow::anyhow!("AdmissionRejected")),
                                }
                            },
                        )
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))??;
                    #[cfg(debug_assertions)]
                    if aiperf_core::env::read_raw_os("AIPERF_E2E_FAULTS").as_deref()
                        == Some(std::ffi::OsStr::new("1"))
                        && let Some(gate) =
                            aiperf_core::env::read_raw_os("AIPERF_E2E_WORKER_TERMINAL_GATE")
                    {
                        // A trusted local test observes controller accounting,
                        // not the worker's earlier pre-send failure marker.
                        std::fs::write(
                            std::path::PathBuf::from(gate)
                                .join(format!("finalized-{worker_group_id}")),
                            exit_code.to_string(),
                        )?;
                    }
                    tracing::debug!(
                        worker_group_id,
                        exit_code = frame.exit_code,
                        "worker group finalized"
                    );
                    #[cfg(feature = "test-util")]
                    if matches!(
                        fault,
                        FinalizationReplyFault::DelayOnce | FinalizationReplyFault::DelayAll
                    ) {
                        injected_receipt_delay(&reply_delay).await?;
                    }
                    #[cfg(feature = "test-util")]
                    if matches!(fault, FinalizationReplyFault::Unauthenticated) {
                        return Ok(Some(Bytes::from_static(b"unsealed")));
                    }
                    let receipt = Bytes::new();
                    #[cfg(feature = "test-util")]
                    let receipt = if matches!(fault, FinalizationReplyFault::Nonempty) {
                        Bytes::from_static(b"invalid")
                    } else {
                        receipt
                    };
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::WorkerGroupFinalized,
                            receipt,
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // One immutable report per planned member. Commit accounting before
        // acknowledging; retries reanswer without replacing a failed report.
        let tokenizer_ready = Arc::new(parking_lot::Mutex::new(
            vec![None::<Bytes>; worker_group_count as usize].into_boxed_slice(),
        ));
        let preflight_tokenizer_ready = tokenizer_ready.clone();
        let preflight_velo = Arc::downgrade(&velo);
        let preflight_guard = Arc::clone(&guard);
        let preflight_barrier = preflight.clone();
        let preflight_phaser = phaser.clone();
        let preflight_reports = Arc::new(parking_lot::Mutex::new(
            vec![None::<[u8; 32]>; worker_group_count as usize].into_boxed_slice(),
        ));
        #[cfg(feature = "test-util")]
        let drop_preflight_reply = Arc::new(std::sync::atomic::AtomicBool::new(false));
        #[cfg(feature = "test-util")]
        let lost_preflight_reply = drop_preflight_reply.clone();
        #[cfg(feature = "test-util")]
        let preflight_delay = receipt_delay.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_PREFLIGHT, move |ctx: Context| {
                let guard = Arc::clone(&preflight_guard);
                let preflight = preflight_barrier.clone();
                let phaser = preflight_phaser.clone();
                let reports = preflight_reports.clone();
                let tokenizer_ready = preflight_tokenizer_ready.clone();
                let velo = preflight_velo.clone();
                #[cfg(feature = "test-util")]
                let lost_reply = lost_preflight_reply.clone();
                #[cfg(feature = "test-util")]
                let reply_delay = preflight_delay.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::Preflight, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let message = rmp_serde::from_slice::<WorkerGroupMessage>(&opened.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let WorkerGroupMessage::Preflight {
                        worker_group_id,
                        result,
                    } = message
                    else {
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    };
                    anyhow::ensure!(
                        opened.member == MemberId::WorkerGroup(worker_group_id),
                        "AdmissionRejected"
                    );
                    let fingerprint = *blake3::hash(&opened.payload).as_bytes();
                    let accepted = guard
                        .with_current_incarnation(
                            opened.member,
                            &opened.incarnation,
                            || -> anyhow::Result<bool> {
                                let mut reports = reports.lock();
                                let slot = reports
                                    .get_mut(worker_group_id as usize)
                                    .ok_or_else(|| anyhow::anyhow!("AdmissionRejected"))?;
                                Ok(match slot {
                                    Some(previous) => *previous == fingerprint,
                                    None => {
                                        if result.is_ok() {
                                            phaser.arrive(START_GATE_ID, worker_group_id).map_err(
                                                |_| anyhow::anyhow!("AdmissionRejected"),
                                            )?;
                                        }
                                        preflight.report(worker_group_id, result);
                                        *slot = Some(fingerprint);
                                        true
                                    }
                                })
                            },
                        )
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))??;
                    // The initial broadcast preceded START, but a replacement
                    // joined after it. Replay the same decisions, sealed for
                    // the currently admitted incarnation rather than reusing
                    // its predecessor's authenticated frame. This must precede
                    // the preflight receipt: the successor may already observe
                    // START through phaser replay when that receipt arrives.
                    let tokenizer = {
                        let ready = tokenizer_ready.lock();
                        accepted
                            .then(|| ready[worker_group_id as usize].clone())
                            .flatten()
                    };
                    if let Some(body) = tokenizer {
                        let velo = velo
                            .upgrade()
                            .ok_or_else(|| anyhow::anyhow!("AdmissionRejected"))?;
                        guard
                            .submit_controller_admission(
                                opened.member,
                                &opened.incarnation,
                                MacPurpose::TokenizerReady,
                                body,
                                |peer, wire| async move {
                                    velo.am_send(HANDLER_TOKENIZER_READY)?
                                        .raw_payload(wire)
                                        .instance(peer.instance_id())
                                        .send()
                                        .await
                                },
                            )
                            .await
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))??;
                    }
                    #[cfg(feature = "test-util")]
                    if lost_reply.swap(false, std::sync::atomic::Ordering::AcqRel) {
                        injected_receipt_delay(&reply_delay).await?;
                        anyhow::bail!("injected preflight reply loss after commit");
                    }
                    let mut receipt = Vec::with_capacity(33);
                    receipt.push(u8::from(accepted));
                    receipt.extend_from_slice(&fingerprint);
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::PreflightReceipt,
                            Bytes::from(receipt),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // Acknowledge the terminal heartbeat only after bounded-channel enqueue.
        // The worker awaits this reply before offering its terminal partition.
        let heartbeat_sender = sender.clone();
        let heartbeat_guard = Arc::clone(&guard);
        let heartbeat_receipts = terminal_receipts.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_HEARTBEAT, move |ctx: Context| {
                let sender = heartbeat_sender.clone();
                let guard = Arc::clone(&heartbeat_guard);
                let receipts = heartbeat_receipts.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::Heartbeat, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let message: WorkerGroupMessage = rmp_serde::from_slice(&opened.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let WorkerGroupMessage::Heartbeat {
                        worker_group_id, ..
                    } = &message
                    else {
                        tracing::warn!(
                            handler = HANDLER_HEARTBEAT,
                            reason = "wrong_message_type",
                            "terminal heartbeat refused"
                        );
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    };
                    let worker_group_id = *worker_group_id;
                    if opened.member != MemberId::WorkerGroup(worker_group_id) {
                        tracing::warn!(
                            handler = HANDLER_HEARTBEAT,
                            worker_group_id,
                            member = ?opened.member,
                            reason = "role_mismatch",
                            "terminal heartbeat refused"
                        );
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    }
                    // Admission already bound the process-lifetime peer and its
                    // return route. Seal before enqueue; acknowledge only after it.
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok: true })
                        .map_err(|error| anyhow::anyhow!("encode heartbeat ack: {error}"))?;
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::Heartbeat,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    receipts
                        .enqueue((worker_group_id, 0), &guard, &opened, message, &sender)
                        .await?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // live_snapshot (unary): acknowledge only after authentication and
        // successful enqueue to the bounded controller collection channel.
        // A one-shot sender can then safely tear down its Velo runtime without
        // losing a frame that was merely queued on the sending side.
        let live_snapshot_sender = sender.clone();
        let live_snapshot_guard = Arc::clone(&guard);
        let live_expected_benchmark = live_benchmark_id.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_LIVE_SNAPSHOT, move |ctx: Context| {
                let sender = live_snapshot_sender.clone();
                let guard = Arc::clone(&live_snapshot_guard);
                let expected_benchmark = live_expected_benchmark.clone();
                async move {
                    if ctx.payload.len()
                        > MAX_DISTRIBUTED_LIVE_FRAME_BYTES + guard.framing_overhead()
                    {
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    }
                    let opened = guard
                        .open_worker(MacPurpose::LiveSnapshot, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let message: WorkerGroupMessage = rmp_serde::from_slice(&opened.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let WorkerGroupMessage::LiveSnapshot(snapshot) = &message else {
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    };
                    if opened.member != MemberId::WorkerGroup(snapshot.worker_group_id)
                        || snapshot.protocol_version != 2
                        || !expected_benchmark
                            .get()
                            .is_some_and(|id| id == &snapshot.benchmark_id)
                        || snapshot.accumulator.schema_version != 1
                    {
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    }
                    // A repeated phase identity cannot be merged honestly
                    // downstream (the per-phase counters are cumulative), so
                    // refuse it before preparing a receipt or enqueueing the frame.
                    if let Some(phase) = snapshot.repeated_phase_identity() {
                        tracing::warn!(
                            handler = HANDLER_LIVE_SNAPSHOT,
                            worker_group_id = snapshot.worker_group_id,
                            revision = snapshot.revision,
                            phase_index = phase.phase_index,
                            phase_name = %phase.phase_name,
                            reason = "repeated_phase_identity",
                            "worker group live snapshot refused"
                        );
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    }
                    let receipt = WorkerGroupLiveReceiptV2 {
                        protocol_version: 2,
                        benchmark_id: snapshot.benchmark_id.clone(),
                        worker_group_id: snapshot.worker_group_id,
                        revision: snapshot.revision,
                    };
                    let body = serde_json::to_vec(&receipt)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    // Prepare the authenticated reply before enqueue so an
                    // unavailable session cannot produce an unacknowledged delivery.
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::LiveSnapshotReceipt,
                            Bytes::from(body),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    if reply.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES {
                        return Err(anyhow::anyhow!("AdmissionRejected"));
                    }
                    try_enqueue_current(
                        &guard,
                        opened.member,
                        &opened.incarnation,
                        message,
                        &sender,
                    )?;
                    tracing::debug!(
                        worker_group_id = receipt.worker_group_id,
                        revision = receipt.revision,
                        "worker live snapshot admitted to controller channel"
                    );
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // Pending means bounded custody, not controller accounting or hook completion.
        let marker_floors = Arc::new(super::marker_floors::MarkerFloorRendezvous::default());
        super::marker_floors::register(&velo, guard.clone(), marker_floors.clone()).map_err(io)?;
        let phase_receipts = Arc::new(super::phase_receipts::PhaseReceipts::default());
        let phase_signal_receipts = phase_receipts.clone();
        let phase_signal_sender = sender.clone();
        let phase_signal_guard = Arc::clone(&guard);
        #[cfg(feature = "test-util")]
        let drop_phase_reply = Arc::new(std::sync::atomic::AtomicBool::new(false));
        #[cfg(feature = "test-util")]
        let lost_phase_reply = drop_phase_reply.clone();
        #[cfg(feature = "test-util")]
        let phase_delay = receipt_delay.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_PHASE_SIGNAL, move |ctx: Context| {
                let sender = phase_signal_sender.clone();
                let guard = Arc::clone(&phase_signal_guard);
                let receipts = phase_signal_receipts.clone();
                #[cfg(feature = "test-util")]
                let lost_reply = lost_phase_reply.clone();
                #[cfg(feature = "test-util")]
                let reply_delay = phase_delay.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::PhaseSignal, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let message = rmp_serde::from_slice::<WorkerGroupMessage>(&opened.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let WorkerGroupMessage::PhaseSignal {
                        worker_group_id, ..
                    } = &message
                    else {
                        anyhow::bail!("AdmissionRejected");
                    };
                    ensure!(
                        opened.member == MemberId::WorkerGroup(*worker_group_id),
                        "AdmissionRejected"
                    );
                    let fingerprint = *blake3::hash(&opened.payload).as_bytes();
                    let disposition = guard
                        .with_current_incarnation(opened.member, &opened.incarnation, || {
                            receipts.admit(
                                message,
                                fingerprint,
                                opened.incarnation.clone(),
                                &sender,
                            )
                        })
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    #[cfg(feature = "test-util")]
                    if disposition == super::phase_receipts::Disposition::Committed
                        && lost_reply.swap(false, std::sync::atomic::Ordering::AcqRel)
                    {
                        injected_receipt_delay(&reply_delay).await?;
                        anyhow::bail!("injected phase reply loss after commit");
                    }
                    let mut receipt = Vec::with_capacity(33);
                    receipt.push(disposition as u8);
                    receipt.extend_from_slice(&fingerprint);
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::PhaseSignalReceipt,
                            Bytes::from(receipt),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // partition (unary): push the decoded partition, reply with an authenticated ack.
        let partition_sender = sender.clone();
        let partition_guard = Arc::clone(&guard);
        let partition_receipts = terminal_receipts.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_PARTITION, move |ctx: Context| {
                let sender = partition_sender.clone();
                let guard = Arc::clone(&partition_guard);
                let receipts = partition_receipts.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::Partition, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let ship: WorkerGroupPartitionShip = rmp_serde::from_slice(&opened.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    ensure!(
                        ship.partition.worker_group_id() == ship.worker_group_id
                            && opened.member == MemberId::WorkerGroup(ship.worker_group_id)
                            && ship.partition.has_valid_network_rtt(),
                        "AdmissionRejected"
                    );
                    receipts
                        .enqueue(
                            (ship.worker_group_id, 1),
                            &guard,
                            &opened,
                            WorkerGroupMessage::Partition(Box::new(ship.partition)),
                            &sender,
                        )
                        .await?;
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok: true })
                        .map_err(|error| anyhow::anyhow!("encode ack: {error}"))?;
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::Partition,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // store_partition is the exact-fold sibling of `partition`; push
        // the decoded folded column-store partition, reply with an authenticated ack.
        let store_partition_sender = sender.clone();
        let store_partition_guard = Arc::clone(&guard);
        let store_partition_receipts = terminal_receipts.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_STORE_PARTITION, move |ctx: Context| {
                let sender = store_partition_sender.clone();
                let guard = Arc::clone(&store_partition_guard);
                let receipts = store_partition_receipts.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::StorePartition, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let ship: WorkerGroupStorePartitionShip =
                        rmp_serde::from_slice(&opened.payload)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    ensure!(
                        ship.partition.worker_group_id() == ship.worker_group_id
                            && opened.member == MemberId::WorkerGroup(ship.worker_group_id)
                            && ship.partition.has_valid_own_network_rtt(),
                        "AdmissionRejected"
                    );
                    receipts
                        .enqueue(
                            (ship.worker_group_id, 1),
                            &guard,
                            &opened,
                            WorkerGroupMessage::StorePartition(Box::new(ship.partition)),
                            &sender,
                        )
                        .await?;
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok: true })
                        .map_err(|error| anyhow::anyhow!("encode store ack: {error}"))?;
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::StorePartition,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // terminal_partition_chunk (unary): admit one bounded slice of a worker
        // group's serialized terminal partition body, push it to the controller's
        // reassembly, reply with an ack. The ack is what bounds a worker group's
        // in-flight chunked carriage, exactly as the capture chunk stream's is.
        let partition_chunk_sender = sender.clone();
        let partition_chunk_guard = Arc::clone(&guard);
        let partition_chunk_receipts = terminal_receipts.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_TERMINAL_PARTITION_CHUNK, move |ctx: Context| {
                let sender = partition_chunk_sender.clone();
                let guard = Arc::clone(&partition_chunk_guard);
                let receipts = partition_chunk_receipts.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::TerminalPartitionChunk, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let frame: TerminalPartitionChunkV1 = rmp_serde::from_slice(&opened.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let worker_group_id = frame.chunk.worker_group_id;
                    ensure!(
                        opened.member == MemberId::WorkerGroup(worker_group_id),
                        "AdmissionRejected"
                    );
                    // Bound the indexed chunk space before any per-slot state is
                    // retained, as the capture chunk handler does.
                    let chunk_index = frame.chunk.chunk_index;
                    ensure!(
                        chunk_index < crate::distributed::MAX_CHUNKS_PER_TRANSFER,
                        "AdmissionRejected"
                    );
                    let ok = receipts
                        .enqueue(
                            (
                                worker_group_id,
                                TERMINAL_PARTITION_CHUNK_SLOT_BASE + chunk_index,
                            ),
                            &guard,
                            &opened,
                            WorkerGroupMessage::TerminalPartitionChunk(Box::new(frame)),
                            &sender,
                        )
                        .await
                        .is_ok();
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok })
                        .map_err(|error| anyhow::anyhow!("encode partition chunk ack: {error}"))?;
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::TerminalPartitionChunk,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // capture_chunk (unary): admit one bounded exact-records chunk from the
        // admitted worker group that sent it, push it to the controller, reply with
        // an ack. The ack is what bounds a worker group's in-flight capture.
        let capture_chunk_sender = sender.clone();
        let capture_chunk_guard = Arc::clone(&guard);
        let capture_chunk_receipts = terminal_receipts.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_CAPTURE_CHUNK, move |ctx: Context| {
                let sender = capture_chunk_sender.clone();
                let guard = Arc::clone(&capture_chunk_guard);
                let receipts = capture_chunk_receipts.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::CaptureChunk, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let chunk: crate::distributed::BoundedChunkV1 =
                        rmp_serde::from_slice(&opened.payload)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let worker_group_id = chunk.worker_group_id;
                    ensure!(
                        opened.member == MemberId::WorkerGroup(worker_group_id),
                        "AdmissionRejected"
                    );
                    // The ack is the worker group's receipt: it must report whether the chunk
                    // actually reached the controller's drain, not merely that the
                    // frame authenticated. A closed/full channel is a refusal.
                    ensure!(
                        chunk.chunk_index < crate::distributed::MAX_CHUNKS_PER_TRANSFER,
                        "AdmissionRejected"
                    );
                    let ok = receipts
                        .enqueue(
                            (worker_group_id, 3 + chunk.chunk_index),
                            &guard,
                            &opened,
                            WorkerGroupMessage::CaptureChunk(Box::new(chunk)),
                            &sender,
                        )
                        .await
                        .is_ok();
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok })
                        .map_err(|error| anyhow::anyhow!("encode capture chunk ack: {error}"))?;
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::CaptureChunk,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // capture_bundle (unary): the worker group's mandatory closing frame.
        let capture_bundle_sender = sender.clone();
        let capture_bundle_guard = Arc::clone(&guard);
        let capture_bundle_receipts = terminal_receipts.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_CAPTURE_BUNDLE, move |ctx: Context| {
                let sender = capture_bundle_sender.clone();
                let guard = Arc::clone(&capture_bundle_guard);
                let receipts = capture_bundle_receipts.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::CaptureBundle, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let bundle: crate::distributed::capture::WorkerGroupCaptureBundleV1 =
                        rmp_serde::from_slice(&opened.payload)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let worker_group_id = bundle.worker_group_id;
                    ensure!(
                        opened.member == MemberId::WorkerGroup(worker_group_id),
                        "AdmissionRejected"
                    );
                    // The bundle is the worker group's only positive "I reported" signal, so a
                    // dropped bundle must never be acked as delivered.
                    let ok = receipts
                        .enqueue(
                            (worker_group_id, 2),
                            &guard,
                            &opened,
                            WorkerGroupMessage::CaptureBundle(Box::new(bundle)),
                            &sender,
                        )
                        .await
                        .is_ok();
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok })
                        .map_err(|error| anyhow::anyhow!("encode capture bundle ack: {error}"))?;
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::CaptureBundle,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // request_checkpoint_chunk (unary): acknowledge only after the bounded
        // controller queue accepts the bytes. Full stream sequence validation
        // happens at the controller assembler, not in a bounded replay cache.
        let checkpoint_chunk_sender = sender.clone();
        let checkpoint_chunk_guard = Arc::clone(&guard);
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_REQUEST_CHECKPOINT_CHUNK, move |ctx: Context| {
                let sender = checkpoint_chunk_sender.clone();
                let guard = Arc::clone(&checkpoint_chunk_guard);
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::RequestCheckpointChunk, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let chunk: crate::distributed::transport::RequestCheckpointChunk =
                        rmp_serde::from_slice(&opened.payload)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let worker_group_id = chunk.worker_group_id;
                    ensure!(
                        opened.member == MemberId::WorkerGroup(worker_group_id),
                        "AdmissionRejected"
                    );
                    ensure!(!chunk.bytes.is_empty(), "AdmissionRejected");
                    let ok = enqueue_current(
                        &guard,
                        opened.member,
                        &opened.incarnation,
                        WorkerGroupMessage::RequestCheckpointChunk(Box::new(chunk)),
                        &sender,
                    )
                    .await
                    .is_ok();
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok }).map_err(|error| {
                        anyhow::anyhow!("encode request checkpoint ack: {error}")
                    })?;
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::RequestCheckpointChunk,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // request_checkpoint_bundle (unary): the worker's terminal row/byte receipt.
        let checkpoint_bundle_sender = sender.clone();
        let checkpoint_bundle_guard = Arc::clone(&guard);
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_REQUEST_CHECKPOINT_BUNDLE, move |ctx: Context| {
                let sender = checkpoint_bundle_sender.clone();
                let guard = Arc::clone(&checkpoint_bundle_guard);
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::RequestCheckpointBundle, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let bundle: crate::distributed::transport::RequestCheckpointBundle =
                        rmp_serde::from_slice(&opened.payload)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let worker_group_id = bundle.worker_group_id;
                    ensure!(
                        opened.member == MemberId::WorkerGroup(worker_group_id),
                        "AdmissionRejected"
                    );
                    let ok = enqueue_current(
                        &guard,
                        opened.member,
                        &opened.incarnation,
                        WorkerGroupMessage::RequestCheckpointBundle(Box::new(bundle)),
                        &sender,
                    )
                    .await
                    .is_ok();
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok }).map_err(|error| {
                        anyhow::anyhow!("encode request checkpoint ack: {error}")
                    })?;
                    let reply = guard
                        .submit_controller_admission(
                            opened.member,
                            &opened.incarnation,
                            MacPurpose::RequestCheckpointBundle,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // otel_drain_complete (unary): one admitted worker group's native OTLP
        // drain acknowledgement; the release-before-ack ordering is enforced by
        // the drain barrier, and the reply is authenticated to that worker group.
        let otel_drain_guard = Arc::clone(&guard);
        let otel_drain_barrier = otel_drains.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_OTEL_DRAIN_COMPLETE, move |ctx: Context| {
                let guard = Arc::clone(&otel_drain_guard);
                let otel_drains = otel_drain_barrier.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::OtelDrainComplete, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let acknowledgement: OtelDrainComplete = rmp_serde::from_slice(&opened.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    ensure!(
                        opened.member == MemberId::WorkerGroup(acknowledgement.worker_group_id),
                        "AdmissionRejected"
                    );
                    otel_drains.complete(acknowledgement.worker_group_id)?;
                    #[cfg(debug_assertions)]
                    if aiperf_core::env::read_raw_os("AIPERF_E2E_FAULTS").as_deref()
                        == Some(std::ffi::OsStr::new("1"))
                        && let Some(gate) =
                            aiperf_core::env::read_raw_os("AIPERF_E2E_WORKER_TERMINAL_GATE")
                    {
                        std::fs::write(
                            std::path::PathBuf::from(gate)
                                .join(format!("otlp-drained-{}", acknowledgement.worker_group_id)),
                            b"complete",
                        )?;
                    }
                    let ack = rmp_serde::to_vec(&WorkerGroupAck { ok: true })
                        .map_err(|error| anyhow::anyhow!("encode OTLP drain ack: {error}"))?;
                    let reply = guard
                        .submit_controller(
                            opened.member,
                            MacPurpose::OtelDrainComplete,
                            Bytes::from(ack),
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            })
            .build(),
        )
        .map_err(io)?;

        // credit_event (fire-and-forget): the controller's inbound half of the
        // controller-owned routing lane. Registered here with every other
        // controller route so it is published before any worker group can
        // report its lane up; the frames it decodes are consumed by whoever
        // takes the lane (see `take_credit_lane`).
        let credit_events =
            crate::distributed::credit::velo::register_controller_credit_event_handler(
                &velo,
                Arc::clone(&guard),
            )?;

        Ok(Self {
            velo,
            admission,
            guard,
            control_routes,
            control_ready,
            finalized,
            judged_exit_codes,
            live_benchmark_id,
            otel_drains,
            #[cfg(feature = "test-util")]
            terminal_receipts,
            receiver,
            credit_events: Some(credit_events),
            preflight,
            tokenizer_ready,
            phase_receipts,
            marker_floors,
            #[cfg(feature = "test-util")]
            drop_preflight_reply,
            #[cfg(feature = "test-util")]
            drop_phase_reply,
            #[cfg(feature = "test-util")]
            finalization_reply_test,
            #[cfg(feature = "test-util")]
            receipt_delay,
        })
    }

    /// Take the controller's credit lane: the outbound command sink and the
    /// inbound event source, the two halves
    /// [`ControllerCreditDispatcher`](crate::distributed::credit::transport::ControllerCreditDispatcher)
    /// is driven over.
    ///
    /// Returns `None` after the first call — there is exactly one credit lane
    /// per run, and the inbound half cannot be cloned without splitting the
    /// merged stream the router depends on. The sink addresses each worker
    /// group's committed admitted session, so a lane taken before any worker
    /// group has joined still addresses it correctly once it has.
    pub(crate) fn take_credit_lane(
        &mut self,
    ) -> Option<(VeloCreditCommandSink, VeloCreditEventSource)> {
        let source = self.credit_events.take()?;
        let sink = VeloCreditCommandSink::new(Arc::clone(&self.velo), Arc::clone(&self.guard));
        Some((sink, source))
    }

    /// Bind live ingress to the controller-authoritative run identity before
    /// launching any worker group. Until this is called, live snapshots fail
    /// closed rather than claiming receipt for a different benchmark.
    pub fn bind_live_benchmark_id(
        &self,
        benchmark_id: &str,
    ) -> Result<(), WorkerGroupTransportError> {
        if benchmark_id.is_empty() {
            return Err(WorkerGroupTransportError::Authentication(
                "live benchmark identity is empty",
            ));
        }
        self.live_benchmark_id
            .set(benchmark_id.to_owned())
            .map_err(|_| {
                WorkerGroupTransportError::Authentication(
                    "live benchmark identity is already bound",
                )
            })
    }

    /// Return a cloneable controller cancellation channel backed by this admitted Velo endpoint.
    pub fn control_channel(&self) -> VeloWorkerGroupControlChannel {
        VeloWorkerGroupControlChannel {
            velo: self.velo.clone(),
            guard: Arc::clone(&self.guard),
            routes: self.control_routes.clone(),
            ready: self.control_ready.clone(),
            finalized: self.finalized.clone(),
            judged_exit_codes: self.judged_exit_codes.clone(),
            phaser: self.admission.phaser().clone(),
        }
    }

    pub(crate) async fn release_report_committed(
        &self,
        worker_group_id: u32,
    ) -> Result<(), WorkerGroupTransportError> {
        let member = MemberId::WorkerGroup(worker_group_id);
        let body =
            Bytes::from(rmp_serde::to_vec(&ReportCommittedV1 { worker_group_id }).map_err(encode)?);
        // Arm before publishing: a worker can acknowledge an empty drain while
        // the send future is still pending. Report commitment already authorizes
        // this release; a send error is ambiguous and must not disarm an ack.
        self.otel_drains.release(worker_group_id)?;
        self.guard
            .submit_controller(member, MacPurpose::ReportCommitted, body, |peer, wire| {
                let velo = Arc::clone(&self.velo);
                async move {
                    velo.am_send(HANDLER_REPORT_COMMITTED)
                        .map_err(io)?
                        .raw_payload(wire)
                        .instance(peer.instance_id())
                        .send()
                        .await
                        .map_err(io)
                }
            })
            .await
            .map_err(|_| {
                WorkerGroupTransportError::Authentication(
                    "report commit release requires an admitted worker group",
                )
            })?
    }

    /// Broadcast a [`crate::distributed::worker_group::live::TokenizerReadyV1`] frame to one
    /// admitted worker group so it fetches the controller-resolved tokenizer
    /// repositories instead of re-running alias resolution.
    pub(crate) async fn release_tokenizer_ready(
        &self,
        worker_group_id: u32,
        bundles: &std::collections::BTreeMap<String, String>,
        name_or_path: &std::collections::BTreeMap<String, Option<String>>,
    ) -> Result<(), WorkerGroupTransportError> {
        let body = Bytes::from(
            rmp_serde::to_vec(&TokenizerReadyV1 {
                worker_group_id,
                bundles: bundles.clone(),
                name_or_path: name_or_path.clone(),
            })
            .map_err(encode)?,
        );
        {
            let mut ready = self.tokenizer_ready.lock();
            let slot = ready.get_mut(worker_group_id as usize).ok_or(
                WorkerGroupTransportError::Authentication(
                    "tokenizer-ready publication requires a planned worker group",
                ),
            )?;
            match slot {
                Some(previous) if previous != &body => {
                    return Err(WorkerGroupTransportError::Authentication(
                        "tokenizer-ready publication conflicts with frozen decisions",
                    ));
                }
                Some(_) => {}
                None => *slot = Some(body.clone()),
            }
        }
        self.guard
            .submit_controller(
                MemberId::WorkerGroup(worker_group_id),
                MacPurpose::TokenizerReady,
                body,
                |peer, wire| {
                    let velo = Arc::clone(&self.velo);
                    async move {
                        velo.am_send(HANDLER_TOKENIZER_READY)
                            .map_err(io)?
                            .raw_payload(wire)
                            .instance(peer.instance_id())
                            .send()
                            .await
                            .map_err(io)
                    }
                },
            )
            .await
            .map_err(|_| {
                WorkerGroupTransportError::Authentication(
                    "tokenizer-ready broadcast requires an admitted worker group",
                )
            })?
    }

    /// Wait for every worker group to acknowledge its released native OTLP drain.
    pub(crate) async fn await_otel_drains(&self) -> Result<(), WorkerGroupTransportError> {
        self.otel_drains.await_all().await;
        Ok(())
    }

    /// Resolves once every planned worker group's admission has committed. The
    /// controller awaits this (with a deadline) before its pre-START readiness
    /// work and the START gate completion.
    pub async fn await_all_registered(&self) {
        self.admission.await_registered().await;
    }

    /// Wait for every worker group to pass its envelope-local preflight before START.
    pub async fn await_all_preflight(
        &self,
    ) -> Result<(), aiperf_workloads::graph::supplement::GraphSupplementError> {
        self.preflight.await_all().await
    }
}

impl VeloControllerTransport {
    /// Install original marker budgets before START; widths arrive during execution.
    pub(crate) fn configure_marker_floors(
        &self,
        benchmark_id: &str,
        phases: Vec<aiperf_core::model::distributed::marker_frontier::MarkerPhaseBudget>,
    ) -> anyhow::Result<()> {
        self.marker_floors
            .configure(benchmark_id, phases, self.admission.planned_count())
    }

    /// Freeze the accepted phase names before launching any worker group.
    pub(crate) fn configure_phase_signals(
        &self,
        phases: impl IntoIterator<Item = String>,
    ) -> anyhow::Result<()> {
        self.phase_receipts
            .configure(self.admission.planned_count(), phases)
    }

    /// Commit only after the controller has accounted for the signal and its hooks.
    pub(crate) fn finish_phase_signal(
        &self,
        member: u32,
        phase: &str,
        signal: super::WorkerGroupPhaseSignal,
        incarnation: Option<&AdmittedIncarnation>,
        succeeded: bool,
    ) -> anyhow::Result<()> {
        self.phase_receipts
            .finish(member, phase, signal, incarnation, succeeded)
    }

    /// Release execution gates without revoking the independently drained
    /// checkpoint/artifact tail. Idempotent; stopped phase retries fail closed.
    pub(crate) fn stop_execution_waiters(&self) {
        self.phase_receipts.stop();
        self.marker_floors.stop();
    }
}

impl Drop for VeloControllerTransport {
    fn drop(&mut self) {
        self.stop_execution_waiters();
    }
}

#[async_trait::async_trait]
impl ControllerTransport for VeloControllerTransport {
    async fn recv(
        &mut self,
    ) -> Result<Option<Inbound<WorkerGroupMessage>>, WorkerGroupTransportError> {
        match self.receiver.recv().await {
            Some(Ok(message)) => Ok(Some(message)),
            Some(Err(error)) => Err(error),
            None => Ok(None),
        }
    }

    fn try_recv(
        &mut self,
    ) -> Result<Option<Inbound<WorkerGroupMessage>>, WorkerGroupTransportError> {
        match self.receiver.try_recv() {
            Ok(message) => message.map(Some),
            Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => {
                Ok(None)
            }
        }
    }
}

/// Cloneable authenticated controller cancellation and terminal-cleanup channel.
#[derive(Clone)]
pub struct VeloWorkerGroupControlChannel {
    finalized: tokio::sync::watch::Sender<std::collections::BTreeMap<u32, i32>>,
    judged_exit_codes: Arc<FinalizedWorkerVerdicts>,
    phaser: Phaser,
    velo: Arc<Velo>,
    guard: Arc<AdmittedSessionGuard>,
    routes: WorkerGroupControlRoutes,
    ready: Arc<Notify>,
}

impl VeloWorkerGroupControlChannel {
    /// Snapshot of the worker groups whose process-terminal completion frames
    /// have arrived. The controller's retention decision needs the difference
    /// between excluded groups and this set: an excluded group whose frame
    /// already landed finalized legitimately, so its teardown is complete
    /// even if it was later terminated or evicted.
    pub(crate) fn finalized_groups(&self) -> std::collections::BTreeSet<u32> {
        self.finalized.borrow().keys().copied().collect()
    }

    /// Terminal native outcome reported by each worker group whose finalization
    /// frame arrived while it was still a live participant (not yet excused).
    /// Unlike a local child watcher, this is available on every launcher and
    /// cannot miss a failure whose partition arrived before collection stopped;
    /// unlike [`Self::finalized_groups`] it omits a member whose frame only
    /// landed after its excusal, which is a disclosed degradation rather than a
    /// verdict.
    pub(crate) fn judged_exit_codes(&self) -> std::collections::BTreeMap<u32, i32> {
        self.judged_exit_codes.snapshot()
    }

    /// Wait for the shared phaser's fixed process-finalization quorum. Raw
    /// final frames remain separate evidence for excluded-writer retention;
    /// neither an arbitrary subset nor generic phaser closure can release this gate.
    pub(crate) async fn wait_for_planned_worker_group_finalization(
        &self,
        timeout: Duration,
    ) -> Result<(), WorkerGroupTransportError> {
        let planned = self
            .phaser
            .planned_membership()
            .ok_or_else(|| io("finalization has no planned membership"))?;
        // Attach before checking cached completion: replay closes the check/park race.
        let mut subscription = self.phaser.subscribe();
        let wait = async {
            loop {
                let status = self
                    .phaser
                    .gate_status(PROCESS_FINALIZED_GATE_ID)
                    .ok_or_else(|| io("process finalization gate is not installed"))?;
                if status.completed.is_some() {
                    return Ok(());
                }
                if subscription.next().await.is_none() {
                    return Err(io(
                        "phaser closed before process finalization gate completed",
                    ));
                }
            }
        };
        tokio::time::timeout(timeout, wait).await.map_err(|_| {
            let excused = self.phaser.excused_members();
            let expected: std::collections::BTreeSet<u32> = (0..planned)
                .filter(|member| !excused.contains_key(member))
                .collect();
            let done: std::collections::BTreeSet<u32> =
                self.finalized.borrow().keys().copied().collect();
            let missing: Vec<u32> = expected.difference(&done).copied().collect();
            WorkerGroupTransportError::Io(format!(
                "worker group finalize barrier timed out after {timeout:?} with {} of {} \
                 expected worker groups finalized (missing: {missing:?})",
                expected.len() - missing.len(),
                expected.len(),
            ))
        })?
    }
}

#[async_trait::async_trait]
impl crate::distributed::controller::WorkerGroupControlChannel for VeloWorkerGroupControlChannel {
    async fn send_and_await_ack(
        &self,
        worker_group_id: u32,
        control: &WorkerGroupControlV2,
        route_deadline: Duration,
        ack_deadline: Duration,
    ) -> anyhow::Result<WorkerGroupControlAckV2> {
        let body = Bytes::from(control.encode().map_err(anyhow::Error::msg)?);
        let member = MemberId::WorkerGroup(worker_group_id);
        ensure!(
            (worker_group_id as usize) < self.routes.lock().len(),
            "worker group control identity is out of range"
        );
        // Admission precedes the worker's persistent control receiver
        // advertisement. Its authenticated route has a startup budget
        // independent of the phase cancellation drain; a missing route cannot
        // wait forever.
        let (benchmark_id, peer) = tokio::time::timeout(route_deadline, async {
            loop {
                let notified = self.ready.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let route = self
                    .routes
                    .lock()
                    .get(worker_group_id as usize)
                    .and_then(Clone::clone);
                if let Some(route) = route {
                    break route;
                }
                notified.as_mut().await;
            }
        })
        .await
        .map_err(|_| anyhow::anyhow!("worker group control route readiness timed out"))?;
        ensure!(
            benchmark_id == control.benchmark_id,
            "control route benchmark identity mismatch"
        );
        ensure!(
            body.len() <= MAX_DISTRIBUTED_LIVE_FRAME_BYTES,
            "control frame exceeds limit"
        );
        tracing::debug!(worker_group_id, "sending authenticated worker cancel push");
        let reply = self
            .guard
            .submit_controller(member, MacPurpose::ControlPush, body, |peer, wire| {
                let velo = Arc::clone(&self.velo);
                async move {
                    tokio::time::timeout(
                        ack_deadline,
                        velo.unary(HANDLER_CONTROL_PUSH)?
                            .raw_payload(wire)
                            .instance(peer.instance_id())
                            .send(),
                    )
                    .await
                    .map_err(|_| anyhow::anyhow!("worker group control acknowledgement timed out"))?
                    .map_err(|error| anyhow::anyhow!("worker group control push failed: {error}"))
                }
            })
            .await
            .map_err(|_| anyhow::anyhow!("worker group control push was rejected"))??;
        ensure!(
            reply.len() <= MAX_DISTRIBUTED_LIVE_FRAME_BYTES,
            "control ack exceeds limit"
        );
        let bytes = self
            .guard
            .open_worker_response(member, MacPurpose::ControlAck, &peer, reply)
            .map_err(|_| anyhow::anyhow!("worker group control acknowledgement was rejected"))?;
        let ack = WorkerGroupControlAckV2::decode(
            &bytes,
            &control.benchmark_id,
            worker_group_id,
            &control.command_id,
        )
        .map_err(anyhow::Error::msg)?;
        tracing::debug!(worker_group_id, ?ack.outcome, "authenticated worker cancel ack received");
        Ok(ack)
    }
}

/// A worker group's velo client to the controller. Built from a velo instance, the
/// controller's resolved [`PeerInfo`] (obtained via the bootstrap in
/// [`connect`](crate::distributed::transport::connect)), and this worker's
/// process-lifetime [`AdmittedSessionGuard`]. The guard commits when the join
/// exchange (`crate::distributed::run_admission`) completes; every send and inbound open
/// fails closed until then, so a handler installed before the join (the
/// tokenizer-ready receiver) simply rejects frames until admission lands.
pub struct VeloWorkerGroupClient {
    velo: Arc<Velo>,
    controller: PeerInfo,
    /// This client's *own* Velo instance's messenger peer — the exact identity
    /// the controller's admitted roster commits for this worker group, so it is
    /// the only peer identity this client may publish in a payload.
    local_peer: PeerInfo,
    guard: Arc<AdmittedSessionGuard>,
    #[cfg(feature = "test-util")]
    marker_pending_receipts: std::sync::atomic::AtomicUsize,
}

impl VeloWorkerGroupClient {
    /// Register the controller peer so the worker group can address it, and return
    /// the client. The guard need not be committed yet: the join exchange commits
    /// it, and every send/open below fails closed until that commit lands.
    pub fn new(
        velo: Arc<Velo>,
        controller: PeerInfo,
        guard: Arc<AdmittedSessionGuard>,
    ) -> Result<Self, WorkerGroupTransportError> {
        if guard.worker_group_id().is_none() {
            return Err(WorkerGroupTransportError::Authentication(
                "worker group client requires a worker admitted-session guard",
            ));
        }
        velo.register_peer(controller.clone()).map_err(io)?;
        let local_peer = velo.messenger().peer_info();
        Ok(Self {
            velo,
            controller,
            local_peer,
            guard,
            #[cfg(feature = "test-util")]
            marker_pending_receipts: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// This worker group's own planned member identity; messages naming another
    /// worker group are refused before any send.
    fn own_worker_group(&self, worker_group_id: u32) -> Result<(), WorkerGroupTransportError> {
        if self.guard.worker_group_id() != Some(worker_group_id) {
            return Err(WorkerGroupTransportError::Authentication(
                "worker group identity does not match this admitted-session guard",
            ));
        }
        Ok(())
    }

    async fn send_preflight(
        &self,
        message: &WorkerGroupMessage,
    ) -> Result<(), WorkerGroupTransportError> {
        let body = Bytes::from(rmp_serde::to_vec(message).map_err(encode)?);
        self.check_eager_budget(HANDLER_PREFLIGHT, body.len())?;
        let fingerprint = *blake3::hash(&body).as_bytes();
        let deadline = super::connect::RegistrationDeadline::for_registration().instant();
        let mut backoff = Duration::from_millis(25);
        loop {
            let attempt =
                self.guard
                    .submit_worker(MacPurpose::Preflight, body.clone(), |peer, wire| {
                        let velo = self.velo.clone();
                        async move {
                            velo.unary(HANDLER_PREFLIGHT)
                                .map_err(io)?
                                .raw_payload(wire)
                                .instance(peer.instance_id())
                                .send()
                                .await
                                .map_err(io)
                        }
                    });
            // Preflight accounting is synchronous. A silent unary gets a fresh
            // trial, while the whole logical report keeps its original horizon.
            let attempt_deadline =
                deadline.min(tokio::time::Instant::now() + Duration::from_secs(1));
            match tokio::time::timeout_at(attempt_deadline, attempt).await {
                Ok(Ok(Ok(reply))) => {
                    let reply = self
                        .guard
                        .open_controller_response(
                            MacPurpose::PreflightReceipt,
                            &self.controller,
                            reply,
                        )
                        .map_err(|_| {
                            WorkerGroupTransportError::Authentication(
                                "preflight receipt authentication failed",
                            )
                        })?;
                    if reply.len() != 33 || reply[1..] != fingerprint {
                        return Err(WorkerGroupTransportError::Authentication(
                            "preflight receipt identity mismatch",
                        ));
                    }
                    return match reply[0] {
                        1 => Ok(()),
                        _ => Err(WorkerGroupTransportError::Authentication(
                            "controller rejected conflicting preflight report",
                        )),
                    };
                }
                Ok(Err(_)) => {
                    return Err(WorkerGroupTransportError::Authentication(
                        "worker group session is not admitted",
                    ));
                }
                Ok(Ok(Err(_))) => {}
                Err(_) if tokio::time::Instant::now() < deadline => {}
                Err(_) => {
                    return Err(WorkerGroupTransportError::Io(
                        "preflight receipt deadline elapsed".into(),
                    ));
                }
            }
            if tokio::time::timeout_at(deadline, tokio::time::sleep(backoff))
                .await
                .is_err()
            {
                return Err(WorkerGroupTransportError::Io(
                    "preflight receipt deadline elapsed".into(),
                ));
            }
            backoff = (backoff * 2).min(Duration::from_millis(400));
        }
    }

    /// Agree actual issuer widths under one bounded, cancellable rendezvous deadline.
    pub(crate) async fn resolve_marker_floors(
        &self,
        benchmark_id: String,
        worker_group_id: u32,
        worker_slots: u32,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Result<
        aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors,
        WorkerGroupTransportError,
    > {
        self.resolve_marker_floors_until(
            super::marker_floors::MarkerFloorDeclaration {
                benchmark_id,
                worker_group_id,
                worker_slots,
            },
            super::connect::RegistrationDeadline::for_registration(),
            cancellation,
        )
        .await
    }

    async fn resolve_marker_floors_until(
        &self,
        declaration: super::marker_floors::MarkerFloorDeclaration,
        deadline: super::connect::RegistrationDeadline,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Result<
        aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors,
        WorkerGroupTransportError,
    > {
        use super::HANDLER_MARKER_FLOORS;
        use super::marker_floors::{MarkerFloorReceipt, MarkerFloorStatus};
        let body = Bytes::from(rmp_serde::to_vec(&declaration).map_err(encode)?);
        if body.len() > MacPurpose::MarkerFloorRequest.max_payload_bytes() {
            return Err(WorkerGroupTransportError::Encode(
                "marker declaration exceeds admitted budget".into(),
            ));
        }
        self.check_eager_budget(HANDLER_MARKER_FLOORS, body.len())?;
        let fingerprint = *blake3::hash(&body).as_bytes();
        let deadline = deadline.instant();
        let polling = async {
            loop {
                let attempt = self.guard.submit_worker(
                    MacPurpose::MarkerFloorRequest,
                    body.clone(),
                    |peer, wire| {
                        let velo = self.velo.clone();
                        async move {
                            velo.unary(HANDLER_MARKER_FLOORS)
                                .map_err(io)?
                                .raw_payload(wire)
                                .instance(peer.instance_id())
                                .send()
                                .await
                                .map_err(io)
                        }
                    },
                );
                let attempt_deadline =
                    deadline.min(tokio::time::Instant::now() + Duration::from_secs(1));
                match tokio::time::timeout_at(attempt_deadline, attempt).await {
                    Ok(Ok(Ok(reply))) => {
                        let reply = self
                            .guard
                            .open_controller_response(
                                MacPurpose::MarkerFloorReply,
                                &self.controller,
                                reply,
                            )
                            .map_err(|_| {
                                WorkerGroupTransportError::Authentication(
                                    "marker receipt authentication failed",
                                )
                            })?;
                        if reply.len() > MacPurpose::MarkerFloorReply.max_payload_bytes() {
                            return Err(WorkerGroupTransportError::Authentication(
                                "marker receipt exceeds admitted budget",
                            ));
                        }
                        let receipt: MarkerFloorReceipt =
                            rmp_serde::from_slice(&reply).map_err(decode)?;
                        if receipt.declaration != fingerprint {
                            return Err(WorkerGroupTransportError::Authentication(
                                "marker receipt identity mismatch",
                            ));
                        }
                        match receipt.status {
                            MarkerFloorStatus::Resolved(resolved) => return Ok(resolved),
                            MarkerFloorStatus::Pending => {
                                #[cfg(feature = "test-util")]
                                self.marker_pending_receipts
                                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            }
                            MarkerFloorStatus::Rejected | MarkerFloorStatus::Stopped => {
                                return Err(WorkerGroupTransportError::Authentication(
                                    "controller rejected or stopped marker agreement",
                                ));
                            }
                        }
                    }
                    Ok(Err(_)) => {
                        return Err(WorkerGroupTransportError::Authentication(
                            "worker group session is not admitted",
                        ));
                    }
                    Ok(Ok(Err(_))) | Err(_) => {}
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        tokio::select! {
            biased;
            _ = cancellation.cancelled() => Err(WorkerGroupTransportError::Io("marker agreement cancelled".into())),
            result = tokio::time::timeout_at(deadline, polling) => result.map_err(|_| WorkerGroupTransportError::Io("marker agreement deadline elapsed".into()))?,
        }
    }

    async fn send_phase_signal(
        &self,
        message: &WorkerGroupMessage,
    ) -> Result<(), WorkerGroupTransportError> {
        use super::phase_receipts::Disposition;

        let body = Bytes::from(rmp_serde::to_vec(message).map_err(encode)?);
        self.check_eager_budget(HANDLER_PHASE_SIGNAL, body.len())?;
        let fingerprint = *blake3::hash(&body).as_bytes();
        let mut silence_deadline =
            super::connect::RegistrationDeadline::for_registration().instant();
        loop {
            let attempt =
                self.guard
                    .submit_worker(MacPurpose::PhaseSignal, body.clone(), |peer, wire| {
                        let velo = self.velo.clone();
                        async move {
                            velo.unary(HANDLER_PHASE_SIGNAL)
                                .map_err(io)?
                                .raw_payload(wire)
                                .instance(peer.instance_id())
                                .send()
                                .await
                                .map_err(io)
                        }
                    });
            let attempt_deadline =
                silence_deadline.min(tokio::time::Instant::now() + Duration::from_secs(1));
            match tokio::time::timeout_at(attempt_deadline, attempt).await {
                Ok(Ok(Ok(reply))) => {
                    let reply = self
                        .guard
                        .open_controller_response(
                            MacPurpose::PhaseSignalReceipt,
                            &self.controller,
                            reply,
                        )
                        .map_err(|_| {
                            WorkerGroupTransportError::Authentication(
                                "phase receipt authentication failed",
                            )
                        })?;
                    if reply.len() != 33 || reply[1..] != fingerprint {
                        return Err(WorkerGroupTransportError::Authentication(
                            "phase receipt identity mismatch",
                        ));
                    }
                    match reply[0] {
                        value if value == Disposition::Committed as u8 => return Ok(()),
                        value
                            if value == Disposition::Pending as u8
                                || value == Disposition::Busy as u8 =>
                        {
                            // Reachability is not a hook deadline. Targets execute serially;
                            // their configured deadlines belong to the controller.
                            silence_deadline =
                                super::connect::RegistrationDeadline::for_registration().instant();
                        }
                        _ => {
                            return Err(WorkerGroupTransportError::Authentication(
                                "controller rejected or stopped phase signal",
                            ));
                        }
                    }
                }
                Ok(Err(_)) => {
                    return Err(WorkerGroupTransportError::Authentication(
                        "worker group session is not admitted",
                    ));
                }
                Ok(Ok(Err(_))) | Err(_) => {}
            }
            tokio::time::timeout_at(
                silence_deadline,
                tokio::time::sleep(Duration::from_millis(100)),
            )
            .await
            .map_err(|_| {
                WorkerGroupTransportError::Io("phase receipt silence deadline elapsed".into())
            })?;
        }
    }

    /// Unary ship to the controller whose reply is opened against this worker's
    /// committed controller peer under the same purpose.
    async fn submit_unary(
        &self,
        purpose: MacPurpose,
        handler: &'static str,
        body: Bytes,
    ) -> Result<Bytes, WorkerGroupTransportError> {
        let velo = Arc::clone(&self.velo);
        let reply = self
            .guard
            .submit_worker(purpose, body, move |peer, wire| async move {
                velo.unary(handler)
                    .map_err(io)?
                    .raw_payload(wire)
                    .instance(peer.instance_id())
                    .send()
                    .await
                    .map_err(io)
            })
            .await
            .map_err(|_| {
                WorkerGroupTransportError::Authentication("worker group session is not admitted")
            })??;
        self.guard
            .open_controller_response(purpose, &self.controller, reply)
            .map_err(|_| {
                WorkerGroupTransportError::Authentication("controller reply authentication failed")
            })
    }

    /// Retry immutable terminal payloads with fresh MAC framing, bounded by one
    /// logical deadline. Admission/authentication and malformed replies never retry.
    async fn submit_terminal_until(
        &self,
        purpose: MacPurpose,
        handler: &'static str,
        body: Bytes,
        deadline: tokio::time::Instant,
    ) -> Result<Bytes, WorkerGroupTransportError> {
        self.check_eager_budget(handler, body.len())?;
        let mut backoff = Duration::from_millis(25);
        loop {
            if tokio::time::Instant::now() >= deadline {
                return Err(io("terminal receipt retry deadline elapsed"));
            }
            let attempt_deadline =
                deadline.min(tokio::time::Instant::now() + Duration::from_secs(1));
            match tokio::time::timeout_at(
                attempt_deadline,
                self.submit_unary(purpose, handler, body.clone()),
            )
            .await
            {
                Ok(Ok(reply)) => return Ok(reply),
                // Velo erases application refusals into its transport error.
                // Only silence is safely retryable without a typed distinction.
                Ok(Err(error)) => return Err(error),
                Err(_) => {}
            }
            tokio::time::sleep_until(deadline.min(tokio::time::Instant::now() + backoff)).await;
            backoff = (backoff * 2).min(Duration::from_millis(400));
        }
    }

    async fn submit_terminal(
        &self,
        purpose: MacPurpose,
        handler: &'static str,
        body: Bytes,
    ) -> Result<Bytes, WorkerGroupTransportError> {
        self.submit_terminal_until(
            purpose,
            handler,
            body,
            tokio::time::Instant::now() + Duration::from_secs(30),
        )
        .await
    }

    /// The actual eager budget of the exact target and handler (final headers
    /// included), minus this session's MAC framing reserve. The run host
    /// disables implicit rendezvous staging, so this is the whole budget: a
    /// larger frame can never reach the wire.
    fn eager_budget(&self, handler: &'static str) -> usize {
        self.velo
            .messenger()
            .effective_eager_payload(self.controller.instance_id(), handler, None)
            .saturating_sub(self.guard.framing_overhead())
    }

    /// Bound one terminal payload against [`Self::eager_budget`].
    fn check_eager_budget(
        &self,
        handler: &'static str,
        payload_len: usize,
    ) -> Result<(), WorkerGroupTransportError> {
        if payload_len > self.eager_budget(handler) {
            return Err(WorkerGroupTransportError::Encode(format!(
                "{handler} payload exceeds the admitted eager transport budget"
            )));
        }
        Ok(())
    }

    /// Ship one worker group's terminal partition, chunking the serialized body
    /// when it exceeds the eager budget the single-frame path enforces.
    ///
    /// A supported run can fold more records than one authenticated frame
    /// admits. Refusing the frame leaves the controller's terminal barrier
    /// waiting for a partition that never arrives, so the run never terminates;
    /// the chunked carriage carries the identical serialized body instead, and
    /// the controller decodes the same partition either way. Bodies that fit
    /// keep the single-frame path unchanged.
    async fn ship_terminal_partition(
        &self,
        purpose: MacPurpose,
        handler: &'static str,
        kind: TerminalPartitionKind,
        worker_group_id: u32,
        body: Bytes,
        label: &'static str,
    ) -> Result<(), WorkerGroupTransportError> {
        let budget = self.eager_budget(handler);
        if body.len() <= budget {
            let reply = self.submit_terminal(purpose, handler, body).await?;
            return self.open_partition_ack(&reply, label);
        }
        // The shared default already budgets the worst-case MessagePack
        // expansion of a chunk payload against the chunk purpose's authenticated
        // bound; the chunk handler's own eager ceiling caps it further when a
        // deployment lowers that ceiling below the default.
        let chunk_budget = self.eager_budget(HANDLER_TERMINAL_PARTITION_CHUNK);
        let chunk_size = DEFAULT_CHUNK_BYTES.min(chunk_budget).max(1);
        let frames =
            chunk_terminal_partition(kind, worker_group_id, &body, chunk_size).map_err(encode)?;
        for frame in frames {
            let payload = Bytes::from(rmp_serde::to_vec(&frame).map_err(encode)?);
            self.check_eager_budget(HANDLER_TERMINAL_PARTITION_CHUNK, payload.len())?;
            // The chunk purpose's authenticated bound is the tighter ceiling; refuse
            // it here rather than let the MAC seal report it as an admission failure.
            if payload.len() > MacPurpose::TerminalPartitionChunk.max_payload_bytes() {
                return Err(WorkerGroupTransportError::Encode(format!(
                    "{HANDLER_TERMINAL_PARTITION_CHUNK} payload exceeds the chunk purpose's authenticated bound"
                )));
            }
            let reply = self
                .submit_terminal(
                    MacPurpose::TerminalPartitionChunk,
                    HANDLER_TERMINAL_PARTITION_CHUNK,
                    payload,
                )
                .await?;
            self.open_partition_ack(&reply, label)?;
        }
        Ok(())
    }

    /// Decode the controller's terminal-partition acknowledgement.
    fn open_partition_ack(
        &self,
        reply: &Bytes,
        label: &'static str,
    ) -> Result<(), WorkerGroupTransportError> {
        let ack: WorkerGroupAck = rmp_serde::from_slice(reply).map_err(decode)?;
        if !ack.ok {
            return Err(WorkerGroupTransportError::Io(format!(
                "controller nacked {label}"
            )));
        }
        Ok(())
    }

    /// Ship one acknowledged frame and reject a controller nack.
    async fn ship_acknowledged_frame(
        &self,
        purpose: MacPurpose,
        handler: &'static str,
        worker_group_id: u32,
        payload: &(impl serde::Serialize + Sync),
        label: &'static str,
    ) -> Result<(), WorkerGroupTransportError> {
        self.own_worker_group(worker_group_id)?;
        let body = Bytes::from(rmp_serde::to_vec(payload).map_err(encode)?);
        let reply = if matches!(
            purpose,
            MacPurpose::Heartbeat | MacPurpose::CaptureChunk | MacPurpose::CaptureBundle
        ) {
            self.submit_terminal(purpose, handler, body).await?
        } else if matches!(
            purpose,
            MacPurpose::RequestCheckpointChunk | MacPurpose::RequestCheckpointBundle
        ) {
            // Sequence-bearing checkpoint frames are never retried: a lost ack
            // fails the stream instead of offering a duplicate sequence.
            tokio::time::timeout(
                Duration::from_secs(30),
                self.submit_unary(purpose, handler, body),
            )
            .await
            .map_err(|_| io("request checkpoint acknowledgement timed out"))??
        } else {
            self.submit_unary(purpose, handler, body).await?
        };
        let ack: WorkerGroupAck = rmp_serde::from_slice(&reply).map_err(decode)?;
        if !ack.ok {
            return Err(WorkerGroupTransportError::Io(format!(
                "controller nacked {label}"
            )));
        }
        Ok(())
    }

    /// Install a persistent, authenticated cancellation receiver on this Velo instance.
    pub(crate) fn register_control_push_handler(
        &self,
        benchmark_id: String,
        worker_group_id: u32,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
        phase_revisions: Arc<WorkerGroupControlDrain>,
    ) -> Result<(), WorkerGroupTransportError> {
        self.own_worker_group(worker_group_id)?;
        let guard = Arc::clone(&self.guard);
        let applied = Arc::new(parking_lot::Mutex::new(
            std::collections::BTreeSet::<String>::new(),
        ));
        self.velo
            .register_handler(
                Handler::unary_handler_async(HANDLER_CONTROL_PUSH, move |ctx: Context| {
                    let guard = Arc::clone(&guard);
                    let benchmark_id = benchmark_id.clone();
                    let cancellation = cancellation.clone();
                    let applied = applied.clone();
                    let phase_revisions = phase_revisions.clone();
                    async move {
                        if ctx.payload.len()
                            > MAX_DISTRIBUTED_LIVE_FRAME_BYTES + guard.framing_overhead()
                        {
                            return Err(anyhow::anyhow!("AdmissionRejected"));
                        }
                        let opened = guard
                            .open_controller(MacPurpose::ControlPush, &ctx)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                        let control = WorkerGroupControlV2::decode(&opened.payload, &benchmark_id)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                        let outcome = {
                            let mut applied = applied.lock();
                            if applied.len() >= 64 && !applied.contains(&control.command_id) {
                                return Err(anyhow::anyhow!("AdmissionRejected"));
                            }
                            if !applied.insert(control.command_id.clone())
                                || cancellation.is_cancelled()
                            {
                                aiperf_core::protocol::runner_v2::ControlOutcomeV2::AlreadyApplied
                            } else {
                                cancellation.cancel();
                                aiperf_core::protocol::runner_v2::ControlOutcomeV2::Accepted
                            }
                        };
                        // Cancellation before the live/phase execution path began
                        // has no issued phase to drain. Once it has begun, only
                        // its final observation may release the acknowledgement.
                        phase_revisions.complete_if_idle();
                        tracing::debug!(
                            worker_group_id,
                            ?outcome,
                            "worker cancel push latched; awaiting phase drain"
                        );
                        let final_phase_revisions = phase_revisions.wait_final_revisions().await;
                        tracing::debug!(
                            worker_group_id,
                            "worker phase drain finished; sealing cancel ack"
                        );
                        let ack = WorkerGroupControlAckV2 {
                            protocol_version: 2,
                            benchmark_id,
                            worker_group_id,
                            command_id: control.command_id,
                            outcome,
                            final_phase_revisions,
                        };
                        let bytes = ack
                            .encode()
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                        let reply = guard
                            .submit_worker(
                                MacPurpose::ControlAck,
                                Bytes::from(bytes),
                                |_, wire| async move { wire },
                            )
                            .await
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                        if reply.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES {
                            return Err(anyhow::anyhow!("AdmissionRejected"));
                        }
                        Ok(Some(reply))
                    }
                })
                .build(),
            )
            .map_err(io)
    }

    /// Signal this worker group's process-terminal completion to the controller:
    /// every artifact-dir write it will ever make precedes this frame. Unary and
    /// ack'd so the caller knows the controller admitted the signal before the
    /// worker group process exits.
    pub(crate) async fn send_finalized(
        &self,
        worker_group_id: u32,
        exit_code: i32,
        interrupted_by_sigterm: bool,
        deadline: tokio::time::Instant,
    ) -> Result<(), WorkerGroupTransportError> {
        self.own_worker_group(worker_group_id)?;
        let body = Bytes::from(
            rmp_serde::to_vec(&WorkerGroupFinalized {
                worker_group_id,
                exit_code,
                interrupted_by_sigterm,
            })
            .map_err(encode)?,
        );
        let mut backoff = Duration::from_millis(25);
        loop {
            if tokio::time::Instant::now() >= deadline {
                return Err(WorkerGroupTransportError::Io(
                    "process finalization receipt deadline elapsed".into(),
                ));
            }
            // Reenter submission so a timed-out trial never replays MAC bytes.
            let attempt_deadline =
                deadline.min(tokio::time::Instant::now() + Duration::from_secs(1));
            match tokio::time::timeout_at(
                attempt_deadline,
                self.submit_unary(
                    MacPurpose::WorkerGroupFinalized,
                    HANDLER_WORKER_GROUP_FINALIZED,
                    body.clone(),
                ),
            )
            .await
            {
                Ok(result) => {
                    // Returned errors include application refusals. Only silence is
                    // retriable until the transport preserves a typed distinction.
                    let reply = result?;
                    if !reply.is_empty() {
                        return Err(WorkerGroupTransportError::Authentication(
                            "invalid process finalization receipt",
                        ));
                    }
                    return Ok(());
                }
                Err(_) => {
                    let wake = deadline.min(tokio::time::Instant::now() + backoff);
                    tokio::time::sleep_until(wake).await;
                    backoff = (backoff * 2).min(Duration::from_millis(400));
                }
            }
        }
    }

    /// Publish this worker group's persistent control receiver route to the controller.
    pub(crate) async fn advertise_control_receiver(
        &self,
        benchmark_id: &str,
        worker_group_id: u32,
    ) -> Result<(), WorkerGroupTransportError> {
        self.own_worker_group(worker_group_id)?;
        if benchmark_id.is_empty() {
            return Err(WorkerGroupTransportError::Authentication(
                "worker group control route identity is invalid",
            ));
        }
        let ready = WorkerGroupControlReadyV2 {
            protocol_version: 2,
            benchmark_id: benchmark_id.to_owned(),
            worker_group_id,
            peer: rmp_serde::to_vec(&self.local_peer).map_err(encode)?,
        };
        let body = Bytes::from(rmp_serde::to_vec(&ready).map_err(encode)?);
        let _ = self
            .submit_unary(MacPurpose::ControlReady, HANDLER_CONTROL_READY, body)
            .await?;
        tracing::debug!(
            worker_group_id,
            "worker control receiver route acknowledged by controller"
        );
        Ok(())
    }

    pub(crate) fn register_report_committed_handler(
        &self,
    ) -> Result<oneshot::Receiver<()>, WorkerGroupTransportError> {
        let guard = Arc::clone(&self.guard);
        let (sender, receiver) = oneshot::channel();
        let sender = Arc::new(parking_lot::Mutex::new(Some(sender)));
        self.velo
            .register_handler(
                Handler::am_handler_async(HANDLER_REPORT_COMMITTED, move |ctx: Context| {
                    let guard = Arc::clone(&guard);
                    let sender = sender.clone();
                    async move {
                        let Ok(opened) = guard.open_controller(MacPurpose::ReportCommitted, &ctx)
                        else {
                            return Ok(());
                        };
                        let MemberId::WorkerGroup(opened_own) = opened.member;
                        let Ok(body) = rmp_serde::from_slice::<ReportCommittedV1>(&opened.payload)
                        else {
                            return Ok(());
                        };
                        if opened_own != body.worker_group_id {
                            return Ok(());
                        }
                        if let Some(sender) = sender.lock().take() {
                            let _ = sender.send(());
                        }
                        Ok(())
                    }
                })
                .build(),
            )
            .map_err(io)?;
        Ok(receiver)
    }

    /// Register the worker-group-side handler that receives the controller's
    /// tokenizer-ready broadcast. Returns a oneshot that resolves once the
    /// authenticated frame arrives, delivering the resolved bundles. May be
    /// installed before the join commits; it rejects frames until then.
    pub(crate) fn register_tokenizer_ready_handler(
        &self,
    ) -> Result<
        oneshot::Receiver<Result<TokenizerReadyV1, WorkerGroupTransportError>>,
        WorkerGroupTransportError,
    > {
        let guard = Arc::clone(&self.guard);
        let (sender, receiver) = oneshot::channel();
        let sender = Arc::new(parking_lot::Mutex::new(Some(sender)));
        self.velo
            .register_handler(
                Handler::am_handler_async(HANDLER_TOKENIZER_READY, move |ctx: Context| {
                    let guard = Arc::clone(&guard);
                    let sender = sender.clone();
                    async move {
                        let result = guard
                            .open_controller(MacPurpose::TokenizerReady, &ctx)
                            .map_err(|_| {
                                WorkerGroupTransportError::Authentication("tokenizer-ready frame")
                            })
                            .and_then(|opened| {
                                let MemberId::WorkerGroup(opened_own) = opened.member;
                                let ready: TokenizerReadyV1 =
                                    rmp_serde::from_slice(&opened.payload).map_err(|_| {
                                        WorkerGroupTransportError::Authentication(
                                            "tokenizer-ready frame",
                                        )
                                    })?;
                                if opened_own != ready.worker_group_id {
                                    return Err(WorkerGroupTransportError::Authentication(
                                        "tokenizer-ready frame",
                                    ));
                                }
                                Ok(ready)
                            });
                        if let Some(sender) = sender.lock().take() {
                            let _ = sender.send(result);
                        }
                        Ok(())
                    }
                })
                .build(),
            )
            .map_err(io)?;
        Ok(receiver)
    }

    /// This client's own Velo instance's messenger peer, for a test that must
    /// address this instance specifically.
    #[cfg(feature = "test-util")]
    pub fn local_peer(&self) -> PeerInfo {
        self.local_peer.clone()
    }

    /// This worker group's velo instance, for a test that ships a raw frame.
    #[cfg(feature = "test-util")]
    pub fn velo(&self) -> &Arc<Velo> {
        &self.velo
    }

    /// Bind this worker group's end of the controller-owned credit lane.
    ///
    /// Explicit, like every other worker-group inbound handler
    /// ([`register_report_committed_handler`](Self::register_report_committed_handler),
    /// [`register_tokenizer_ready_handler`](Self::register_tokenizer_ready_handler)):
    /// registering a handler is a side effect on the shared Velo instance, so
    /// the caller that will actually drain the lane asks for it. Inbound
    /// commands fail closed until this worker's admitted session commits.
    pub(crate) fn bind_credit_lane(
        &self,
    ) -> Result<VeloWorkerGroupCreditClient, WorkerGroupTransportError> {
        VeloWorkerGroupCreditClient::bind(Arc::clone(&self.velo), Arc::clone(&self.guard))
    }

    pub(crate) async fn send_otel_drain_complete(
        &self,
        worker_group_id: u32,
    ) -> Result<(), WorkerGroupTransportError> {
        self.own_worker_group(worker_group_id)?;
        // This is the terminal transport's last send. Await admission rather
        // than enqueueing an AM which runtime teardown can discard unwritten.
        tokio::time::timeout(
            Duration::from_secs(30),
            self.ship_acknowledged_frame(
                MacPurpose::OtelDrainComplete,
                HANDLER_OTEL_DRAIN_COMPLETE,
                worker_group_id,
                &OtelDrainComplete { worker_group_id },
                "OTLP drain completion",
            ),
        )
        .await
        .map_err(|_| WorkerGroupTransportError::Io("OTLP drain receipt timed out".into()))?
    }

    /// Ship one live observation and wait for the controller's authenticated
    /// admission-and-enqueue receipt before the caller tears down this Velo runtime.
    async fn send_live_snapshot_receipt(
        &self,
        message: &WorkerGroupMessage,
        snapshot: &crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2,
    ) -> Result<(), WorkerGroupTransportError> {
        if self.guard.worker_group_id() != Some(snapshot.worker_group_id)
            || snapshot.protocol_version != 2
            || snapshot.benchmark_id.is_empty()
            || snapshot.accumulator.schema_version != 1
        {
            return Err(WorkerGroupTransportError::Authentication(
                "live snapshot identity is invalid",
            ));
        }
        let body = Bytes::from(rmp_serde::to_vec(message).map_err(encode)?);
        if body.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES {
            return Err(WorkerGroupTransportError::Encode(
                "live snapshot frame exceeds limit".into(),
            ));
        }
        let velo = Arc::clone(&self.velo);
        let reply: Bytes = tokio::time::timeout(
            Duration::from_secs(2),
            self.guard.submit_worker(
                MacPurpose::LiveSnapshot,
                body,
                move |peer, wire| async move {
                    velo.unary(HANDLER_LIVE_SNAPSHOT)
                        .map_err(io)?
                        .raw_payload(wire)
                        .instance(peer.instance_id())
                        .send()
                        .await
                        .map_err(io)
                },
            ),
        )
        .await
        .map_err(|_| WorkerGroupTransportError::Io("live snapshot receipt timed out".into()))?
        .map_err(|_| {
            WorkerGroupTransportError::Authentication("worker group session is not admitted")
        })??;
        let bytes = self
            .guard
            .open_controller_response(MacPurpose::LiveSnapshotReceipt, &self.controller, reply)
            .map_err(|_| {
                WorkerGroupTransportError::Authentication(
                    "live snapshot receipt authentication failed",
                )
            })?;
        WorkerGroupLiveReceiptV2::decode(&bytes, snapshot)
            .map_err(WorkerGroupTransportError::Authentication)?;
        Ok(())
    }
}

#[async_trait::async_trait]
impl WorkerGroupClient for VeloWorkerGroupClient {
    async fn send(
        &mut self,
        message: &WorkerGroupMessage,
    ) -> Result<(), WorkerGroupTransportError> {
        match message {
            WorkerGroupMessage::Preflight {
                worker_group_id, ..
            } => {
                self.own_worker_group(*worker_group_id)?;
                self.send_preflight(message).await?;
            }
            WorkerGroupMessage::Heartbeat {
                worker_group_id, ..
            } => {
                self.ship_acknowledged_frame(
                    MacPurpose::Heartbeat,
                    HANDLER_HEARTBEAT,
                    *worker_group_id,
                    message,
                    "terminal heartbeat",
                )
                .await?;
            }
            WorkerGroupMessage::LiveSnapshot(snapshot) => {
                self.send_live_snapshot_receipt(message, snapshot).await?;
            }
            WorkerGroupMessage::PhaseSignal {
                worker_group_id, ..
            } => {
                self.own_worker_group(*worker_group_id)?;
                self.send_phase_signal(message).await?;
            }
            WorkerGroupMessage::Partition(partition) => {
                self.own_worker_group(partition.worker_group_id())?;
                // Serialize the partition this message already owns: an owned
                // ship here would deep-copy every record in the shard.
                let ship = WorkerGroupPartitionShipRef {
                    worker_group_id: partition.worker_group_id(),
                    partition,
                };
                let body = Bytes::from(rmp_serde::to_vec(&ship).map_err(encode)?);
                self.ship_terminal_partition(
                    MacPurpose::Partition,
                    HANDLER_PARTITION,
                    TerminalPartitionKind::Records,
                    partition.worker_group_id(),
                    body,
                    "partition",
                )
                .await?;
            }
            WorkerGroupMessage::StorePartition(partition) => {
                // Same unary+ack path as `Partition`, over the store handler.
                self.own_worker_group(partition.worker_group_id())?;
                // Borrowed view, as for `Partition`.
                let ship = WorkerGroupStorePartitionShipRef {
                    worker_group_id: partition.worker_group_id(),
                    partition,
                };
                let body = Bytes::from(rmp_serde::to_vec(&ship).map_err(encode)?);
                self.ship_terminal_partition(
                    MacPurpose::StorePartition,
                    HANDLER_STORE_PARTITION,
                    TerminalPartitionKind::Store,
                    partition.worker_group_id(),
                    body,
                    "store partition",
                )
                .await?;
            }
            WorkerGroupMessage::TerminalPartitionChunk(_) => {
                // The chunked carriage is built inside `ship_terminal_partition`
                // from a whole body; a caller cannot hand the transport one
                // pre-made chunk.
                return Err(WorkerGroupTransportError::Encode(
                    "terminal partition chunks are built by the transport".to_owned(),
                ));
            }
            WorkerGroupMessage::CaptureChunk(chunk) => {
                self.ship_acknowledged_frame(
                    MacPurpose::CaptureChunk,
                    HANDLER_CAPTURE_CHUNK,
                    chunk.worker_group_id,
                    chunk.as_ref(),
                    "capture chunk",
                )
                .await?;
            }
            WorkerGroupMessage::CaptureBundle(bundle) => {
                self.ship_acknowledged_frame(
                    MacPurpose::CaptureBundle,
                    HANDLER_CAPTURE_BUNDLE,
                    bundle.worker_group_id,
                    bundle.as_ref(),
                    "capture bundle",
                )
                .await?;
            }
            WorkerGroupMessage::RequestCheckpointChunk(chunk) => {
                self.ship_acknowledged_frame(
                    MacPurpose::RequestCheckpointChunk,
                    HANDLER_REQUEST_CHECKPOINT_CHUNK,
                    chunk.worker_group_id,
                    chunk.as_ref(),
                    "request checkpoint chunk",
                )
                .await?;
            }
            WorkerGroupMessage::RequestCheckpointBundle(bundle) => {
                self.ship_acknowledged_frame(
                    MacPurpose::RequestCheckpointBundle,
                    HANDLER_REQUEST_CHECKPOINT_BUNDLE,
                    bundle.worker_group_id,
                    bundle.as_ref(),
                    "request checkpoint bundle",
                )
                .await?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finalization_snapshot_cannot_overtake_an_accepted_arrival() {
        use crate::distributed::phaser::MemberExcusal;

        for complete_by_excusal in [false, true] {
            let phaser = Phaser::with_planned_membership(2);
            phaser
                .open_gate_deferred(
                    PROCESS_FINALIZED_GATE_ID,
                    PhaseTransition::GateCompleted(PROCESS_FINALIZED_GATE_ID),
                )
                .unwrap();
            phaser.advance(PhaseTransition::Started);
            let arrived = Arc::new(std::sync::Barrier::new(2));
            let release = Arc::new(std::sync::Barrier::new(2));
            let verdicts = Arc::new(FinalizedWorkerVerdicts {
                after_arrival: Some(Box::new({
                    let arrived = arrived.clone();
                    let release = release.clone();
                    move || {
                        arrived.wait();
                        release.wait();
                    }
                })),
                ..Default::default()
            });
            let arrival = std::thread::spawn({
                let phaser = phaser.clone();
                let verdicts = verdicts.clone();
                move || verdicts.record(&phaser, 1, 1)
            });
            arrived.wait();
            // Freeze the failed arrival before its verdict insertion. Both a
            // second arrival and a concurrent exclusion can now cover quorum.
            if complete_by_excusal {
                phaser
                    .exclude_member(0, MemberExcusal::CancelTermination)
                    .unwrap();
            } else {
                phaser.arrive(PROCESS_FINALIZED_GATE_ID, 0).unwrap();
            }
            phaser.complete_gate(PROCESS_FINALIZED_GATE_ID);
            assert!(
                phaser
                    .gate_status(PROCESS_FINALIZED_GATE_ID)
                    .unwrap()
                    .completed
                    .is_some()
            );
            // The controller uses snapshot(), which takes precisely this lock:
            // it must block rather than see a complete gate with no failed exit.
            let snapshot_is_blocked = verdicts.exit_codes.try_lock().is_none();
            release.wait();
            arrival.join().unwrap().unwrap();
            assert!(snapshot_is_blocked);
            assert_eq!(verdicts.snapshot(), [(1, 1)].into_iter().collect());
        }
    }

    #[test]
    fn genuine_successor_failure_supersedes_success_but_never_erases_failure() {
        for initial in [0, 130] {
            let phaser = Phaser::with_planned_membership(1);
            phaser
                .open_gate_deferred(
                    PROCESS_FINALIZED_GATE_ID,
                    PhaseTransition::GateCompleted(PROCESS_FINALIZED_GATE_ID),
                )
                .unwrap();
            phaser.advance(PhaseTransition::Started);
            let verdicts = FinalizedWorkerVerdicts::default();
            verdicts.record(&phaser, 0, initial).unwrap();
            verdicts.record(&phaser, 0, 1).unwrap();
            assert_eq!(verdicts.snapshot(), [(0, 1)].into_iter().collect());
        }

        let phaser = Phaser::with_planned_membership(1);
        phaser
            .open_gate_deferred(
                PROCESS_FINALIZED_GATE_ID,
                PhaseTransition::GateCompleted(PROCESS_FINALIZED_GATE_ID),
            )
            .unwrap();
        phaser.advance(PhaseTransition::Started);
        let verdicts = FinalizedWorkerVerdicts::default();
        verdicts.record(&phaser, 0, 1).unwrap();
        verdicts.record(&phaser, 0, 0).unwrap();
        assert_eq!(verdicts.snapshot(), [(0, 1)].into_iter().collect());
    }

    #[tokio::test]
    async fn otel_drain_ignores_never_released_worker_groups() {
        let barrier = OtelDrainBarrier::new(2);
        barrier.release(0).expect("release survivor");
        barrier.complete(0).expect("survivor drained");
        let wait = barrier.await_all();
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_ready());
    }

    #[tokio::test]
    async fn otel_drain_waits_for_pending_released_worker_groups() {
        let barrier = OtelDrainBarrier::new(2);
        barrier.release(0).expect("release survivor");
        let wait = barrier.await_all();
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());
        barrier.complete(0).expect("survivor drained");
        assert!(futures::poll!(&mut wait).is_ready());
    }

    #[test]
    fn otel_drain_acknowledgement_requires_a_report_release() {
        let barrier = OtelDrainBarrier::new(1);

        assert!(barrier.complete(0).is_err());
        barrier.release(0).expect("release worker group");
        barrier.complete(0).expect("accept released worker group");
    }
}

/// Timing-free access to production control-plane owners for integration proof.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;
