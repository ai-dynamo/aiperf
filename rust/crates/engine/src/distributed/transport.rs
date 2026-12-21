// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The cross-node communication seam — heartbeats, phase signals, and partitions from
//! worker groups to the controller.
//!
//! - [`WorkerGroupClient`] (the worker group) sends messages. It is **async** — the velo impl
//!   ([`velo_transport::VeloWorkerGroupClient`]) drives an async messaging client. A worker group
//!   sends a handful of control messages plus one final partition, never on its
//!   per-request hot path.
//! - [`ControllerTransport`] (the controller) receives a merged stream of every
//!   worker group's messages. The velo impl ([`velo_transport::VeloControllerTransport`])
//!   registers named velo handlers that push each decoded message into one channel.
//!
//! **Wire encoding.** Message bodies are MessagePack (`rmp-serde`) carried as
//! velo raw payloads rather than velo's typed JSON payloads because the sketches
//! in [`MetricsHeartbeat`] anchor `min = +inf` and the records carry NaN metric
//! values, neither of which JSON can round-trip.

use serde::{Deserialize, Serialize};

use crate::distributed::capture::WorkerGroupCaptureBundleV1;
use crate::distributed::chunk::BoundedChunkV1;
use crate::distributed::heartbeat::MetricsHeartbeat;
use crate::distributed::partition_chunk::TerminalPartitionChunkV1;
use crate::distributed::shard::{ColumnStorePartition, RecordsShardPartition};
use crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2;

/// Public, secret-free identity of a controller's per-run artifact TLS channel.
///
/// The certificate is delivered beside the worker group envelope over Velo. The matching
/// private key never leaves the controller process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactChannelServerConfig {
    server_certificate_der: Vec<u8>,
    /// Actual bound port, authenticated with the channel identity during admission.
    listen_port: u16,
    /// Authenticated flow policy: this controller expects record transfers.
    /// Actual upload authorization remains the server's role/path capability.
    record_receiver_expected: bool,
}

impl ArtifactChannelServerConfig {
    pub(crate) fn new(server_certificate_der: Vec<u8>, listen_port: u16) -> Self {
        Self {
            server_certificate_der,
            listen_port,
            record_receiver_expected: false,
        }
    }

    pub(crate) fn with_record_receiver(mut self, expected: bool) -> Self {
        self.record_receiver_expected = expected;
        self
    }

    pub(crate) fn listen_port(&self) -> u16 {
        self.listen_port
    }

    pub(crate) fn record_receiver_expected(&self) -> bool {
        self.record_receiver_expected
    }

    pub(crate) fn server_certificate_der(&self) -> &[u8] {
        &self.server_certificate_der
    }
}

#[cfg(test)]
mod artifact_channel_policy_tests {
    use super::ArtifactChannelServerConfig;

    #[test]
    fn record_receiver_flow_policy_is_explicit_and_round_trips() {
        for expected in [false, true] {
            let config = ArtifactChannelServerConfig::new(vec![1, 2, 3], 43123)
                .with_record_receiver(expected);
            let encoded = serde_json::to_value(&config).unwrap();
            let decoded: ArtifactChannelServerConfig =
                serde_json::from_value(encoded.clone()).unwrap();
            assert_eq!(decoded.record_receiver_expected(), expected);
            assert_eq!(decoded.listen_port(), 43123);
            let mut missing_port = encoded.clone();
            missing_port.as_object_mut().unwrap().remove("listen_port");
            assert!(serde_json::from_value::<ArtifactChannelServerConfig>(missing_port).is_err());
            let mut missing = encoded;
            missing
                .as_object_mut()
                .unwrap()
                .remove("record_receiver_expected");
            assert!(
                serde_json::from_value::<ArtifactChannelServerConfig>(missing)
                    .unwrap_err()
                    .to_string()
                    .contains("record_receiver_expected")
            );
        }
    }
}

/// Discovery-free Velo construction and endpoint-based controller connection.
pub mod connect;
// Velo distribution for the dataset fan-out data plane.
pub mod dataset_velo;
// Velo distribution for the monotonic phaser control plane.
#[cfg(not(feature = "test-util"))]
pub(crate) mod marker_floors;
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod marker_floors;
mod phase_receipts;
pub mod phaser_velo;
// Velo-backed worker-group↔controller transport (worker group client + controller endpoint), gated on the `distributed` feature.
pub mod velo_transport;

/// One per-worker-group phase-barrier signal surfaced to the controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkerGroupPhaseSignal {
    /// The worker group has reached the named phase barrier and is waiting for controller action.
    Ready,
    /// The worker group has completed the named phase and is acknowledging it to the controller.
    Complete,
    /// Runtime-active warmup collection is ready with its post-END budget.
    ReadyWithBudget { budget_ns: i64 },
    /// Fail this warmup gate after a local setup, workload, or completion failure.
    Abort,
    /// The worker reached warmup END/final local barrier.
    WarmupEnd,
}

/// One self-attributing message from a worker group to the controller. A worker group sends
/// control messages, an acknowledged terminal heartbeat, and its terminal partition;
/// the controller waits for terminal partitions, capture bundles, and terminal
/// heartbeats from non-excluded groups, so no explicit hello/goodbye framing is needed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WorkerGroupMessage {
    /// Result of a worker-group-local replay capability check, sent after envelope fetch
    /// and before the controller may release START.
    Preflight {
        /// Reporting worker group identity.
        worker_group_id: u32,
        /// Successful capability check or a diagnostic refusal.
        result: Result<(), String>,
    },
    /// The worker group's final counters + saturation + latency sketches. The controller
    /// acknowledges bounded-channel enqueue before the worker may send its partition.
    /// Boxed so it does not inflate the smaller `Partition` variant's channel footprint.
    Heartbeat {
        /// The reporting worker group's identifier.
        worker_group_id: u32,
        /// The worker group's counters + saturation + latency sketches.
        heartbeat: Box<MetricsHeartbeat>,
    },
    /// One worker group's periodic live-presentation snapshot: per-phase
    /// lifecycle state plus the mergeable metrics accumulator, sent on the
    /// configured live cadence in addition to — never in place of —
    /// [`Self::Heartbeat`], whose end-of-run aggregate report assembly still
    /// depends on. Boxed (like [`Heartbeat`](Self::Heartbeat)) so it does not
    /// inflate every slot of the controller's message channel.
    LiveSnapshot(Box<WorkerGroupLiveSnapshotV2>),
    /// A control-plane phase signal the controller later aggregates into exact
    /// cross-worker-group phase barriers.
    PhaseSignal {
        /// The reporting worker group's identifier.
        worker_group_id: u32,
        /// The named phase gate the signal belongs to.
        phase: String,
        /// Which barrier point the worker group is reporting.
        signal: WorkerGroupPhaseSignal,
    },
    /// The worker group's records-shard partition, sent once at run end. The partition
    /// carries its own `worker_group_id`. Boxed (like [`Heartbeat`](Self::Heartbeat)) so
    /// it does not inflate every slot of the controller's message channel.
    Partition(Box<RecordsShardPartition>),
    /// The worker group's pre-accumulated column-store partition, sent once at run end in
    /// place of [`Self::Partition`] when the worker group ran metrics-only exact folding: it
    /// folded its records into its own EXACT accumulator and dropped them, so it has
    /// no record `Vec` to ship — it ships the folded store instead. The controller
    /// appends every worker group's store ([`merge_store_partitions`](crate::distributed::merge_store_partitions))
    /// into the merged report (within-tolerance summary, not byte-exact — see
    /// [`ColumnStorePartition`]). The partition carries its own `worker_group_id`. Boxed (like
    /// [`Heartbeat`](Self::Heartbeat)) so this — the largest variant by far, a whole
    /// folded store — does not inflate every slot of the controller's message channel.
    StorePartition(Box<ColumnStorePartition>),
    /// One bounded slice of a worker group's serialized terminal partition body,
    /// sent in place of [`Self::Partition`]/[`Self::StorePartition`] when that
    /// body exceeds the eager frame budget. The controller reassembles the body
    /// and inserts the same partition the single-frame path would have. Boxed so
    /// its payload buffer does not inflate every slot of the controller's
    /// message channel.
    TerminalPartitionChunk(Box<TerminalPartitionChunkV1>),
    /// One bounded slice of the worker group's exact-record capture artifact, sent only
    /// when the run plan's capture requirements asked for exact records. Boxed
    /// so its payload buffer does not inflate every slot of the controller's
    /// message channel.
    CaptureChunk(Box<BoundedChunkV1>),
    /// The worker group's mandatory folded capture bundle, sent exactly once after its
    /// last [`Self::CaptureChunk`] — including when it emitted none, since a
    /// missing bundle is the controller's only signal that a worker group went silent.
    CaptureBundle(Box<WorkerGroupCaptureBundleV1>),
    /// One acknowledged byte range in the live per-request checkpoint stream.
    RequestCheckpointChunk(Box<RequestCheckpointChunk>),
    /// Terminal counts proving one worker group's checkpoint stream closed whole.
    RequestCheckpointBundle(Box<RequestCheckpointBundle>),
}

/// One bounded, sequenced byte range in a worker group's live JSONL stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestCheckpointChunk {
    /// Zero-based identifier of the emitting worker group.
    pub worker_group_id: u32,
    /// Zero-based position in this worker group's checkpoint stream.
    pub sequence: u64,
    /// Complete byte range; row boundaries are reassembled by the controller.
    pub bytes: Vec<u8>,
}

/// Terminal receipt for one worker group's live request-checkpoint stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestCheckpointBundle {
    /// Zero-based identifier of the emitting worker group.
    pub worker_group_id: u32,
    /// Number of chunks emitted, equal to the next expected sequence.
    pub chunk_count: u64,
    /// Number of complete JSONL rows emitted.
    pub row_count: u64,
    /// Total unframed JSONL bytes emitted.
    pub byte_length: u64,
}

/// Velo handler name: worker group → controller terminal heartbeat (unary).
/// The acknowledgement proves bounded-channel enqueue before partition shipment.
pub const HANDLER_HEARTBEAT: &str = "aiperf.distributed.worker_group.heartbeat";
/// velo handler name: worker group → controller periodic live snapshot (unary).
/// The admitted-session reply confirms successful enqueue in the bounded
/// collection channel before a short-lived sender exits.
pub const HANDLER_LIVE_SNAPSHOT: &str = "aiperf.distributed.worker_group.live_snapshot";
/// velo handler name: worker group → controller preflight result (committed unary receipt).
pub const HANDLER_PREFLIGHT: &str = "aiperf.distributed.worker_group.preflight";
/// velo handler name: worker group → controller phase signal (Pending/Committed unary receipt).
pub const HANDLER_PHASE_SIGNAL: &str = "aiperf.distributed.worker_group.phase_signal";
/// Admitted worker width declaration and common marker allocation rendezvous.
pub const HANDLER_MARKER_FLOORS: &str = "aiperf.distributed.worker_group.marker_floors";
/// velo handler name: worker group → controller records-shard partition ship (unary; the
/// reply is an rmp [`WorkerGroupAck`]).
pub const HANDLER_PARTITION: &str = "aiperf.distributed.worker_group.partition";
/// velo handler name: worker group → controller column-store partition ship (unary; the
/// reply is an rmp [`WorkerGroupAck`]). The exact-fold sibling of
/// [`HANDLER_PARTITION`]: a metrics-only worker group ships its folded store, not a record
/// `Vec`.
pub const HANDLER_STORE_PARTITION: &str = "aiperf.distributed.worker_group.store_partition";
/// velo handler name: worker group → controller terminal-partition chunk (unary; the
/// reply is an rmp [`WorkerGroupAck`]). Carries one bounded slice of a serialized
/// [`WorkerGroupPartitionShip`] or [`WorkerGroupStorePartitionShip`] body when that body
/// exceeds the eager frame budget the single-frame handlers above enforce. Unary so a
/// worker group cannot outrun the controller's reassembly: each chunk is acknowledged
/// before the next is offered.
pub const HANDLER_TERMINAL_PARTITION_CHUNK: &str =
    "aiperf.distributed.worker_group.terminal_partition_chunk";
/// velo handler name: worker group → controller exact-records capture chunk (unary; the
/// reply is an rmp [`WorkerGroupAck`]). Unary so a worker group cannot outrun the controller's
/// assembly: each chunk is acknowledged before the next is offered.
pub const HANDLER_CAPTURE_CHUNK: &str = "aiperf.distributed.worker_group.capture_chunk";
/// velo handler name: worker group → controller folded capture bundle (unary; the reply
/// is an rmp [`WorkerGroupAck`]). Closes the worker group's capture.
pub const HANDLER_CAPTURE_BUNDLE: &str = "aiperf.distributed.worker_group.capture_bundle";
/// velo handler name: worker group → controller live request-checkpoint chunk.
pub const HANDLER_REQUEST_CHECKPOINT_CHUNK: &str =
    "aiperf.distributed.worker_group.request_checkpoint_chunk";
/// velo handler name: worker group → controller request-checkpoint closing receipt.
pub const HANDLER_REQUEST_CHECKPOINT_BUNDLE: &str =
    "aiperf.distributed.worker_group.request_checkpoint_bundle";
/// Velo handler name: controller-to-worker-group report-commit release.
pub const HANDLER_REPORT_COMMITTED: &str = "aiperf.distributed.controller.report_committed";
/// Velo handler name: controller-to-worker-group tokenizer-ready broadcast.
pub const HANDLER_TOKENIZER_READY: &str = "aiperf.distributed.controller.tokenizer_ready";
/// Authenticated worker-group advertisement of its persistent control receiver.
pub const HANDLER_CONTROL_READY: &str = "aiperf.distributed.worker_group.control_ready";
/// Admitted controller-to-worker-group cancellation request with a matching-domain unary ack.
pub const HANDLER_CONTROL_PUSH: &str = "aiperf.distributed.controller.control_push";
/// Velo handler name: worker-group-to-controller native OTLP drain acknowledgement
/// (unary; waits for an rmp [`WorkerGroupAck`] before terminal transport teardown).
pub const HANDLER_OTEL_DRAIN_COMPLETE: &str = "aiperf.distributed.worker_group.otel_drain_complete";
/// Velo handler name: worker-group-to-controller process-terminal completion signal
/// (unary, ack'd). A worker group sends it once, after its engine terminal phase has
/// finished every artifact-dir write, immediately before process exit. A controller
/// whose private scratch hosts co-located worker-group artifact dirs awaits one per
/// surviving worker group before that scratch may be released.
pub const HANDLER_WORKER_GROUP_FINALIZED: &str = "aiperf.distributed.worker_group.finalized";

/// Authenticated worker-group process-terminal completion signal. Every write the
/// worker group will ever make into its run-scoped artifact dir precedes this frame.
/// The admission seal binds the identity; the exit code carries the terminal result
/// that a partition shipped before report/export completion cannot establish.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerGroupFinalized {
    /// Worker group that finished its terminal artifact writes.
    pub worker_group_id: u32,
    /// Native worker-group process result after all report and exporter writes.
    pub exit_code: i32,
    /// True only for a process SIGTERM whose sole terminal cause is typed interruption.
    /// An ordinary exit 1 or a signal concurrent with an exporter failure is not recoverable.
    pub interrupted_by_sigterm: bool,
}

/// Authenticated acknowledgement that a worker released and drained its native OTLP lane.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OtelDrainComplete {
    /// Worker group that released its local native OTLP lane.
    pub worker_group_id: u32,
}

/// A worker group's records-shard partition payload inside an authenticated frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerGroupPartitionShip {
    /// Identity repeated in the payload and checked against the authenticated role.
    pub worker_group_id: u32,
    /// The worker group's records-shard partition.
    pub partition: RecordsShardPartition,
}

/// Serialization-only borrowed view of [`WorkerGroupPartitionShip`].
///
/// The sender already owns the partition; this lets it hand `rmp_serde` that
/// value instead of deep-copying the whole record set into an owned ship. The
/// wire shape is the owned struct's — the field names, order and types must
/// stay identical, and `borrowed_ship_encodes_identically_to_the_owned_ship`
/// pins that.
#[derive(Serialize)]
pub(crate) struct WorkerGroupPartitionShipRef<'a> {
    /// Identity repeated in the payload and checked against the authenticated role.
    pub worker_group_id: u32,
    /// The worker group's records-shard partition.
    pub partition: &'a RecordsShardPartition,
}

/// A worker group's column-store partition payload inside an authenticated frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerGroupStorePartitionShip {
    /// Identity repeated in the payload and checked against the authenticated role.
    pub worker_group_id: u32,
    /// The worker group's folded column-store partition.
    pub partition: ColumnStorePartition,
}

/// Serialization-only borrowed view of [`WorkerGroupStorePartitionShip`]. See
/// [`WorkerGroupPartitionShipRef`].
#[derive(Serialize)]
pub(crate) struct WorkerGroupStorePartitionShipRef<'a> {
    /// Identity repeated in the payload and checked against the authenticated role.
    pub worker_group_id: u32,
    /// The worker group's folded column-store partition.
    pub partition: &'a ColumnStorePartition,
}

/// Generic controller acknowledgement reply (rmp), returned from the partition
/// handler so the worker group knows its shard was received before exiting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerGroupAck {
    /// Whether the controller accepted the message.
    pub ok: bool,
}

/// The worker group side of the seam: sends [`WorkerGroupMessage`]s to the controller. Async
/// because the velo messaging client is async (a worker group sends only a few control
/// messages, off its per-request hot path).
#[async_trait::async_trait]
pub trait WorkerGroupClient {
    /// Sends one message, awaiting until it is handed to the transport.
    async fn send(&mut self, message: &WorkerGroupMessage)
    -> Result<(), WorkerGroupTransportError>;
}

/// A controller-local input and the exact admission that authenticated its bytes.
///
/// This is deliberately not serializable: wire payloads never supply admission
/// authority. Queuing an input preserves its identity even if its sender is replaced.
#[derive(Clone)]
pub struct Inbound<T> {
    incarnation: Option<crate::distributed::admitted_session::AdmittedIncarnation>,
    payload: T,
}

impl<T> Inbound<T> {
    pub(crate) fn authenticated(
        incarnation: crate::distributed::admitted_session::AdmittedIncarnation,
        payload: T,
    ) -> Self {
        Self {
            incarnation: Some(incarnation),
            payload,
        }
    }

    /// Construct an explicitly unauthenticated input for scripted transports only.
    #[cfg(any(test, feature = "test-util"))]
    pub fn scripted(payload: T) -> Self {
        Self {
            incarnation: None,
            payload,
        }
    }

    /// Borrow the decoded payload without discarding its admission identity.
    pub fn payload(&self) -> &T {
        &self.payload
    }

    /// Borrow the admission identity for scripted/test transport controls.
    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn incarnation(
        &self,
    ) -> Option<&crate::distributed::admitted_session::AdmittedIncarnation> {
        self.incarnation.as_ref()
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        Option<crate::distributed::admitted_session::AdmittedIncarnation>,
        T,
    ) {
        (self.incarnation, self.payload)
    }
}

impl<T> std::fmt::Debug for Inbound<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Inbound")
            .field("authenticated", &self.incarnation.is_some())
            .finish_non_exhaustive()
    }
}

/// The controller side of the seam: a merged stream of every worker group's messages.
#[async_trait::async_trait]
pub trait ControllerTransport {
    /// Receives the next message from any worker group, or `None` once the stream closes.
    async fn recv(
        &mut self,
    ) -> Result<Option<Inbound<WorkerGroupMessage>>, WorkerGroupTransportError>;

    /// Receive an already-queued message without polling or awaiting. `None`
    /// means empty or closed, never an executor-requested cooperative yield.
    fn try_recv(
        &mut self,
    ) -> Result<Option<Inbound<WorkerGroupMessage>>, WorkerGroupTransportError>;
}

/// Error encoding, decoding, or transporting a [`WorkerGroupMessage`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WorkerGroupTransportError {
    /// A message could not be encoded.
    #[error("failed to encode worker group message: {0}")]
    Encode(String),
    /// A message could not be decoded.
    #[error("failed to decode worker group message: {0}")]
    Decode(String),
    /// A transport (velo send/receive, connection) failure.
    #[error("worker group transport io error: {0}")]
    Io(String),
    /// A controller handler was not published before the registration deadline.
    #[error("worker group transport readiness timed out for handler {handler}")]
    ReadinessTimeout {
        /// Handler whose typed publication was awaited.
        handler: &'static str,
    },
    /// A constant, redacted authentication failure.
    #[error("worker group transport authentication failed: {0}")]
    Authentication(&'static str),
}

#[cfg(test)]
mod inbound_tests {
    use super::Inbound;

    #[test]
    fn scripted_input_is_explicit_and_debug_never_discloses_payload() {
        let input = Inbound::scripted("private-payload");
        assert!(input.incarnation().is_none());
        assert_eq!(input.payload(), &"private-payload");
        assert_eq!(format!("{input:?}"), "Inbound { authenticated: false, .. }");
        let (incarnation, payload) = input.into_parts();
        assert!(incarnation.is_none());
        assert_eq!(payload, "private-payload");
    }
}

#[cfg(test)]
mod borrowed_ship_tests {
    use super::{
        ColumnStorePartition, RecordsShardPartition, WorkerGroupPartitionShip,
        WorkerGroupPartitionShipRef, WorkerGroupStorePartitionShip,
        WorkerGroupStorePartitionShipRef,
    };
    use aiperf_core::model::metrics::ingest::RecordIngest;
    use aiperf_core::model::metrics::window::Phase;
    use aiperf_results::metrics::accumulator::MetricsAccumulator;

    fn sample_partition(worker_group_id: u32) -> RecordsShardPartition {
        let mut record = RecordIngest::minimal(1_000, 5_000, Phase::Profiling);
        record.request_index = Some(worker_group_id as usize);
        RecordsShardPartition::new(worker_group_id, vec![record]).with_graph_allocation(Some(
            aiperf_workloads::graph::placement::PreparedGraphAllocation::new(2).unwrap(),
        ))
    }

    fn sample_store_partition(worker_group_id: u32) -> ColumnStorePartition {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&RecordIngest::minimal(1_000, 5_000, Phase::Profiling));
        ColumnStorePartition::from_accumulator(worker_group_id, &accumulator).with_graph_allocation(
            Some(aiperf_workloads::graph::placement::PreparedGraphAllocation::new(2).unwrap()),
        )
    }

    fn rmp<T: serde::Serialize>(value: &T) -> Vec<u8> {
        rmp_serde::to_vec(value).expect("encode test frame")
    }

    /// The borrowed ship views exist so a sender can serialize the partition it
    /// already owns instead of deep-copying it into an owned ship. They must
    /// encode byte-for-byte what the owned structs encode, or the wire contract
    /// changes.
    #[test]
    fn borrowed_ship_encodes_identically_to_the_owned_ship() {
        let partition = sample_partition(3);
        assert_eq!(
            rmp(&WorkerGroupPartitionShip {
                worker_group_id: 3,
                partition: partition.clone(),
            }),
            rmp(&WorkerGroupPartitionShipRef {
                worker_group_id: 3,
                partition: &partition,
            }),
            "the borrowed records-shard ship must encode exactly as the owned one"
        );

        let store = sample_store_partition(3);
        assert_eq!(
            rmp(&WorkerGroupStorePartitionShip {
                worker_group_id: 3,
                partition: store.clone(),
            }),
            rmp(&WorkerGroupStorePartitionShipRef {
                worker_group_id: 3,
                partition: &store,
            }),
            "the borrowed column-store ship must encode exactly as the owned one"
        );
    }
}
