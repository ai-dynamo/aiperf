// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-host distributed execution: worker-group/controller coordination,
//! artifact shipping, and the velo transport.
//!
//! Sits *above* `crate::runtime` (depends on it) because it calls
//! `aiperf_workloads::input::graph_input`/`execute`/`registry` for real business logic
//! (agent-recording dataset assignment, artifact path resolution, exact-fold
//! detection, transport/clock descriptors). Registers
//! [`crate::kernel::distributed_hooks::DistributedExecutionHooks`] as an
//! [`crate::runtime::extensions::AIPerfExtension`] so `crate::runtime`'s own
//! `execute/` can call the heavy machinery without depending on this module
//! directly.

mod accuracy_partition;
pub mod admitted_session;
mod artifact_custody;
pub mod artifact_shipping;
pub mod controller;
mod controller_presentation;
// Velo-transported artifact receive path.
pub mod agentic_routing;
pub mod artifact_velo;
pub mod broadcast;
pub mod capture;
// Bounded, digest-bearing byte chunks shared by the terminal stream's chunked carriages.
pub mod chunk;
pub mod corpus_draw;
pub mod credit;
pub mod dataset_session;
pub mod dispatch_state;
pub mod fixed_schedule_cursor;
pub mod graph_loop_cursor;
/// Graph lifecycle and partitioned node-control directives.
pub mod graph_phase_control;
/// Foundation token/MAC join, planned membership and secret-free run contracts.
pub mod join;
/// Deterministic `(worker_group_id, worker_group_count)` work partition, owned by
/// `aiperf_core::model::distributed`.
pub(crate) use aiperf_core::model::distributed as partition;
/// Live distributed metrics heartbeats, owned by `aiperf_core::model::distributed`.
pub(crate) use aiperf_core::model::distributed::heartbeat;
/// Dense global dispatch-ordinal assignment, owned by `aiperf_core::model::distributed`.
pub(crate) use aiperf_core::model::distributed::issuance;
// Chunked carriage for a terminal partition that does not fit one eager frame.
pub mod partition_chunk;
pub mod phaser;
/// Bounded admitted dataset/artifact pull primitives.
pub mod rendezvous_pull;
pub mod request_checkpoint;
pub mod shard;
// Controller-side `user_centric` population simulation: the per-phase cursor
// that owns arrival timing for a closed-loop user population.
pub mod user_centric_cursor;
/// Empty module: the deterministic, mergeable t-digest quantile sketch lives in
/// `aiperf_core::model::report::sketch`.
///
/// `aiperf_core::model::report` cannot depend on `aiperf_results::metrics`, so
/// its sketch tests keep a local copy of the report percentile constant.
pub mod sketch {}
/// Controller-to-worker-group streaming capability agreement propagation.
#[cfg(feature = "streaming")]
pub mod streaming_capability;
/// Deterministic sticky session placement and the no-early-issue fence.
#[cfg(feature = "streaming")]
pub mod streaming_placement;
pub mod transport;

pub use capture::{
    AssembledCapture, CaptureAssembler, CaptureTransferError, FoldedProjection,
    ReplayTerminalEvidence, WorkerGroupCaptureBundleV1,
};
pub use chunk::{
    BoundedChunkV1, CHUNK_FRAME_FIXED_BYTES, ChunkReassembly, ChunkTransferError,
    DEFAULT_CHUNK_BYTES, MAX_CHUNK_BYTES, MAX_CHUNKS_PER_TRANSFER, MAX_TRANSFER_BYTES,
    chunk_payload,
};
pub use heartbeat::{
    HeartbeatAccumulator, HeartbeatCounters, HeartbeatSaturation, MetricsHeartbeat,
};
pub use issuance::{DirectIssuanceAuthority, DistributedAutonomousIssuer, IssuanceAuthority};
pub use partition::{ModuloWorkerGroupPartition, WorkerGroupPartition, WorkerGroupPartitionError};
pub use partition_chunk::{
    AssembledTerminalPartition, TerminalPartitionAssembler, TerminalPartitionChunkV1,
    TerminalPartitionKind, TerminalPartitionTransferError, chunk_terminal_partition,
};
pub use shard::{
    ColumnStorePartition, DirectRecordsShard, PartitionCodecError, RecordsMergeError, RecordsShard,
    RecordsShardPartition, StorePartitionMergeError, merge_records_by_concatenation,
    merge_records_in_global_order, merge_store_partitions, merged_run_span_utc_ns,
};
#[cfg(feature = "streaming")]
pub use streaming_capability::{
    STREAMING_CAPABILITY_PROPAGATION_VERSION, StreamingCapabilityCategory,
    StreamingCapabilityNegotiationError, StreamingCapabilityPropagation,
    StreamingCapabilityPropagationEncodeError, StreamingCapabilitySealError,
};
#[cfg(feature = "streaming")]
pub use streaming_placement::{
    ActiveExecutionSet, BudgetOwnedSessionRoute, DistributedRouteAdmission, IssueGrant,
    PlacementError, PlacementRouteCharge, PlacementRouteReservation, ROUTE_ENTRY_BYTES,
    ReleaseFence, ReleaseSubmitter, SessionPlacementDecision, SessionRoute, SessionRouteState,
    StagedState, StickySessionPlacement, assign_worker_group, release_at_controller_target,
};
pub use transport::velo_transport::{VeloControllerTransport, VeloWorkerGroupClient};
pub use transport::{
    ControllerTransport, HANDLER_CAPTURE_BUNDLE, HANDLER_CAPTURE_CHUNK, HANDLER_HEARTBEAT,
    HANDLER_PARTITION, HANDLER_STORE_PARTITION, HANDLER_TERMINAL_PARTITION_CHUNK, WorkerGroupAck,
    WorkerGroupClient, WorkerGroupMessage, WorkerGroupPartitionShip, WorkerGroupStorePartitionShip,
    WorkerGroupTransportError,
};
pub mod endpoint_credentials;
pub mod hub;
pub mod kind;
pub mod partial_checkpoint;
pub mod prepared_corpus;
pub(crate) mod run_admission;
pub mod run_bootstrap;
mod startup;
pub mod worker_group;
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub use controller_presentation::probe as controller_presentation_probe;
#[cfg(all(feature = "test-util", feature = "mlflow"))]
#[doc(hidden)]
pub use mlflow_live::probe as mlflow_live_probe;
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub use worker_group::host::probe as host_reactor_probe;

#[cfg(test)]
use aiperf_test_support::env_guard;
mod extension;
mod extensions;
#[cfg(test)]
use aiperf_core::clock::test_util::frozen_clock;
#[cfg(feature = "mlflow")]
mod mlflow_live;
#[cfg(test)]
use aiperf_core::clock::test_util::paused_clock;
#[cfg(test)]
use aiperf_test_support::isolation as test_isolation;
#[cfg(test)]
pub(crate) mod testing;

pub use extension::{DistributedExtension, register_distributed};
pub use extensions::DistributedHooksBundle;

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub use run_admission::probe as admission_probe;
