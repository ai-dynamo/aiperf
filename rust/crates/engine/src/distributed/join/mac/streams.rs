// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed, independently ordered authenticated application streams.

use std::{fmt, future::Future};

use super::{JoinRejection, SessionKeys, constant_time_eq};

/// Fixed sequence, purpose and authenticator bytes, without an allocation length.
pub const MAC_FRAME_HEADER_BYTES: usize = 8 + 2 + 32;
/// Ordinary control, credit and streaming payload bound.
pub const MAX_MAC_PAYLOAD_BYTES: usize = 1024 * 1024;
/// TCP/UDS frame ceiling used by the explicit eager-only run host.
pub const TERMINAL_TRANSPORT_FRAME_BYTES: usize = 16 * 1024 * 1024;
const ACTIVE_MESSAGE_FIXED_HEADER_BYTES: usize = 22;
const TERMINAL_HANDLER_BYTES: usize = {
    let partition = crate::distributed::transport::HANDLER_PARTITION.len();
    let store = crate::distributed::transport::HANDLER_STORE_PARTITION.len();
    if partition > store { partition } else { store }
};
/// Terminal partitions preserve the existing transport ceiling without raising
/// credit/control caps. The host must disable implicit rendezvous resolution;
/// each send additionally checks its actual finalized header budget. This bound
/// reserves the fixed Velo envelope and longest terminal handler, not headers.
pub const MAX_TERMINAL_PARTITION_PAYLOAD_BYTES: usize = TERMINAL_TRANSPORT_FRAME_BYTES
    - MAC_FRAME_HEADER_BYTES
    - ACTIVE_MESSAGE_FIXED_HEADER_BYTES
    - TERMINAL_HANDLER_BYTES;
/// Join replies may carry a full bounded run plus bounded admission metadata
/// plus the separately-bounded credit plan section.
pub const MAX_JOIN_REPLY_PAYLOAD_BYTES: usize =
    aiperf_core::protocol::controller::join::projection::MAX_RUN_BYTES
        + aiperf_core::protocol::controller::join::projection::MAX_PLAN_BYTES
        + super::super::MAX_JOIN_BYTES;
/// Remembered sequence positions per purpose and direction.
pub const REPLAY_WINDOW: u64 = 128;

/// Wire id 12 is reserved and never assigned; a frame naming it is rejected as unknown.
const RESERVED_PURPOSE_ID: u16 = 12;

/// Closed version-one purpose registry; numeric ids are authenticated on wire.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum MacPurpose {
    /// Worker registration.
    Register = 1,
    /// Worker preflight.
    Preflight,
    /// Worker heartbeat.
    Heartbeat,
    /// Worker phase signal.
    PhaseSignal,
    /// Worker partition fetch.
    Partition,
    /// Worker partition storage.
    StorePartition,
    /// Phaser subscription.
    PhaserSubscribe,
    /// Dataset subscription.
    DatasetSubscribe,
    /// Open artifact upload.
    ArtifactOpen,
    /// Close artifact upload.
    ArtifactClose,
    /// Artifact upload completion.
    ArtifactDone,
    /// Streaming placement event. Pinned past [`RESERVED_PURPOSE_ID`].
    StreamingPlacementEvent = 13,
    /// Streaming result partition.
    StreamingResultPartition,
    /// Capture chunk.
    CaptureChunk,
    /// Capture bundle.
    CaptureBundle,
    /// OTLP drain completion.
    OtelDrainComplete,
    /// Live worker snapshot.
    LiveSnapshot,
    /// Credit event.
    CreditEvent,
    /// Worker control readiness.
    ControlReady,
    /// Worker control acknowledgement.
    ControlAck,
    /// Worker group finalization.
    WorkerGroupFinalized,
    /// Controller report commit notification.
    ReportCommitted,
    /// Controller tokenizer readiness.
    TokenizerReady,
    /// Controller credit command.
    CreditCommand,
    /// Controller control push.
    ControlPush,
    /// Controller snapshot receipt.
    LiveSnapshotReceipt,
    /// Controller content synthesis binding.
    BindContentSynthesisProfile,
    /// Controller action preparation.
    PrepareAction,
    /// Controller action release.
    ReleaseAction,
    /// Authenticated admission reply.
    JoinReply,
    /// Controller phaser state push.
    PhaserPush,
    /// Controller phaser snapshot reply.
    PhaserSnapshotReply,
    /// Controller phaser arrival reply.
    PhaserArrivalReply,
    /// Controller dataset/replay chunk push.
    DatasetPush,
    /// Controller dataset subscription reply.
    DatasetSubscribeReply,
    /// Consumer-to-owner bounded pull metadata request.
    PullMetadataRequest = 37,
    /// Owner-to-consumer bounded pull metadata reply.
    PullMetadataReply,
    /// Consumer-to-owner bounded pull chunk request.
    PullChunkRequest,
    /// Owner-to-consumer bounded pull chunk reply.
    PullChunkReply,
    /// Consumer-to-owner bounded pull release or cancellation request.
    PullReleaseRequest,
    /// Owner-to-consumer bounded pull release acknowledgement.
    PullReleaseReply,
    /// Worker-to-controller credit command receipt: one fixed 88-byte
    /// `CreditBatchReceipt` per submitted command batch.
    CreditCommandReceipt,
    /// Controller-to-worker credit event receipt: one fixed 88-byte
    /// `CreditBatchReceipt` per accepted event batch.
    CreditEventReceipt,
    /// Controller acknowledgement of committed preflight reporting.
    PreflightReceipt,
    /// Controller disposition after phase custody or accounting.
    PhaseSignalReceipt,
    /// Worker declaration of its actual autonomous issuer width.
    MarkerFloorRequest,
    /// Controller receipt and immutable common marker allocation inventory.
    MarkerFloorReply,
    /// Worker-to-controller bounded slice of a serialized terminal partition
    /// body, sent in place of `Partition`/`StorePartition` when that body
    /// exceeds the eager frame budget. Bounded by [`MAX_MAC_PAYLOAD_BYTES`]
    /// rather than the terminal-partition ceiling, so one chunk always fits the
    /// authenticated frame bound.
    TerminalPartitionChunk,
    /// Live per-request checkpoint byte range.
    RequestCheckpointChunk,
    /// Live per-request checkpoint closing receipt.
    RequestCheckpointBundle,
}
impl MacPurpose {
    /// Every accepted purpose, in stable wire order.
    pub const ALL: [Self; 50] = [
        Self::Register,
        Self::Preflight,
        Self::Heartbeat,
        Self::PhaseSignal,
        Self::Partition,
        Self::StorePartition,
        Self::PhaserSubscribe,
        Self::DatasetSubscribe,
        Self::ArtifactOpen,
        Self::ArtifactClose,
        Self::ArtifactDone,
        Self::StreamingPlacementEvent,
        Self::StreamingResultPartition,
        Self::CaptureChunk,
        Self::CaptureBundle,
        Self::OtelDrainComplete,
        Self::LiveSnapshot,
        Self::CreditEvent,
        Self::ControlReady,
        Self::ControlAck,
        Self::WorkerGroupFinalized,
        Self::ReportCommitted,
        Self::TokenizerReady,
        Self::CreditCommand,
        Self::ControlPush,
        Self::LiveSnapshotReceipt,
        Self::BindContentSynthesisProfile,
        Self::PrepareAction,
        Self::ReleaseAction,
        Self::JoinReply,
        Self::PhaserPush,
        Self::PhaserSnapshotReply,
        Self::PhaserArrivalReply,
        Self::DatasetPush,
        Self::DatasetSubscribeReply,
        Self::PullMetadataRequest,
        Self::PullMetadataReply,
        Self::PullChunkRequest,
        Self::PullChunkReply,
        Self::PullReleaseRequest,
        Self::PullReleaseReply,
        Self::CreditCommandReceipt,
        Self::CreditEventReceipt,
        Self::PreflightReceipt,
        Self::PhaseSignalReceipt,
        Self::MarkerFloorRequest,
        Self::MarkerFloorReply,
        Self::TerminalPartitionChunk,
        Self::RequestCheckpointChunk,
        Self::RequestCheckpointBundle,
    ];

    /// Reject unknown ids before allocating a payload or looking up state.
    pub fn from_wire(id: u16) -> Result<Self, JoinRejection> {
        let index = match id {
            0 | RESERVED_PURPOSE_ID => return Err(JoinRejection::InvalidData),
            id if id > RESERVED_PURPOSE_ID => usize::from(id) - 2,
            id => usize::from(id) - 1,
        };
        Self::ALL
            .get(index)
            .copied()
            .ok_or(JoinRejection::InvalidData)
    }
    /// Maximum bytes before framing for this purpose.
    pub const fn max_payload_bytes(self) -> usize {
        match self {
            Self::JoinReply => MAX_JOIN_REPLY_PAYLOAD_BYTES,
            Self::Partition | Self::StorePartition => MAX_TERMINAL_PARTITION_PAYLOAD_BYTES,
            Self::PullChunkReply => 64 * 1024 + 4096,
            Self::PullMetadataRequest
            | Self::PullMetadataReply
            | Self::PullChunkRequest
            | Self::PullReleaseRequest
            | Self::PullReleaseReply => 4096,
            // The fixed credit batch receipt, excluding the MAC frame header.
            Self::CreditCommandReceipt | Self::CreditEventReceipt => 88,
            Self::PreflightReceipt | Self::PhaseSignalReceipt => 33,
            Self::MarkerFloorRequest | Self::MarkerFloorReply => MAX_MAC_PAYLOAD_BYTES,
            _ => MAX_MAC_PAYLOAD_BYTES,
        }
    }
    /// Whether this direction is part of this purpose's fixed protocol. Pull
    /// purposes serve both kinds, with independent keys in each direction: a
    /// dataset consumer is a worker, an artifact consumer is the controller.
    /// Pull handlers must enforce authenticated kind and exact consumer binding;
    /// these shared purposes alone do not authorize either role for every kind.
    /// The credit receipts are role-directed and single-direction: a command
    /// receipt is only ever worker-sent and an event receipt only
    /// controller-sent; neither carries an ordinary unary reply.
    pub fn allows_sender(self, side: SessionSide) -> bool {
        if matches!(
            self,
            Self::Heartbeat
                | Self::Partition
                | Self::StorePartition
                | Self::ArtifactOpen
                | Self::ArtifactClose
                | Self::ArtifactDone
                | Self::StreamingPlacementEvent
                | Self::StreamingResultPartition
                | Self::CaptureChunk
                | Self::CaptureBundle
                | Self::TerminalPartitionChunk
                | Self::RequestCheckpointChunk
                | Self::RequestCheckpointBundle
                | Self::OtelDrainComplete
                | Self::ControlReady
                | Self::WorkerGroupFinalized
                | Self::PullMetadataRequest
                | Self::PullMetadataReply
                | Self::PullChunkRequest
                | Self::PullChunkReply
                | Self::PullReleaseRequest
                | Self::PullReleaseReply
        ) {
            return true;
        }
        let worker_sends = (self as u16) <= Self::WorkerGroupFinalized as u16
            || matches!(self, Self::CreditCommandReceipt | Self::MarkerFloorRequest);
        worker_sends == (side == SessionSide::Worker)
    }
    /// Dense index into the closed registry, never an arbitrary peer-supplied id.
    /// Wire ids skip [`RESERVED_PURPOSE_ID`]; indices do not.
    pub const fn index(self) -> usize {
        let id = self as usize;
        if id > RESERVED_PURPOSE_ID as usize {
            id - 2
        } else {
            id - 1
        }
    }
}

/// Local ownership determines the allowed direction for each purpose.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionSide {
    /// Controller-owned session.
    Controller,
    /// Worker-owned session.
    Worker,
}
impl SessionSide {
    fn opposite(self) -> Self {
        match self {
            Self::Controller => Self::Worker,
            Self::Worker => Self::Controller,
        }
    }
}

/// Fixed session table. Each direction/purpose handle can be taken only once.
/// Retain these handles across retries/reconnects; never derive fresh counters
/// for the same admitted session. Token mode need not construct this table.
pub struct MacChannels {
    senders: [Option<MacPurposeSender>; MacPurpose::ALL.len()],
    receivers: [Option<MacPurposeReceiver>; MacPurpose::ALL.len()],
}
impl MacChannels {
    pub(super) fn new(keys: SessionKeys, side: SessionSide) -> Self {
        let key_for = |purpose: MacPurpose, sending_side: SessionSide| {
            let root = match sending_side {
                SessionSide::Worker => &keys.worker_to_controller,
                SessionSide::Controller => &keys.controller_to_worker,
            };
            let mut hash = blake3::Hasher::new_keyed(root);
            hash.update(b"aiperf.session.mac.purpose-registry.v1\0");
            hash.update(&(purpose as u16).to_le_bytes());
            *hash.finalize().as_bytes()
        };
        Self {
            senders: std::array::from_fn(|i| {
                let purpose = MacPurpose::ALL[i];
                purpose.allows_sender(side).then(|| MacPurposeSender {
                    purpose,
                    key: key_for(purpose, side),
                    next_sequence: 1,
                })
            }),
            receivers: std::array::from_fn(|i| {
                let purpose = MacPurpose::ALL[i];
                purpose
                    .allows_sender(side.opposite())
                    .then(|| MacPurposeReceiver {
                        purpose,
                        key: key_for(purpose, side.opposite()),
                        highest: 0,
                        seen: 0,
                    })
            }),
        }
    }
    /// Take exclusive ordered sender custody; wrong-side or duplicate takes fail.
    pub fn take_sender(&mut self, purpose: MacPurpose) -> Result<MacPurposeSender, JoinRejection> {
        self.senders[purpose.index()]
            .take()
            .ok_or(JoinRejection::Authentication)
    }
    /// Take exclusive replay-state custody; wrong-side or duplicate takes fail.
    pub fn take_receiver(
        &mut self,
        purpose: MacPurpose,
    ) -> Result<MacPurposeReceiver, JoinRejection> {
        self.receivers[purpose.index()]
            .take()
            .ok_or(JoinRejection::Authentication)
    }
}

/// Fixed-header bounded frame. Debug intentionally omits application bytes.
pub struct MacFrame {
    sequence: u64,
    purpose: MacPurpose,
    payload: Vec<u8>,
    authenticator: [u8; 32],
}
impl fmt::Debug for MacFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MacFrame")
            .field("sequence", &self.sequence)
            .field("purpose", &self.purpose)
            .field("payload_bytes", &self.payload.len())
            .finish_non_exhaustive()
    }
}
impl MacFrame {
    /// Sequence authenticated within this purpose and direction.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Closed authenticated purpose, not a payload-asserted handler name.
    pub fn purpose(&self) -> MacPurpose {
        self.purpose
    }

    /// Encode the fixed header followed by the bounded payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(MAC_FRAME_HEADER_BYTES + self.payload.len());
        bytes.extend_from_slice(&self.sequence.to_le_bytes());
        bytes.extend_from_slice(&(self.purpose as u16).to_le_bytes());
        bytes.extend_from_slice(&self.authenticator);
        bytes.extend_from_slice(&self.payload);
        bytes
    }
    /// Check the purpose and its byte bound before allocating the payload.
    pub fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        if bytes.len() < MAC_FRAME_HEADER_BYTES {
            return Err(JoinRejection::InvalidData);
        }
        let purpose = MacPurpose::from_wire(u16::from_le_bytes([bytes[8], bytes[9]]))?;
        if bytes.len() - MAC_FRAME_HEADER_BYTES > purpose.max_payload_bytes() {
            return Err(JoinRejection::Limit);
        }
        let mut sequence = [0; 8];
        sequence.copy_from_slice(&bytes[..8]);
        let mut authenticator = [0; 32];
        authenticator.copy_from_slice(&bytes[10..MAC_FRAME_HEADER_BYTES]);
        Ok(Self {
            sequence: u64::from_le_bytes(sequence),
            purpose,
            authenticator,
            payload: bytes[MAC_FRAME_HEADER_BYTES..].to_vec(),
        })
    }
}

/// Exclusive, nonclone sequence allocator held through ordered transport submit.
pub struct MacPurposeSender {
    purpose: MacPurpose,
    key: [u8; 32],
    next_sequence: u64,
}
impl MacPurposeSender {
    /// Retain this purpose's mutable custody through transport submission. Other
    /// purposes remain independent; no global session lock is held across await.
    /// Transport failure consumes the sequence, never reusing an authenticator.
    pub async fn submit<T, F: Future<Output = T>>(
        &mut self,
        payload: &[u8],
        transport: impl FnOnce(MacFrame) -> F,
    ) -> Result<T, JoinRejection> {
        let frame = self.seal(payload)?;
        Ok(transport(frame).await)
    }
    #[cfg(test)]
    pub(crate) fn seal_for_test(&mut self, payload: &[u8]) -> Result<MacFrame, JoinRejection> {
        self.seal(payload)
    }

    fn seal(&mut self, payload: &[u8]) -> Result<MacFrame, JoinRejection> {
        if payload.len() > self.purpose.max_payload_bytes() {
            return Err(JoinRejection::Limit);
        }
        let sequence = self.next_sequence;
        let next = sequence
            .checked_add(1)
            .ok_or(JoinRejection::SequenceExhausted)?;
        let authenticator = frame_tag(&self.key, sequence, self.purpose, payload);
        self.next_sequence = next;
        Ok(MacFrame {
            sequence,
            purpose: self.purpose,
            payload: payload.to_vec(),
            authenticator,
        })
    }
}

/// Fixed replay bitmap for exactly one purpose and direction.
pub struct MacPurposeReceiver {
    purpose: MacPurpose,
    key: [u8; 32],
    highest: u64,
    seen: u128,
}
impl MacPurposeReceiver {
    /// Authenticate before replay-state mutation and before awaited application
    /// work. Authenticated forward gaps shift the bitmap, retaining history within
    /// the replay window; gaps of at least one full window clear that history.
    /// Failed sends need not reset counters; only this purpose can evict its history.
    pub fn open(&mut self, frame: MacFrame) -> Result<Vec<u8>, JoinRejection> {
        if frame.payload.len() > self.purpose.max_payload_bytes() {
            return Err(JoinRejection::Limit);
        }
        if frame.purpose != self.purpose
            || !constant_time_eq(
                &frame.authenticator,
                &frame_tag(&self.key, frame.sequence, frame.purpose, &frame.payload),
            )
        {
            return Err(JoinRejection::Authentication);
        }
        if frame.sequence == 0 {
            return Err(JoinRejection::Replay);
        }
        if frame.sequence > self.highest {
            let advance = frame.sequence - self.highest;
            self.seen = if advance >= REPLAY_WINDOW {
                1
            } else {
                (self.seen << advance) | 1
            };
            self.highest = frame.sequence;
        } else {
            let distance = self.highest - frame.sequence;
            if distance >= REPLAY_WINDOW || self.seen & (1u128 << distance) != 0 {
                return Err(JoinRejection::Replay);
            }
            self.seen |= 1u128 << distance;
        }
        Ok(frame.payload)
    }
}
fn frame_tag(key: &[u8; 32], sequence: u64, purpose: MacPurpose, payload: &[u8]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new_keyed(key);
    hash.update(b"aiperf.session.mac.frame.v1\0");
    hash.update(&sequence.to_le_bytes());
    hash.update(&(purpose as u16).to_le_bytes());
    hash.update(&(payload.len() as u64).to_le_bytes());
    hash.update(payload);
    *hash.finalize().as_bytes()
}

#[cfg(test)]
mod tests;
