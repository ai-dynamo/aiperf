// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Chunked carriage for a terminal partition that does not fit one eager frame.
//!
//! A worker group's terminal partition — its records shard or its folded column
//! store — normally rides one authenticated unary frame. That frame is bounded
//! by the transport's eager ceiling (the 16 MiB TCP/UDS frame limit minus the
//! session framing reserve), and a supported run can fold more records than fit:
//! the worker then refuses to encode the frame, ships no partition, and the
//! controller's terminal barrier never releases, so the run never terminates.
//!
//! This module lets the worker split the serialized partition body into
//! [`BoundedChunkV1`] slices that each fit, and lets the controller reassemble
//! the body and decode the same
//! [`WorkerGroupPartitionShip`]/[`WorkerGroupStorePartitionShip`] a single frame
//! would have carried. Bodies that fit keep the single-frame path unchanged.
//!
//! The chunk frame, the splitter and the per-chunk validation are the shared
//! bounded-chunk machinery in [`crate::distributed::chunk`], which the
//! exact-record capture stream also uses. Only the closure differs: capture
//! closes on a worker group's mandatory bundle, while a partition closes when
//! its declared chunk total arrives, because the reassembled body *is* the
//! terminal message.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::distributed::chunk::{
    BoundedChunkV1, ChunkReassembly, ChunkTransferError, chunk_payload,
};
use crate::distributed::transport::{WorkerGroupPartitionShip, WorkerGroupStorePartitionShip};

/// Which terminal partition a chunked carriage reassembles.
///
/// Carried on the wire so the controller builds the same variant the
/// single-frame path would have inserted, and so one worker group cannot mix
/// the two partition shapes across its own chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerminalPartitionKind {
    /// A records-shard partition.
    Records,
    /// A folded column-store partition.
    Store,
}

impl TerminalPartitionKind {
    /// Stable name for diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::Records => "records",
            Self::Store => "store",
        }
    }
}

/// One bounded slice of a worker group's serialized terminal partition body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalPartitionChunkV1 {
    /// Which terminal partition the reassembled body decodes as.
    pub kind: TerminalPartitionKind,
    /// The bounded slice, carrying its own worker group identity.
    pub chunk: BoundedChunkV1,
}

/// Split one worker group's serialized terminal partition body into bounded chunks.
pub fn chunk_terminal_partition(
    kind: TerminalPartitionKind,
    worker_group_id: u32,
    body: &[u8],
    chunk_size: usize,
) -> Result<Vec<TerminalPartitionChunkV1>, ChunkTransferError> {
    Ok(chunk_payload(worker_group_id, body, chunk_size)?
        .into_iter()
        .map(|chunk| TerminalPartitionChunkV1 { kind, chunk })
        .collect())
}

/// A refusal from terminal-partition chunk admission and reassembly.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TerminalPartitionTransferError {
    /// A bounded-chunk admission or reassembly refusal.
    #[error(transparent)]
    Chunk(#[from] ChunkTransferError),
    /// One worker group's chunked carriage changed partition kind mid-stream.
    #[error(
        "worker group {worker_group_id} changed terminal partition kind from {expected} to {received}"
    )]
    InconsistentKind {
        /// The offending worker group.
        worker_group_id: u32,
        /// The kind its earlier chunks established.
        expected: &'static str,
        /// The kind this chunk declared.
        received: &'static str,
    },
    /// The reassembled body did not decode as the partition shape it declared.
    #[error("worker group {worker_group_id} reassembled {kind} partition did not decode: {error}")]
    Decode {
        /// The offending worker group.
        worker_group_id: u32,
        /// The kind the carriage declared.
        kind: &'static str,
        /// The decoder's diagnostic.
        error: String,
    },
}

/// The terminal partition a chunked carriage reassembled.
#[derive(Debug, Clone)]
pub enum AssembledTerminalPartition {
    /// A records-shard partition ship.
    ///
    /// Boxed: the ships are multi-kilobyte values, so carrying them inline
    /// makes the enum as large as its largest variant and copies that whole
    /// body on every `accept` return.
    Records(Box<WorkerGroupPartitionShip>),
    /// A folded column-store partition ship. Boxed for the same reason as
    /// [`Self::Records`].
    Store(Box<WorkerGroupStorePartitionShip>),
}

impl AssembledTerminalPartition {
    /// The worker group whose partition this is.
    pub fn worker_group_id(&self) -> u32 {
        match self {
            Self::Records(ship) => ship.worker_group_id,
            Self::Store(ship) => ship.worker_group_id,
        }
    }
}

/// One worker group's in-progress chunked terminal partition.
#[derive(Debug)]
struct WorkerGroupPartitionState {
    /// The kind the worker group's first chunk established.
    kind: Option<TerminalPartitionKind>,
    /// The worker group's retained chunks.
    chunks: ChunkReassembly,
}

/// Controller-side reassembly of every worker group's chunked terminal partition.
///
/// Constructed over the controller's registered worker group set; a chunk from
/// any other worker group is refused before its payload is retained. A worker
/// group that ships its partition in one frame never touches this assembler.
#[derive(Debug)]
pub struct TerminalPartitionAssembler {
    worker_groups: BTreeMap<u32, WorkerGroupPartitionState>,
}

impl TerminalPartitionAssembler {
    /// Admit partition chunks from exactly `expected_worker_groups`.
    pub fn new(expected_worker_groups: impl IntoIterator<Item = u32>) -> Self {
        Self {
            worker_groups: expected_worker_groups
                .into_iter()
                .map(|worker_group_id| {
                    (
                        worker_group_id,
                        WorkerGroupPartitionState {
                            kind: None,
                            chunks: ChunkReassembly::new(worker_group_id),
                        },
                    )
                })
                .collect(),
        }
    }

    /// Discard only an unaccepted incarnation's partial carriage.
    pub(crate) fn reset_group(&mut self, worker_group_id: u32) {
        if let Some(state) = self.worker_groups.get_mut(&worker_group_id) {
            *state = WorkerGroupPartitionState {
                kind: None,
                chunks: ChunkReassembly::new(worker_group_id),
            };
        }
    }

    /// Validate and retain one chunk, answering the decoded partition once that
    /// worker group's declared chunk total has arrived.
    ///
    /// A worker group's carriage is terminal: once its partition is answered its
    /// reassembly state is reset, so a further chunk for the same group cannot
    /// extend the completed carriage. A second completed carriage is refused as
    /// a duplicate terminal partition at the barrier, never silently folded into
    /// the first.
    pub fn accept(
        &mut self,
        frame: TerminalPartitionChunkV1,
    ) -> Result<Option<AssembledTerminalPartition>, TerminalPartitionTransferError> {
        let worker_group_id = frame.chunk.worker_group_id;
        let state = self
            .worker_groups
            .get_mut(&worker_group_id)
            .ok_or(ChunkTransferError::UnexpectedWorkerGroup { worker_group_id })?;
        match state.kind {
            Some(expected) if expected != frame.kind => {
                return Err(TerminalPartitionTransferError::InconsistentKind {
                    worker_group_id,
                    expected: expected.name(),
                    received: frame.kind.name(),
                });
            }
            Some(_) => {}
            None => state.kind = Some(frame.kind),
        }
        state.chunks.accept(frame.chunk)?;
        if !state.chunks.is_complete() {
            return Ok(None);
        }
        // The match above either confirmed or recorded this frame's kind.
        let kind = frame.kind;
        #[expect(
            clippy::expect_used,
            reason = "invariant: a complete reassembly has declared its total chunk count"
        )]
        let total = state
            .chunks
            .total_chunks()
            .expect("a complete reassembly established its total");
        let declared_bytes = state.chunks.declared_bytes();
        let reassembly =
            std::mem::replace(&mut state.chunks, ChunkReassembly::new(worker_group_id));
        // The reassembled body is proven whole by the contiguous-offset check,
        // the per-chunk digests and the decode below; the declared byte total is
        // the sum of the chunks' own declared lengths, each already proven
        // against its payload at admission.
        let body = reassembly.finish(total, declared_bytes)?;
        let assembled =
            match kind {
                TerminalPartitionKind::Records => {
                    let ship: WorkerGroupPartitionShip =
                        rmp_serde::from_slice(&body).map_err(|error| {
                            TerminalPartitionTransferError::Decode {
                                worker_group_id,
                                kind: kind.name(),
                                error: error.to_string(),
                            }
                        })?;
                    AssembledTerminalPartition::Records(Box::new(ship))
                }
                TerminalPartitionKind::Store => {
                    let ship: WorkerGroupStorePartitionShip = rmp_serde::from_slice(&body)
                        .map_err(|error| TerminalPartitionTransferError::Decode {
                            worker_group_id,
                            kind: kind.name(),
                            error: error.to_string(),
                        })?;
                    AssembledTerminalPartition::Store(Box::new(ship))
                }
            };
        Ok(Some(assembled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_results::metrics::store::ColumnStore;

    use crate::distributed::chunk::DEFAULT_CHUNK_BYTES;
    use crate::distributed::join::mac::MAX_MAC_PAYLOAD_BYTES;

    use crate::distributed::shard::{ColumnStorePartition, RecordsShardPartition};

    fn records_ship(worker_group_id: u32) -> WorkerGroupPartitionShip {
        WorkerGroupPartitionShip {
            worker_group_id,
            partition: RecordsShardPartition::new(worker_group_id, Vec::new()),
        }
    }

    fn store_ship(worker_group_id: u32) -> WorkerGroupStorePartitionShip {
        WorkerGroupStorePartitionShip {
            worker_group_id,
            partition: ColumnStorePartition::from_store(worker_group_id, ColumnStore::default()),
        }
    }

    /// The default chunk size must keep a full chunk frame inside the
    /// authenticated bound its purpose enforces, even when every payload byte
    /// costs the worst-case two MessagePack bytes.
    #[test]
    fn a_full_default_chunk_frame_fits_the_authenticated_bound() {
        let bytes: Vec<u8> = (0..DEFAULT_CHUNK_BYTES)
            .map(|index| (index % 256) as u8)
            .collect();
        let frames =
            chunk_terminal_partition(TerminalPartitionKind::Store, 0, &bytes, DEFAULT_CHUNK_BYTES)
                .expect("chunked");
        assert_eq!(frames.len(), 1);
        let encoded = rmp_serde::to_vec(&frames[0]).expect("encode chunk frame");
        assert!(
            encoded.len() <= MAX_MAC_PAYLOAD_BYTES,
            "a full default chunk frame is {} bytes, above the {MAX_MAC_PAYLOAD_BYTES} byte bound",
            encoded.len()
        );
    }

    #[test]
    fn a_chunked_records_partition_reassembles_to_the_same_ship() {
        let ship = records_ship(3);
        let body = rmp_serde::to_vec(&ship).expect("encode");
        let frames =
            chunk_terminal_partition(TerminalPartitionKind::Records, 3, &body, 4).expect("chunked");
        assert!(frames.len() > 1, "the fixture must actually split");
        let mut assembler = TerminalPartitionAssembler::new([3]);
        let mut assembled = None;
        for frame in frames.iter().rev() {
            if let Some(partition) = assembler.accept(frame.clone()).expect("accepted") {
                assembled = Some(partition);
            }
        }
        let assembled = assembled.expect("complete");
        assert_eq!(assembled.worker_group_id(), 3);
        let AssembledTerminalPartition::Records(restored) = assembled else {
            panic!("expected a records partition");
        };
        assert_eq!(restored.worker_group_id, 3);
        assert_eq!(restored.partition.worker_group_id(), 3);
    }

    #[test]
    fn a_chunked_store_partition_reassembles_to_the_same_ship() {
        let ship = store_ship(1);
        let body = rmp_serde::to_vec(&ship).expect("encode");
        let frames =
            chunk_terminal_partition(TerminalPartitionKind::Store, 1, &body, 4).expect("chunked");
        let mut assembler = TerminalPartitionAssembler::new([1]);
        let mut assembled = None;
        for frame in frames {
            if let Some(partition) = assembler.accept(frame).expect("accepted") {
                assembled = Some(partition);
            }
        }
        let assembled = assembled.expect("complete");
        let AssembledTerminalPartition::Store(restored) = assembled else {
            panic!("expected a store partition");
        };
        assert_eq!(restored.worker_group_id, 1);
        assert_eq!(restored.partition.worker_group_id(), 1);
    }

    #[test]
    fn a_partial_carriage_answers_nothing_until_the_total_arrives() {
        let body = rmp_serde::to_vec(&records_ship(0)).expect("encode");
        let frames =
            chunk_terminal_partition(TerminalPartitionKind::Records, 0, &body, 4).expect("chunked");
        let mut assembler = TerminalPartitionAssembler::new([0]);
        for frame in &frames[..frames.len() - 1] {
            assert!(
                assembler.accept(frame.clone()).expect("accepted").is_none(),
                "an incomplete carriage must answer nothing"
            );
        }
        assert!(
            assembler
                .accept(frames.last().expect("nonempty").clone())
                .expect("accepted")
                .is_some()
        );
    }

    #[test]
    fn a_kind_change_mid_carriage_is_refused() {
        let body = rmp_serde::to_vec(&records_ship(0)).expect("encode");
        let mut frames =
            chunk_terminal_partition(TerminalPartitionKind::Records, 0, &body, 4).expect("chunked");
        let mut assembler = TerminalPartitionAssembler::new([0]);
        assembler
            .accept(frames[0].clone())
            .expect("first chunk accepted");
        frames[1].kind = TerminalPartitionKind::Store;
        assert!(matches!(
            assembler.accept(frames[1].clone()),
            Err(TerminalPartitionTransferError::InconsistentKind {
                worker_group_id: 0,
                expected: "records",
                received: "store",
            })
        ));
    }

    #[test]
    fn an_unregistered_worker_group_is_refused() {
        let body = rmp_serde::to_vec(&records_ship(9)).expect("encode");
        let frames =
            chunk_terminal_partition(TerminalPartitionKind::Records, 9, &body, 4).expect("chunked");
        let mut assembler = TerminalPartitionAssembler::new([0]);
        assert!(matches!(
            assembler.accept(frames[0].clone()),
            Err(TerminalPartitionTransferError::Chunk(
                ChunkTransferError::UnexpectedWorkerGroup { worker_group_id: 9 }
            ))
        ));
    }

    #[test]
    fn a_body_that_does_not_decode_is_refused() {
        // A well-formed chunk sequence whose reassembled bytes are not a ship.
        let frames = chunk_terminal_partition(TerminalPartitionKind::Records, 0, b"not a ship", 4)
            .expect("chunked");
        let mut assembler = TerminalPartitionAssembler::new([0]);
        let mut last = Ok(None);
        for frame in frames {
            last = assembler.accept(frame);
        }
        assert!(matches!(
            last,
            Err(TerminalPartitionTransferError::Decode {
                worker_group_id: 0,
                kind: "records",
                ..
            })
        ));
    }
}
