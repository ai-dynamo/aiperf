// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, digest-bearing byte chunks shared by the terminal stream's chunked carriages.
//!
//! Two carriages on the worker-group → controller terminal stream can carry more
//! bytes than one authenticated frame admits: a worker group's exact-record
//! capture artifact, and its terminal partition body (its records shard or
//! folded column store). Both split one oversized payload with [`chunk_payload`]
//! and reassemble it with [`ChunkReassembly`], so the wire has one chunk shape
//! and one validator rather than a scheme per carriage.
//!
//! The frame is transport-neutral: it owns the payload bytes, their declared
//! length and offset, the chunk index and total, and the BLAKE3 digest covering
//! the payload alone. Admitting a frame to a worker group, and what closes a
//! carriage, stay with each carriage's own assembler.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::distributed::join::mac::MAX_MAC_PAYLOAD_BYTES;

/// Bytes a chunk frame adds around its payload: the frame headers, the chunk
/// index and offsets, the digest, the terminal flag, and slack.
pub const CHUNK_FRAME_FIXED_BYTES: usize = 256;

/// Payload bytes per chunk when the caller does not choose one.
///
/// A chunk frame travels as MessagePack, and its payload is a `Vec<u8>` that
/// serde encodes as an array of integers — one byte below `0x80`, two at or
/// above. The default budgets that worst-case 2:1 expansion against the
/// authenticated frame ceiling a chunk must fit ([`MAX_MAC_PAYLOAD_BYTES`],
/// 1 MiB), minus the frame's own fixed fields. Sizing a chunk at the ceiling
/// itself would refuse every payload carrying high bytes.
pub const DEFAULT_CHUNK_BYTES: usize = (MAX_MAC_PAYLOAD_BYTES - CHUNK_FRAME_FIXED_BYTES) / 2;

/// Hard upper bound on one chunk's declared and actual payload length.
///
/// The controller enforces this before retaining a payload, so a hostile or
/// buggy worker group cannot drive controller memory with one frame.
pub const MAX_CHUNK_BYTES: usize = 8 << 20;

/// Hard upper bound on the number of chunks one worker group may declare or index.
///
/// `total_chunks` and `chunk_index` arrive on the wire as `u32`, so an unbounded
/// declaration lets one worker group name ~4.29 billion distinct, individually valid
/// chunk slots. Each retained slot costs controller memory, so the total is
/// bounded before any slot is admitted.
pub const MAX_CHUNKS_PER_TRANSFER: u32 = 65_536;

/// Hard upper bound on the byte total one worker group may declare for one payload.
///
/// The declared total is unauthenticated wire input that would otherwise reach
/// `Vec::with_capacity` directly; an oversized declaration is refused before any
/// allocation is sized from it.
pub const MAX_TRANSFER_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// One bounded slice of a worker group's byte payload.
///
/// `digest` is the BLAKE3 hash of `bytes` alone (no framing), so the controller
/// can validate a chunk without reference to its neighbours.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundedChunkV1 {
    /// Zero-based identifier of the emitting worker group.
    pub worker_group_id: u32,
    /// Zero-based position of this chunk within the worker group's chunk sequence.
    pub chunk_index: u32,
    /// Total chunk count the worker group will emit; identical on every chunk.
    pub total_chunks: u32,
    /// Byte offset of this chunk's payload within the worker group's payload.
    pub byte_offset: u64,
    /// Declared payload length; must equal `bytes.len()`.
    pub byte_length: u64,
    /// BLAKE3 digest of `bytes`.
    pub digest: [u8; 32],
    /// Whether this is the worker group's last chunk (`chunk_index + 1 == total_chunks`).
    pub is_terminal: bool,
    /// The chunk payload.
    pub bytes: Vec<u8>,
}

/// A refusal from bounded-chunk admission and reassembly.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChunkTransferError {
    /// The requested chunk size is zero or above [`MAX_CHUNK_BYTES`].
    #[error("chunk size {chunk_size} must be in 1..={MAX_CHUNK_BYTES}")]
    InvalidChunkSize {
        /// The refused size.
        chunk_size: usize,
    },
    /// A frame arrived from a worker group the controller never registered.
    #[error("frame from unregistered worker group {worker_group_id}")]
    UnexpectedWorkerGroup {
        /// The refused worker group identity.
        worker_group_id: u32,
    },
    /// The chunk's BLAKE3 digest does not cover its payload.
    #[error("worker group {worker_group_id} chunk {chunk_index} digest does not cover its payload")]
    DigestMismatch {
        /// The offending worker group.
        worker_group_id: u32,
        /// The offending chunk index.
        chunk_index: u32,
    },
    /// The chunk's declared `byte_length` disagrees with its payload.
    #[error(
        "worker group {worker_group_id} chunk {chunk_index} declared {declared} bytes but carried {actual}"
    )]
    LengthMismatch {
        /// The offending worker group.
        worker_group_id: u32,
        /// The offending chunk index.
        chunk_index: u32,
        /// The declared length.
        declared: u64,
        /// The actual payload length.
        actual: u64,
    },
    /// The chunk payload exceeds [`MAX_CHUNK_BYTES`].
    #[error(
        "worker group {worker_group_id} chunk {chunk_index} of {byte_length} bytes exceeds the {MAX_CHUNK_BYTES} byte limit"
    )]
    ChunkTooLarge {
        /// The offending worker group.
        worker_group_id: u32,
        /// The offending chunk index.
        chunk_index: u32,
        /// The refused payload length.
        byte_length: u64,
    },
    /// The chunk's declared `total_chunks` exceeds [`MAX_CHUNKS_PER_TRANSFER`].
    #[error(
        "worker group {worker_group_id} declared {total_chunks} chunks, above the {MAX_CHUNKS_PER_TRANSFER} limit"
    )]
    TotalChunksExceedsLimit {
        /// The offending worker group.
        worker_group_id: u32,
        /// The refused declared total.
        total_chunks: u32,
    },
    /// The chunk's `chunk_index` is not below [`MAX_CHUNKS_PER_TRANSFER`].
    #[error(
        "worker group {worker_group_id} chunk index {chunk_index} is not below the {MAX_CHUNKS_PER_TRANSFER} limit"
    )]
    ChunkIndexExceedsLimit {
        /// The offending worker group.
        worker_group_id: u32,
        /// The refused chunk index.
        chunk_index: u32,
    },
    /// The declared byte total exceeds [`MAX_TRANSFER_BYTES`].
    #[error(
        "worker group {worker_group_id} declared {declared} bytes, above the {MAX_TRANSFER_BYTES} byte limit"
    )]
    TransferTooLarge {
        /// The offending worker group.
        worker_group_id: u32,
        /// The refused declared length.
        declared: u64,
    },
    /// `chunk_index` is not below the chunk's declared `total_chunks`.
    #[error(
        "worker group {worker_group_id} chunk index {chunk_index} is not below its declared total {total_chunks}"
    )]
    ChunkIndexOutOfRange {
        /// The offending worker group.
        worker_group_id: u32,
        /// The offending chunk index.
        chunk_index: u32,
        /// The declared total.
        total_chunks: u32,
    },
    /// `is_terminal` disagrees with `chunk_index + 1 == total_chunks`.
    #[error(
        "worker group {worker_group_id} chunk {chunk_index} terminal flag disagrees with its position"
    )]
    TerminalFlagMismatch {
        /// The offending worker group.
        worker_group_id: u32,
        /// The offending chunk index.
        chunk_index: u32,
    },
    /// One worker group declared two different chunk totals.
    #[error(
        "worker group {worker_group_id} declared {received} chunks after establishing {expected}"
    )]
    InconsistentChunkCount {
        /// The offending worker group.
        worker_group_id: u32,
        /// The total established by earlier frames.
        expected: u32,
        /// The total this frame declared.
        received: u32,
    },
    /// The same chunk index arrived twice for one worker group.
    #[error("worker group {worker_group_id} sent chunk {chunk_index} more than once")]
    DuplicateChunk {
        /// The offending worker group.
        worker_group_id: u32,
        /// The replayed chunk index.
        chunk_index: u32,
    },
    /// A chunk's `byte_offset` does not continue the preceding chunks.
    #[error(
        "worker group {worker_group_id} chunk {chunk_index} declared offset {declared}, expected {expected}"
    )]
    OffsetMismatch {
        /// The offending worker group.
        worker_group_id: u32,
        /// The offending chunk index.
        chunk_index: u32,
        /// The declared offset.
        declared: u64,
        /// The offset the preceding chunks imply.
        expected: u64,
    },
    /// A worker group's chunk sequence has a hole.
    #[error("worker group {worker_group_id} never sent chunk {chunk_index}")]
    MissingChunk {
        /// The incomplete worker group.
        worker_group_id: u32,
        /// The absent chunk index.
        chunk_index: u32,
    },
    /// The assembled byte count disagrees with the worker group's declared total.
    #[error(
        "worker group {worker_group_id} declared {declared} bytes but {assembled} were assembled"
    )]
    ByteLengthMismatch {
        /// The offending worker group.
        worker_group_id: u32,
        /// The length the sender declared.
        declared: u64,
        /// The length actually assembled.
        assembled: u64,
    },
}

/// Split one worker group's payload into bounded, digest-bearing chunks.
///
/// An empty payload yields no chunks. The capture carriage relies on that shape
/// for a run whose plan requested no exact records; the partition carriage never
/// splits an empty body.
pub fn chunk_payload(
    worker_group_id: u32,
    bytes: &[u8],
    chunk_size: usize,
) -> Result<Vec<BoundedChunkV1>, ChunkTransferError> {
    if chunk_size == 0 || chunk_size > MAX_CHUNK_BYTES {
        return Err(ChunkTransferError::InvalidChunkSize { chunk_size });
    }
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let total_chunks = bytes.len().div_ceil(chunk_size);
    let total_chunks = u32::try_from(total_chunks).map_err(|_| {
        // More chunks than a u32 index can name means the payload is far past
        // any supportable size; refuse rather than silently truncating.
        ChunkTransferError::InvalidChunkSize { chunk_size }
    })?;
    let chunks = bytes
        .chunks(chunk_size)
        .enumerate()
        .map(|(position, payload)| {
            let chunk_index = position as u32;
            BoundedChunkV1 {
                worker_group_id,
                chunk_index,
                total_chunks,
                byte_offset: (position * chunk_size) as u64,
                byte_length: payload.len() as u64,
                digest: *blake3::hash(payload).as_bytes(),
                is_terminal: chunk_index + 1 == total_chunks,
                bytes: payload.to_vec(),
            }
        })
        .collect();
    Ok(chunks)
}

/// Ordered reassembly of one worker group's bounded chunks.
///
/// Owns the per-chunk validation every chunked carriage shares: declared and
/// indexed bounds, declared length, terminal flag, consistent totals, no
/// replayed index, and the payload digest. Arrival order is irrelevant. Each
/// carriage keeps one of these per worker group and decides what closes it.
#[derive(Debug)]
pub struct ChunkReassembly {
    /// Zero-based identifier of the worker group whose payload this reassembles.
    worker_group_id: u32,
    /// Retained payloads keyed by chunk index, so arrival order is irrelevant.
    chunks: BTreeMap<u32, BoundedChunkV1>,
    /// Chunk total established by the worker group's first chunk.
    total_chunks: Option<u32>,
}

impl ChunkReassembly {
    /// Begin reassembly for exactly `worker_group_id`.
    pub fn new(worker_group_id: u32) -> Self {
        Self {
            worker_group_id,
            chunks: BTreeMap::new(),
            total_chunks: None,
        }
    }

    /// Whether any chunk has been retained yet.
    pub fn has_chunks(&self) -> bool {
        !self.chunks.is_empty()
    }

    /// The chunk total established by the first accepted chunk, if any.
    pub fn total_chunks(&self) -> Option<u32> {
        self.total_chunks
    }

    /// Whether every chunk of the established total has been retained.
    pub fn is_complete(&self) -> bool {
        self.total_chunks
            .is_some_and(|total| self.chunks.len() as u32 == total)
    }

    /// The sum of the retained chunks' declared payload lengths.
    ///
    /// Each declared length is already proven against its own payload at
    /// admission, so this is the byte total the retained chunks account for.
    /// [`Self::finish`] needs it only to size its own check for a carriage with
    /// no separate whole-payload declaration.
    pub fn declared_bytes(&self) -> u64 {
        self.chunks.values().map(|chunk| chunk.byte_length).sum()
    }

    /// Validate and retain one bounded chunk.
    pub fn accept(&mut self, chunk: BoundedChunkV1) -> Result<(), ChunkTransferError> {
        let worker_group_id = chunk.worker_group_id;
        let chunk_index = chunk.chunk_index;
        let actual = chunk.bytes.len() as u64;
        // Bound the declared and indexed chunk space before any per-slot state is
        // retained: a u32 total is otherwise ~4.29 billion individually valid slots.
        if chunk.total_chunks > MAX_CHUNKS_PER_TRANSFER {
            return Err(ChunkTransferError::TotalChunksExceedsLimit {
                worker_group_id,
                total_chunks: chunk.total_chunks,
            });
        }
        if chunk_index >= MAX_CHUNKS_PER_TRANSFER {
            return Err(ChunkTransferError::ChunkIndexExceedsLimit {
                worker_group_id,
                chunk_index,
            });
        }
        if actual > MAX_CHUNK_BYTES as u64 {
            return Err(ChunkTransferError::ChunkTooLarge {
                worker_group_id,
                chunk_index,
                byte_length: actual,
            });
        }
        if chunk.byte_length != actual {
            return Err(ChunkTransferError::LengthMismatch {
                worker_group_id,
                chunk_index,
                declared: chunk.byte_length,
                actual,
            });
        }
        if chunk_index >= chunk.total_chunks {
            return Err(ChunkTransferError::ChunkIndexOutOfRange {
                worker_group_id,
                chunk_index,
                total_chunks: chunk.total_chunks,
            });
        }
        if chunk.is_terminal != (chunk_index + 1 == chunk.total_chunks) {
            return Err(ChunkTransferError::TerminalFlagMismatch {
                worker_group_id,
                chunk_index,
            });
        }
        match self.total_chunks {
            Some(expected) if expected != chunk.total_chunks => {
                return Err(ChunkTransferError::InconsistentChunkCount {
                    worker_group_id,
                    expected,
                    received: chunk.total_chunks,
                });
            }
            Some(_) => {}
            None => self.total_chunks = Some(chunk.total_chunks),
        }
        if self.chunks.contains_key(&chunk_index) {
            return Err(ChunkTransferError::DuplicateChunk {
                worker_group_id,
                chunk_index,
            });
        }
        if *blake3::hash(&chunk.bytes).as_bytes() != chunk.digest {
            return Err(ChunkTransferError::DigestMismatch {
                worker_group_id,
                chunk_index,
            });
        }
        self.chunks.insert(chunk_index, chunk);
        Ok(())
    }

    /// Commit the validated ordered payload identity without copying its bytes.
    pub(crate) fn update_digest(&self, hasher: &mut blake3::Hasher) {
        for chunk in self.chunks.values() {
            hasher.update(&chunk.byte_offset.to_le_bytes());
            hasher.update(&chunk.byte_length.to_le_bytes());
            hasher.update(&chunk.digest);
        }
    }

    /// Check closure without consuming or copying the retained payloads.
    ///
    /// Per-chunk framing, lengths and digests were checked at admission. Closure
    /// additionally requires a bounded byte declaration, every declared index,
    /// contiguous offsets and the declared whole-payload length, in that order.
    pub(crate) fn validate(
        &self,
        declared_total: u32,
        declared_bytes: u64,
    ) -> Result<(), ChunkTransferError> {
        let worker_group_id = self.worker_group_id;
        if declared_bytes > MAX_TRANSFER_BYTES {
            return Err(ChunkTransferError::TransferTooLarge {
                worker_group_id,
                declared: declared_bytes,
            });
        }
        let mut assembled_bytes = 0;
        for chunk_index in 0..declared_total {
            let chunk = self
                .chunks
                .get(&chunk_index)
                .ok_or(ChunkTransferError::MissingChunk {
                    worker_group_id,
                    chunk_index,
                })?;
            if chunk.byte_offset != assembled_bytes {
                return Err(ChunkTransferError::OffsetMismatch {
                    worker_group_id,
                    chunk_index,
                    declared: chunk.byte_offset,
                    expected: assembled_bytes,
                });
            }
            assembled_bytes += chunk.bytes.len() as u64;
        }
        if assembled_bytes != declared_bytes {
            return Err(ChunkTransferError::ByteLengthMismatch {
                worker_group_id,
                declared: declared_bytes,
                assembled: assembled_bytes,
            });
        }
        Ok(())
    }

    /// Reassemble in chunk order after validating complete closure.
    ///
    /// Size the buffer from the bytes that actually arrived — never from the
    /// unauthenticated declaration — so a hostile worker group cannot drive an
    /// allocation it never has to back with traffic.
    pub fn finish(
        self,
        declared_total: u32,
        declared_bytes: u64,
    ) -> Result<Vec<u8>, ChunkTransferError> {
        self.validate(declared_total, declared_bytes)?;
        let retained_bytes: usize = self.chunks.values().map(|chunk| chunk.bytes.len()).sum();
        let mut assembled = Vec::with_capacity(retained_bytes);
        for chunk in self.chunks.into_values().take(declared_total as usize) {
            assembled.extend_from_slice(&chunk.bytes);
        }
        Ok(assembled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_payload_splits_offsets_and_digests() {
        let chunks = chunk_payload(7, b"abcdefgh", 3).expect("chunked");
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].byte_offset, 0);
        assert_eq!(chunks[1].byte_offset, 3);
        assert_eq!(chunks[2].byte_offset, 6);
        assert_eq!(chunks[2].byte_length, 2);
        assert!(chunks[2].is_terminal);
        assert!(!chunks[0].is_terminal);
        for chunk in &chunks {
            assert_eq!(chunk.worker_group_id, 7);
            assert_eq!(chunk.total_chunks, 3);
            assert_eq!(*blake3::hash(&chunk.bytes).as_bytes(), chunk.digest);
        }
    }

    #[test]
    fn empty_payload_yields_no_chunks() {
        assert!(chunk_payload(0, b"", 16).expect("chunked").is_empty());
    }

    #[test]
    fn reassembly_is_order_independent_and_proves_the_whole() {
        let chunks = chunk_payload(0, b"abcdefgh", 3).expect("chunked");
        let mut reassembly = ChunkReassembly::new(0);
        for chunk in chunks.iter().rev() {
            reassembly.accept(chunk.clone()).expect("accepted");
        }
        assert!(reassembly.is_complete());
        assert_eq!(
            reassembly.finish(3, 8).expect("assembled"),
            b"abcdefgh".to_vec()
        );
    }

    #[test]
    fn borrowed_validation_preserves_chunks_for_completion_and_finish() {
        let chunks = chunk_payload(0, b"abcd", 2).expect("chunked");
        let mut reassembly = ChunkReassembly::new(0);
        reassembly.accept(chunks[0].clone()).expect("accepted");
        assert_eq!(
            reassembly.validate(2, 4),
            Err(ChunkTransferError::MissingChunk {
                worker_group_id: 0,
                chunk_index: 1,
            })
        );
        reassembly.accept(chunks[1].clone()).expect("accepted");
        reassembly.validate(2, 4).expect("complete");
        reassembly.validate(2, 4).expect("still complete");
        assert_eq!(
            reassembly.finish(2, 4).expect("assembled"),
            b"abcd".to_vec()
        );
    }

    #[test]
    fn borrowed_validation_preserves_closure_error_priority() {
        let mut chunks = chunk_payload(0, b"abcdef", 2).expect("chunked");
        chunks[0].byte_offset = 1;
        let mut reassembly = ChunkReassembly::new(0);
        reassembly.accept(chunks[0].clone()).expect("accepted");
        assert_eq!(
            reassembly.validate(3, MAX_TRANSFER_BYTES + 1),
            Err(ChunkTransferError::TransferTooLarge {
                worker_group_id: 0,
                declared: MAX_TRANSFER_BYTES + 1,
            })
        );
        let expected = Err(ChunkTransferError::OffsetMismatch {
            worker_group_id: 0,
            chunk_index: 0,
            declared: 1,
            expected: 0,
        });
        assert_eq!(reassembly.validate(3, 7), expected);
        assert_eq!(reassembly.finish(3, 7).map(|_| ()), expected);
    }

    #[test]
    fn a_hole_is_refused_at_finish() {
        let chunks = chunk_payload(0, b"abcdefgh", 3).expect("chunked");
        let mut reassembly = ChunkReassembly::new(0);
        reassembly.accept(chunks[0].clone()).expect("accepted");
        reassembly.accept(chunks[2].clone()).expect("accepted");
        assert!(!reassembly.is_complete());
        assert_eq!(
            reassembly.finish(3, 8),
            Err(ChunkTransferError::MissingChunk {
                worker_group_id: 0,
                chunk_index: 1,
            })
        );
    }

    #[test]
    fn a_replayed_index_is_refused() {
        let chunks = chunk_payload(0, b"abcdefgh", 3).expect("chunked");
        let mut reassembly = ChunkReassembly::new(0);
        reassembly.accept(chunks[0].clone()).expect("accepted");
        assert_eq!(
            reassembly.accept(chunks[0].clone()),
            Err(ChunkTransferError::DuplicateChunk {
                worker_group_id: 0,
                chunk_index: 0,
            })
        );
    }

    #[test]
    fn a_digest_that_does_not_cover_the_payload_is_refused() {
        let mut chunk = chunk_payload(0, b"abcd", 16).expect("chunked")[0].clone();
        chunk.bytes = b"abce".to_vec();
        let mut reassembly = ChunkReassembly::new(0);
        assert_eq!(
            reassembly.accept(chunk),
            Err(ChunkTransferError::DigestMismatch {
                worker_group_id: 0,
                chunk_index: 0,
            })
        );
    }

    #[test]
    fn declared_length_must_cover_the_payload() {
        let mut chunk = chunk_payload(0, b"abcd", 16).expect("chunked")[0].clone();
        chunk.byte_length = 3;
        let mut reassembly = ChunkReassembly::new(0);
        assert_eq!(
            reassembly.accept(chunk),
            Err(ChunkTransferError::LengthMismatch {
                worker_group_id: 0,
                chunk_index: 0,
                declared: 3,
                actual: 4,
            })
        );
    }

    #[test]
    fn declared_chunk_total_is_bounded_before_any_slot_is_retained() {
        let mut chunk = chunk_payload(0, b"abcd", 16).expect("chunked")[0].clone();
        chunk.total_chunks = MAX_CHUNKS_PER_TRANSFER + 1;
        chunk.is_terminal = false;
        let mut reassembly = ChunkReassembly::new(0);
        assert_eq!(
            reassembly.accept(chunk),
            Err(ChunkTransferError::TotalChunksExceedsLimit {
                worker_group_id: 0,
                total_chunks: MAX_CHUNKS_PER_TRANSFER + 1,
            })
        );
    }

    #[test]
    fn declared_total_bytes_is_bounded_before_assembly_allocates() {
        let chunks = chunk_payload(0, b"abcd", 2).expect("chunked");
        let mut reassembly = ChunkReassembly::new(0);
        for chunk in chunks {
            reassembly.accept(chunk).expect("accepted");
        }
        assert_eq!(
            reassembly.finish(2, MAX_TRANSFER_BYTES + 1),
            Err(ChunkTransferError::TransferTooLarge {
                worker_group_id: 0,
                declared: MAX_TRANSFER_BYTES + 1,
            })
        );
    }

    #[test]
    fn a_non_contiguous_offset_is_refused() {
        let mut chunks = chunk_payload(0, b"abcdefgh", 3).expect("chunked");
        chunks[1].byte_offset = 99;
        let mut reassembly = ChunkReassembly::new(0);
        for chunk in chunks {
            reassembly.accept(chunk).expect("accepted");
        }
        assert_eq!(
            reassembly.finish(3, 8),
            Err(ChunkTransferError::OffsetMismatch {
                worker_group_id: 0,
                chunk_index: 1,
                declared: 99,
                expected: 3,
            })
        );
    }
}
