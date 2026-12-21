// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generic distributed capture transfer.
//!
//! After a worker group finishes its run it hands the controller two things, in this
//! order:
//!
//! 1. zero or more [`BoundedChunkV1`] frames carrying the worker group's exact-record
//!    artifact bytes, and
//! 2. exactly one [`WorkerGroupCaptureBundleV1`] carrying the worker group's presence-tagged
//!    folded projections.
//!
//! The chunk stream is *conditional*: a worker group emits chunks only when the run
//! plan's [`ExportCapturePlan`](aiperf_results::export::capture::ExportCapturePlan)
//! declares that some exporter needs exact records
//! (`requires_exact_records`). The bundle is *unconditional* — it is sent even
//! when every projection is [`FoldedProjection::Absent`] — because its absence is
//! the controller's only positive signal that a worker group never reported.
//!
//! [`CaptureAssembler`] is the controller side. It admits a frame only from a
//! registered worker group, retains each chunk through the shared
//! [`ChunkReassembly`], and reassembles by index so arrival order is
//! irrelevant. [`CaptureAssembler::finish`] refuses to produce a result while
//! any expected worker group is still missing its bundle or any chunk.
//!
//! The chunk frame, the splitter and the per-chunk validation are the shared
//! bounded-chunk machinery in [`crate::distributed::chunk`], which the terminal
//! partition carriage also uses. This module owns the capture stream's closure:
//! the mandatory bundle that proves a worker group reported.
//!
//! This module is transport-neutral: it owns the frames and the validation, not
//! the wire.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use aiperf_workloads::graph::replay::TraceTerminalReason;
use aiperf_workloads::graph::supplement::{GraphWorkerGroupSupplement, PlannedReplayTraceInstance};
use aiperf_workloads::graph::tools::is_recorded_submission_completion;

use crate::distributed::chunk::{BoundedChunkV1, ChunkReassembly, ChunkTransferError};

/// Replay-only terminal facts sent beside the version-one graph supplement receipt.
///
/// This intentionally rides the internal capture bundle rather than changing the
/// version-one `TraceTerminalSupplement` wire used by generic graph consumers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayTerminalEvidence {
    /// One typed terminal reason for every trace assigned to this worker group.
    pub terminal_reasons: BTreeMap<PlannedReplayTraceInstance, TraceTerminalReason>,
}

impl ReplayTerminalEvidence {
    /// Extract the replay-only facts before a worker serializes its generic receipt.
    pub fn from_supplement(supplement: &GraphWorkerGroupSupplement) -> Self {
        Self {
            terminal_reasons: supplement
                .traces
                .iter()
                .map(|trace| {
                    let identity = trace.planned_identity.clone().unwrap_or_else(|| {
                        PlannedReplayTraceInstance::new(
                            supplement.worker_group_id,
                            trace.trajectory_id.clone(),
                            trace.trace_id.clone(),
                        )
                    });
                    let terminal_reason = match trace.completion {
                        aiperf_workloads::graph::execution::TraceCompletion::Exhausted => {
                            TraceTerminalReason::Exhausted
                        }
                        completion if is_recorded_submission_completion(completion) => {
                            TraceTerminalReason::Submitted
                        }
                        aiperf_workloads::graph::execution::TraceCompletion::CompletedByNode {
                            ..
                        } => TraceTerminalReason::UnverifiedNodeCompletion,
                    };
                    (identity, terminal_reason)
                })
                .collect(),
        }
    }
}

/// A folded projection that is always transmitted, carrying its presence.
///
/// A worker group that has nothing for a projection sends [`Self::Absent`] rather than
/// omitting the field, so "the worker group had no data" and "the worker group never reported"
/// stay distinguishable at the controller.
///
/// The serde representation is deliberately the default externally-tagged one:
/// the frames travel as MessagePack, and `rmp_serde` cannot decode an adjacently
/// tagged enum because that representation needs `deserialize_any`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FoldedProjection<T> {
    /// The worker group produced this projection.
    Present(T),
    /// The worker group produced nothing for this projection.
    Absent,
}

impl<T> FoldedProjection<T> {
    /// Whether this projection carries a value.
    pub fn is_present(&self) -> bool {
        matches!(self, Self::Present(_))
    }

    /// The carried value, if any.
    pub fn value(&self) -> Option<&T> {
        match self {
            Self::Present(value) => Some(value),
            Self::Absent => None,
        }
    }
}

/// The mandatory frame that closes one worker group's capture.
///
/// It declares what the worker group shipped (so the controller can prove nothing was
/// lost) and carries the worker group's folded projections.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupCaptureBundleV1 {
    /// Zero-based identifier of the emitting worker group.
    pub worker_group_id: u32,
    /// How many [`BoundedChunkV1`] frames this worker group emitted; `0` when the
    /// run plan requested no exact records.
    pub exact_chunk_count: u32,
    /// Total exact-record bytes this worker group emitted across all its chunks.
    pub exact_byte_length: u64,
    /// Folded metric projection.
    pub folded_metrics: FoldedProjection<serde_json::Value>,
    /// Folded summary projection.
    pub folded_summary: FoldedProjection<serde_json::Value>,
    /// Typed recorded-replay terminal facts, absent for generic runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_terminal_evidence: Option<ReplayTerminalEvidence>,
}

/// A refusal from the controller-side capture admission and assembly path.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CaptureTransferError {
    /// A bounded-chunk admission or reassembly refusal.
    #[error(transparent)]
    Chunk(#[from] ChunkTransferError),
    /// A chunk arrived after that worker group already closed with its bundle.
    #[error(
        "worker group {worker_group_id} sent chunk {chunk_index} after closing with its bundle"
    )]
    ChunkAfterBundle {
        /// The offending worker group.
        worker_group_id: u32,
        /// The offending chunk index.
        chunk_index: u32,
    },
    /// A second bundle arrived for a worker group that already closed.
    #[error("worker group {worker_group_id} sent more than one capture bundle")]
    DuplicateBundle {
        /// The offending worker group.
        worker_group_id: u32,
    },
    /// An expected worker group never sent its mandatory bundle.
    #[error("worker group {worker_group_id} never sent its capture bundle")]
    MissingBundle {
        /// The silent worker group.
        worker_group_id: u32,
    },
}

impl CaptureTransferError {
    /// The worker group an unexpected-frame refusal named, when this refusal is one.
    ///
    /// A refusal that names no worker group, or that names one the run never
    /// expected, answers `None`, so a caller can tell a late frame from an
    /// already excused group apart from every other capture fault.
    pub fn unexpected_worker_group(&self) -> Option<u32> {
        match self {
            Self::Chunk(ChunkTransferError::UnexpectedWorkerGroup { worker_group_id }) => {
                Some(*worker_group_id)
            }
            _ => None,
        }
    }
}

/// One worker group's in-progress capture on the controller.
#[derive(Debug)]
struct WorkerGroupCaptureState {
    /// The worker group's retained exact-record chunks.
    chunks: ChunkReassembly,
    /// The worker group's closing bundle, once it has arrived.
    bundle: Option<WorkerGroupCaptureBundleV1>,
}

impl WorkerGroupCaptureState {
    fn new(worker_group_id: u32) -> Self {
        Self {
            chunks: ChunkReassembly::new(worker_group_id),
            bundle: None,
        }
    }
}

/// Controller-side admission and reassembly for the distributed capture transfer.
///
/// Constructed over the controller's registered worker group set; a frame from any other
/// worker group is refused before its payload is retained.
#[derive(Debug)]
pub struct CaptureAssembler {
    worker_groups: BTreeMap<u32, WorkerGroupCaptureState>,
}

impl CaptureAssembler {
    /// Admit capture frames from exactly `expected_worker_groups`.
    pub fn new(expected_worker_groups: impl IntoIterator<Item = u32>) -> Self {
        let expected: BTreeSet<u32> = expected_worker_groups.into_iter().collect();
        Self {
            worker_groups: expected
                .into_iter()
                .map(|worker_group_id| {
                    (
                        worker_group_id,
                        WorkerGroupCaptureState::new(worker_group_id),
                    )
                })
                .collect(),
        }
    }

    /// Whether any worker group has delivered a capture frame yet.
    ///
    /// The controller uses this to distinguish "capture was never requested" from
    /// "capture was requested and is incomplete".
    pub fn has_activity(&self) -> bool {
        self.worker_groups
            .values()
            .any(|state| state.bundle.is_some() || state.chunks.has_chunks())
    }

    /// Validate and retain one exact-records chunk.
    pub fn accept_chunk(&mut self, chunk: BoundedChunkV1) -> Result<(), CaptureTransferError> {
        let worker_group_id = chunk.worker_group_id;
        let chunk_index = chunk.chunk_index;
        let state = self
            .worker_groups
            .get_mut(&worker_group_id)
            .ok_or(ChunkTransferError::UnexpectedWorkerGroup { worker_group_id })?;
        if state.bundle.is_some() {
            return Err(CaptureTransferError::ChunkAfterBundle {
                worker_group_id,
                chunk_index,
            });
        }
        Ok(state.chunks.accept(chunk)?)
    }

    /// Validate and retain one worker group's closing bundle.
    pub fn accept_bundle(
        &mut self,
        bundle: WorkerGroupCaptureBundleV1,
    ) -> Result<(), CaptureTransferError> {
        let worker_group_id = bundle.worker_group_id;
        let state = self
            .worker_groups
            .get_mut(&worker_group_id)
            .ok_or(ChunkTransferError::UnexpectedWorkerGroup { worker_group_id })?;
        if state.bundle.is_some() {
            return Err(CaptureTransferError::DuplicateBundle { worker_group_id });
        }
        state.bundle = Some(bundle);
        Ok(())
    }

    /// Drop a worker group the credit issuer evicted for silence, along with
    /// any partial chunk state it left behind.
    ///
    /// Every worker group emits its closing bundle unconditionally, so this
    /// barrier — like the controller's terminal-partition barrier — would
    /// otherwise wait on a process that is no longer answering until the
    /// whole-run collect timeout. A group dropped here is not merely excused
    /// from [`Self::is_complete`]: its retained chunks are released and
    /// [`Self::finish`] will not reassemble them, because a capture stream that
    /// never received its bundle has no authoritative chunk count and could not
    /// be proven whole.
    ///
    /// Returns whether a group was actually removed.
    pub fn excuse_worker_group(&mut self, worker_group_id: u32) -> bool {
        self.worker_groups.remove(&worker_group_id).is_some()
    }

    /// Validate one group's complete capture without consuming its retained bytes.
    ///
    /// Unlike [`Self::is_complete`], this proves the declared chunk count, every
    /// chunk's presence and contiguous offset, and the exact byte total. Per-chunk
    /// lengths, digests and framing have already been checked at admission.
    pub(crate) fn validate_group(&self, worker_group_id: u32) -> Result<(), CaptureTransferError> {
        let state = self
            .worker_groups
            .get(&worker_group_id)
            .ok_or(ChunkTransferError::UnexpectedWorkerGroup { worker_group_id })?;
        let bundle = state
            .bundle
            .as_ref()
            .ok_or(CaptureTransferError::MissingBundle { worker_group_id })?;
        let total = state.chunks.total_chunks().unwrap_or(0);
        if total != bundle.exact_chunk_count {
            return Err(ChunkTransferError::InconsistentChunkCount {
                worker_group_id,
                expected: total,
                received: bundle.exact_chunk_count,
            }
            .into());
        }
        Ok(state.chunks.validate(total, bundle.exact_byte_length)?)
    }

    /// Digest the fully validated bundle and exact-record chunk population.
    pub(crate) fn group_digest(&self, worker_group_id: u32) -> anyhow::Result<[u8; 32]> {
        self.validate_group(worker_group_id)?;
        let state = self
            .worker_groups
            .get(&worker_group_id)
            .ok_or(ChunkTransferError::UnexpectedWorkerGroup { worker_group_id })?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(&rmp_serde::to_vec_named(&state.bundle)?);
        state.chunks.update_digest(&mut hasher);
        Ok(*hasher.finalize().as_bytes())
    }

    /// Clear only one registered group's unaccepted capture candidate.
    ///
    /// The caller must authorize replacement of the exact unaccepted incarnation
    /// under the registry lock that also protects terminal acceptance. This
    /// assembler does not own accepted seals. Unlike excusal, reset preserves the
    /// expected group and never restores an unknown or already excused group.
    pub(crate) fn reset_group(&mut self, worker_group_id: u32) -> Result<(), CaptureTransferError> {
        let state = self
            .worker_groups
            .get_mut(&worker_group_id)
            .ok_or(ChunkTransferError::UnexpectedWorkerGroup { worker_group_id })?;
        *state = WorkerGroupCaptureState::new(worker_group_id);
        Ok(())
    }

    /// Whether every expected worker group has closed with its mandatory bundle.
    ///
    /// The controller's drain uses this as the capture-side completion predicate:
    /// capture frames arrive on their own velo handlers, so the work-partition
    /// barrier alone does not prove the capture stream is finished. This is an
    /// advisory closure predicate, not proof of valid capture; terminal acceptance
    /// must first call `validate_group` for the candidate group.
    pub fn is_complete(&self) -> bool {
        self.worker_groups
            .values()
            .all(|state| state.bundle.is_some())
    }

    /// Expected worker groups that have not yet closed with their mandatory bundle.
    pub fn missing_worker_groups(&self) -> Vec<u32> {
        self.worker_groups
            .iter()
            .filter(|(_, state)| state.bundle.is_none())
            .map(|(worker_group_id, _)| *worker_group_id)
            .collect()
    }

    /// Check every expected worker group and reassemble its artifact in chunk order.
    pub fn finish(self) -> Result<AssembledCapture, CaptureTransferError> {
        for worker_group_id in self.worker_groups.keys() {
            self.validate_group(*worker_group_id)?;
        }
        let mut exact_records = BTreeMap::new();
        let mut bundles = BTreeMap::new();
        for (worker_group_id, state) in self.worker_groups {
            let bundle = state
                .bundle
                .ok_or(CaptureTransferError::MissingBundle { worker_group_id })?;
            let assembled = state
                .chunks
                .finish(bundle.exact_chunk_count, bundle.exact_byte_length)?;
            exact_records.insert(worker_group_id, assembled);
            bundles.insert(worker_group_id, bundle);
        }
        Ok(AssembledCapture {
            exact_records,
            bundles,
        })
    }
}

/// The controller's complete, checked capture across every expected worker group.
#[derive(Debug)]
pub struct AssembledCapture {
    exact_records: BTreeMap<u32, Vec<u8>>,
    bundles: BTreeMap<u32, WorkerGroupCaptureBundleV1>,
}

impl AssembledCapture {
    /// One worker group's reassembled exact-record artifact; empty when that worker group
    /// shipped no exact records.
    pub fn exact_records_for(&self, worker_group_id: u32) -> Option<&[u8]> {
        self.exact_records
            .get(&worker_group_id)
            .map(|bytes| bytes.as_slice())
    }

    /// One worker group's folded projections.
    pub fn bundle_for(&self, worker_group_id: u32) -> Option<&WorkerGroupCaptureBundleV1> {
        self.bundles.get(&worker_group_id)
    }

    /// Replay-only typed terminal facts across the controller-validated bundle set.
    pub fn replay_terminal_reasons(
        &self,
    ) -> BTreeMap<PlannedReplayTraceInstance, TraceTerminalReason> {
        self.bundles
            .values()
            .filter_map(|bundle| bundle.replay_terminal_evidence.as_ref())
            .flat_map(|evidence| evidence.terminal_reasons.clone())
            .collect()
    }

    /// Worker group identities in ascending order.
    pub fn worker_group_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.exact_records.keys().copied()
    }

    /// Total exact-record bytes assembled across every worker group.
    pub fn total_exact_bytes(&self) -> u64 {
        self.exact_records
            .values()
            .map(|bytes| bytes.len() as u64)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::chunk::{MAX_CHUNKS_PER_TRANSFER, MAX_TRANSFER_BYTES, chunk_payload};

    #[test]
    fn replay_terminal_evidence_requires_registered_openlab_completion() {
        let generic = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
            "run".into(),
            "trajectory-generic".into(),
            "generic".into(),
            0,
            "recorded_replay",
        )
        .with_completion(aiperf_workloads::graph::execution::TraceCompletion::completed_by_node());
        let submitted = aiperf_workloads::graph::supplement::TraceTerminalSupplement::new(
            "run".into(),
            "trajectory-submitted".into(),
            "submitted".into(),
            0,
            "recorded_replay",
        )
        .with_completion(
            aiperf_workloads::graph::execution::TraceCompletion::completed_by_node_with(
                aiperf_workloads::graph::tools::OPENLAB_SUBMISSION_COMPLETION_EVIDENCE,
            ),
        );
        let supplement =
            GraphWorkerGroupSupplement::new(0, vec![generic, submitted], BTreeSet::new());

        let evidence = ReplayTerminalEvidence::from_supplement(&supplement);

        assert_eq!(
            evidence.terminal_reasons
                [&PlannedReplayTraceInstance::new(0, "trajectory-generic", "generic",)],
            TraceTerminalReason::UnverifiedNodeCompletion,
        );
        assert_eq!(
            evidence.terminal_reasons
                [&PlannedReplayTraceInstance::new(0, "trajectory-submitted", "submitted",)],
            TraceTerminalReason::Submitted,
        );
    }

    fn bundle(worker_group_id: u32, chunks: u32, bytes: u64) -> WorkerGroupCaptureBundleV1 {
        WorkerGroupCaptureBundleV1 {
            worker_group_id,
            exact_chunk_count: chunks,
            exact_byte_length: bytes,
            folded_metrics: FoldedProjection::Absent,
            folded_summary: FoldedProjection::Absent,
            replay_terminal_evidence: None,
        }
    }

    #[test]
    fn validation_requires_a_registered_group_and_its_bundle() {
        let mut assembler = CaptureAssembler::new([0]);
        assert_eq!(
            assembler.validate_group(1),
            Err(CaptureTransferError::Chunk(
                ChunkTransferError::UnexpectedWorkerGroup { worker_group_id: 1 }
            ))
        );
        assert_eq!(
            assembler.validate_group(0),
            Err(CaptureTransferError::MissingBundle { worker_group_id: 0 })
        );
        assembler
            .accept_bundle(bundle(0, 0, 0))
            .expect("bundle accepted");
        assembler
            .validate_group(0)
            .expect("empty capture validated");
        assembler
            .validate_group(0)
            .expect("validation is non-consuming");
        assert_eq!(
            assembler.finish().expect("complete").exact_records_for(0),
            Some(&b""[..])
        );
    }

    #[test]
    fn validation_refuses_missing_chunks_despite_the_closing_bundle() {
        let chunks = chunk_payload(0, b"abcdef", 2).expect("chunked");
        let mut assembler = CaptureAssembler::new([0]);
        assembler.accept_chunk(chunks[2].clone()).expect("accepted");
        assembler.accept_chunk(chunks[0].clone()).expect("accepted");
        assembler
            .accept_bundle(bundle(0, 3, 6))
            .expect("bundle accepted");
        assert!(assembler.is_complete(), "bundle closure is not validation");
        let expected = Err(CaptureTransferError::Chunk(
            ChunkTransferError::MissingChunk {
                worker_group_id: 0,
                chunk_index: 1,
            },
        ));
        assert_eq!(assembler.validate_group(0), expected);
        assert_eq!(assembler.validate_group(0), expected);
        assert_eq!(assembler.finish().map(|_| ()), expected);
    }

    #[test]
    fn validation_refuses_wrong_chunk_count_bytes_and_offsets() {
        for (count, bytes, offset, expected) in [
            (
                1,
                4,
                2,
                ChunkTransferError::InconsistentChunkCount {
                    worker_group_id: 0,
                    expected: 2,
                    received: 1,
                },
            ),
            (
                2,
                3,
                2,
                ChunkTransferError::ByteLengthMismatch {
                    worker_group_id: 0,
                    declared: 3,
                    assembled: 4,
                },
            ),
            (
                2,
                5,
                2,
                ChunkTransferError::ByteLengthMismatch {
                    worker_group_id: 0,
                    declared: 5,
                    assembled: 4,
                },
            ),
            (
                2,
                4,
                3,
                ChunkTransferError::OffsetMismatch {
                    worker_group_id: 0,
                    chunk_index: 1,
                    declared: 3,
                    expected: 2,
                },
            ),
        ] {
            let mut chunks = chunk_payload(0, b"abcd", 2).expect("chunked");
            chunks[1].byte_offset = offset;
            let mut assembler = CaptureAssembler::new([0]);
            for chunk in chunks {
                assembler.accept_chunk(chunk).expect("accepted");
            }
            assembler
                .accept_bundle(bundle(0, count, bytes))
                .expect("bundle accepted");
            assert_eq!(
                assembler.validate_group(0),
                Err(CaptureTransferError::Chunk(expected.clone()))
            );
            assert_eq!(
                assembler.finish().map(|_| ()),
                Err(CaptureTransferError::Chunk(expected))
            );
        }
    }

    #[test]
    fn reset_discards_only_the_candidate_without_population_union() {
        let predecessor = chunk_payload(0, b"old!", 2).expect("chunked");
        let successor = chunk_payload(0, b"new!", 2).expect("chunked");
        let mut assembler = CaptureAssembler::new([0, 1]);
        assembler
            .accept_chunk(predecessor[0].clone())
            .expect("accepted");
        let mut old_bundle = bundle(0, 2, 4);
        old_bundle.folded_metrics = FoldedProjection::Present(serde_json::json!({"old": true}));
        assembler
            .accept_bundle(old_bundle)
            .expect("bundle accepted");
        assembler
            .accept_chunk(chunk_payload(1, b"stay", 4).expect("chunked").remove(0))
            .expect("accepted");
        assembler
            .accept_bundle(bundle(1, 1, 4))
            .expect("bundle accepted");

        assembler.reset_group(0).expect("candidate reset");
        assert_eq!(assembler.missing_worker_groups(), vec![0]);
        assert!(!assembler.is_complete());
        assembler.validate_group(1).expect("other group untouched");
        assert_eq!(
            assembler.validate_group(0),
            Err(CaptureTransferError::MissingBundle { worker_group_id: 0 })
        );
        assembler
            .accept_chunk(successor[1].clone())
            .expect("accepted");
        assembler
            .accept_bundle(bundle(0, 2, 4))
            .expect("bundle accepted");
        assert_eq!(
            assembler.validate_group(0),
            Err(CaptureTransferError::Chunk(
                ChunkTransferError::MissingChunk {
                    worker_group_id: 0,
                    chunk_index: 0,
                }
            ))
        );

        assembler.reset_group(0).expect("candidate reset again");
        for chunk in chunk_payload(0, b"new", 3).expect("chunked") {
            assembler.accept_chunk(chunk).expect("accepted");
        }
        assembler
            .accept_bundle(bundle(0, 1, 3))
            .expect("bundle accepted");
        assembler.validate_group(0).expect("successor validated");
        let assembled = assembler.finish().expect("complete");
        assert_eq!(assembled.exact_records_for(0), Some(&b"new"[..]));
        assert_eq!(assembled.exact_records_for(1), Some(&b"stay"[..]));
        assert_eq!(
            assembled
                .bundle_for(0)
                .expect("successor bundle")
                .folded_metrics,
            FoldedProjection::Absent
        );
        assert_eq!(assembled.total_exact_bytes(), 7);
    }

    #[test]
    fn reset_preserves_membership_and_never_restores_an_excused_group() {
        let mut assembler = CaptureAssembler::new([0, 1]);
        assembler
            .accept_bundle(bundle(0, 0, 0))
            .expect("bundle accepted");
        assert!(assembler.has_activity());
        assembler.reset_group(0).expect("candidate reset");
        assert!(!assembler.has_activity());
        assert_eq!(assembler.missing_worker_groups(), vec![0, 1]);
        assert!(assembler.excuse_worker_group(1));
        for worker_group_id in [1, 2] {
            assert_eq!(
                assembler.reset_group(worker_group_id),
                Err(CaptureTransferError::Chunk(
                    ChunkTransferError::UnexpectedWorkerGroup { worker_group_id }
                ))
            );
        }
        assert_eq!(assembler.missing_worker_groups(), vec![0]);
    }

    #[test]
    fn chunking_round_trips_through_the_assembler() {
        let bytes: Vec<u8> = (0..4_097u32).map(|index| index as u8).collect();
        let chunks = chunk_payload(2, &bytes, 512).expect("chunked");
        let mut assembler = CaptureAssembler::new([2]);
        for chunk in chunks.iter().rev() {
            assembler.accept_chunk(chunk.clone()).expect("accepted");
        }
        assembler
            .accept_bundle(WorkerGroupCaptureBundleV1 {
                worker_group_id: 2,
                exact_chunk_count: chunks.len() as u32,
                exact_byte_length: bytes.len() as u64,
                folded_metrics: FoldedProjection::Absent,
                folded_summary: FoldedProjection::Absent,
                replay_terminal_evidence: None,
            })
            .expect("bundle accepted");
        assembler.validate_group(2).expect("capture validated");
        assembler
            .validate_group(2)
            .expect("validation is non-consuming");
        let assembled = assembler.finish().expect("complete");
        assert_eq!(assembled.exact_records_for(2), Some(bytes.as_slice()));
    }

    #[test]
    fn a_chunk_with_corrupt_payload_is_refused_before_capture_validation() {
        let mut chunk = chunk_payload(0, b"abcd", 4).expect("chunked").remove(0);
        chunk.bytes[0] = b'x';
        let mut assembler = CaptureAssembler::new([0]);
        assert_eq!(
            assembler.accept_chunk(chunk),
            Err(CaptureTransferError::Chunk(
                ChunkTransferError::DigestMismatch {
                    worker_group_id: 0,
                    chunk_index: 0,
                }
            ))
        );
        assembler
            .accept_bundle(bundle(0, 1, 4))
            .expect("bundle accepted");
        assert_eq!(
            assembler.validate_group(0),
            Err(CaptureTransferError::Chunk(
                ChunkTransferError::MissingChunk {
                    worker_group_id: 0,
                    chunk_index: 0,
                }
            ))
        );
    }

    #[test]
    fn declared_length_must_cover_the_payload() {
        let mut chunk = chunk_payload(0, b"abcd", 16).expect("chunked")[0].clone();
        chunk.byte_length = 3;
        let mut assembler = CaptureAssembler::new([0]);
        assert_eq!(
            assembler.accept_chunk(chunk),
            Err(CaptureTransferError::Chunk(
                ChunkTransferError::LengthMismatch {
                    worker_group_id: 0,
                    chunk_index: 0,
                    declared: 3,
                    actual: 4,
                }
            ))
        );
    }

    #[test]
    fn declared_chunk_total_is_bounded_before_any_slot_is_retained() {
        let mut chunk = chunk_payload(0, b"abcd", 16).expect("chunked")[0].clone();
        chunk.total_chunks = MAX_CHUNKS_PER_TRANSFER + 1;
        chunk.is_terminal = false;
        let mut assembler = CaptureAssembler::new([0]);
        assert_eq!(
            assembler.accept_chunk(chunk),
            Err(CaptureTransferError::Chunk(
                ChunkTransferError::TotalChunksExceedsLimit {
                    worker_group_id: 0,
                    total_chunks: MAX_CHUNKS_PER_TRANSFER + 1,
                }
            ))
        );
    }

    #[test]
    fn declared_capture_length_is_bounded_before_assembly_allocates() {
        let mut assembler = CaptureAssembler::new([0]);
        assembler
            .accept_bundle(WorkerGroupCaptureBundleV1 {
                worker_group_id: 0,
                exact_chunk_count: 0,
                exact_byte_length: MAX_TRANSFER_BYTES + 1,
                folded_metrics: FoldedProjection::Absent,
                folded_summary: FoldedProjection::Absent,
                replay_terminal_evidence: None,
            })
            .expect("bundle accepted");
        assert_eq!(
            assembler.finish().map(|_| ()),
            Err(CaptureTransferError::Chunk(
                ChunkTransferError::TransferTooLarge {
                    worker_group_id: 0,
                    declared: MAX_TRANSFER_BYTES + 1,
                }
            ))
        );
    }

    #[test]
    fn bundle_chunk_count_must_match_what_arrived() {
        let chunks = chunk_payload(0, b"abcd", 2).expect("chunked");
        let mut assembler = CaptureAssembler::new([0]);
        assembler.accept_chunk(chunks[0].clone()).expect("accepted");
        assembler.accept_chunk(chunks[1].clone()).expect("accepted");
        assembler
            .accept_bundle(WorkerGroupCaptureBundleV1 {
                worker_group_id: 0,
                exact_chunk_count: 1,
                exact_byte_length: 4,
                folded_metrics: FoldedProjection::Absent,
                folded_summary: FoldedProjection::Absent,
                replay_terminal_evidence: None,
            })
            .expect("bundle accepted");
        assert_eq!(
            assembler.finish().map(|_| ()),
            Err(CaptureTransferError::Chunk(
                ChunkTransferError::InconsistentChunkCount {
                    worker_group_id: 0,
                    expected: 2,
                    received: 1,
                }
            ))
        );
    }
}
