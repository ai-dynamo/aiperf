// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production-path coverage for canonical capture through the real host consumer.
//!
//! The adapter-primitive suite in `crate::streaming` drives test-local adapters
//! and therefore cannot detect a regression in production decoding, frontier
//! translation, exhaustion accounting, or seal counting. This suite supplies
//! that coverage: the real `StreamingDynamoFormat` decoder is driven by
//! `PreparedStreamingSnapshot::capture`, the host consumer that production
//! streaming execution uses.
//!
//! What each assertion actually guards:
//!
//! - **decoding** — the captured fragments are the records the real JSONL
//!   decoder parsed, with their real session identities and event times;
//! - **frontier translation** — the real `advance_source_frontier` contributes a
//!   session watermark at the greatest event time actually emitted;
//! - **exhaustion accounting** — `capture` refuses a partition whose exhaustion
//!   receipt disagrees with the fragments it handed out, so the assertion that
//!   capture succeeds proves the decoder's `fragment_count` is exact;
//! - **seal counting** — `capture` refuses a seal whose `partition_count`
//!   disagrees with the partitions it consumed, so the captured single seal
//!   proves the format counted exactly one begun partition.
//!
//! The source here is a finite in-memory object acquired through the real
//! sequential seam, so the decoder's chunking, carry buffer, and exhaustion
//! detection all run for real.

use std::cell::Cell;
use std::num::NonZeroUsize;
use std::rc::Rc;

use aiperf_workloads::streaming::formats::streaming_dynamo::{
    STREAMING_DYNAMO_DESCRIPTOR, StreamingDynamoFormatFactory,
};
use aiperf_workloads::streaming::{
    budget::{BudgetLimits, StreamingResourceBudget},
    failure::{AcquisitionFailureCode, StreamSourceError},
    format::{
        DecodeBatchBudget, DecodeStep, DecoderCheckpoint, DecoderResumeState,
        StreamingDatasetFormatFactory, StreamingFormatPrepareContext,
    },
    identity::{ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId},
    progress::StreamRunIdentity,
    reliability::{
        OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
        StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
    },
    snapshot::{PortableStreamingEvent, PreparedStreamingSnapshot},
    source::{
        AcquiredPartition, AcquisitionBudget, BudgetedSourceChunk, PartitionAccessKind,
        PartitionAccessRequest, SequentialSourceChunk, SourceEvent, SourceFrontier,
        SourcePartition, SourcePartitionContent, SourceSeal, SourceSnapshotReceipt,
        StreamingDatasetSource, StreamingResumeGranularity, StreamingSequentialReader,
        StreamingSourceDescriptor, StreamingSourceMode, StreamingSourceOrdering,
        StreamingSourcePlacement, StreamingSourceRetention,
    },
    unit::{SessionMutationV1, SourcePosition},
};
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::value::RawValue;

static IN_MEMORY_SOURCE_DESCRIPTOR: StreamingSourceDescriptor = StreamingSourceDescriptor {
    id: "test_in_memory_object",
    description: "In-memory immutable JSONL object",
    modes: &[StreamingSourceMode::Finite],
    access: &[PartitionAccessKind::Sequential],
    ordering: StreamingSourceOrdering::Partition,
    resume: &[StreamingResumeGranularity::Byte],
    has_event_time: true,
    has_stable_record_ids: true,
    retention: StreamingSourceRetention::BoundedMemory,
    placement: StreamingSourcePlacement::ControllerOnly,
    supports_virtual_clock: true,
};

const PARTITION_IDENTITY: ImmutableObjectIdentity = ImmutableObjectIdentity::from_bytes([0x21; 32]);
const STREAM_DIGEST: ContentDigest = ContentDigest::from_bytes([0x71; 32]);
const PROFILE_DIGEST: ContentDigest = ContentDigest::from_bytes([0xa5; 32]);
const SOURCE_SNAPSHOT_DIGEST: ContentDigest = ContentDigest::from_bytes([0x31; 32]);

fn run_identity() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32]))
}

fn raw(value: serde_json::Value) -> Box<RawValue> {
    RawValue::from_string(value.to_string()).expect("valid raw configuration")
}

fn authored_config() -> serde_json::Value {
    serde_json::json!({
        "max_record_bytes": 4096,
        "max_chunk_bytes": 64,
        "max_block_hashes_per_record": 64,
        "max_block_size": 1024,
        "max_input_length": 1_048_576,
    })
}

// ---------------------------------------------------------------------------
// Finite in-memory source over the real sequential seam
// ---------------------------------------------------------------------------

struct SliceReader {
    bytes: Rc<Vec<u8>>,
    next: usize,
}

#[async_trait(?Send)]
impl StreamingSequentialReader for SliceReader {
    async fn next_chunk(
        &mut self,
        max_bytes: NonZeroUsize,
        budget: &AcquisitionBudget,
    ) -> Result<Option<SequentialSourceChunk>, StreamSourceError> {
        if self.next >= self.bytes.len() {
            return Ok(None);
        }
        let end = (self.next + max_bytes.get()).min(self.bytes.len());
        let slice = self.bytes[self.next..end].to_vec();
        let length = slice.len();
        let lease = budget.acquire_memory(1, length).await?;
        let chunk = BudgetedSourceChunk::new(Bytes::from(slice), lease)?;
        self.next = end;
        Ok(Some(SequentialSourceChunk::new(chunk, self.next as u64)))
    }
}

struct InMemoryPartitionContent {
    bytes: Rc<Vec<u8>>,
}

#[async_trait(?Send)]
impl SourcePartitionContent for InMemoryPartitionContent {
    fn identity(&self) -> &ImmutableObjectIdentity {
        &PARTITION_IDENTITY
    }

    fn size_bytes(&self) -> Option<u64> {
        Some(self.bytes.len() as u64)
    }

    async fn acquire(
        &self,
        request: PartitionAccessRequest,
        budget: &AcquisitionBudget,
    ) -> Result<AcquiredPartition, StreamSourceError> {
        let PartitionAccessRequest::Sequential { resume_offset } = request else {
            return Err(StreamSourceError::acquisition(AcquisitionFailureCode::Open));
        };
        let start = usize::try_from(resume_offset)
            .map_err(|_| StreamSourceError::acquisition(AcquisitionFailureCode::Open))?;
        let authority = budget.acquire_memory(1, 0).await?;
        AcquiredPartition::sequential(
            SourcePosition::new(1),
            PARTITION_IDENTITY,
            Some(self.bytes.len() as u64),
            resume_offset,
            Box::new(SliceReader {
                bytes: Rc::clone(&self.bytes),
                next: start,
            }),
            authority,
        )
    }
}

/// One partition, then one frontier, then an explicit seal.
struct InMemoryFiniteSource {
    bytes: Rc<Vec<u8>>,
    step: u8,
    snapshot: SourceSnapshotReceipt,
}

#[async_trait(?Send)]
impl StreamingDatasetSource for InMemoryFiniteSource {
    fn snapshot(&self) -> &SourceSnapshotReceipt {
        &self.snapshot
    }

    async fn next_event(&mut self) -> Result<SourceEvent, StreamSourceError> {
        self.step += 1;
        match self.step {
            1 => Ok(SourceEvent::Partition(SourcePartition::new(
                SourcePosition::new(1),
                Box::new(InMemoryPartitionContent {
                    bytes: Rc::clone(&self.bytes),
                }),
            ))),
            2 => Ok(SourceEvent::Frontier(SourceFrontier {
                through: SourcePosition::new(1),
            })),
            _ => Ok(SourceEvent::Seal(SourceSeal {
                final_position: Some(SourcePosition::new(1)),
                digest: SOURCE_SNAPSHOT_DIGEST,
            })),
        }
    }
}

// ---------------------------------------------------------------------------
// Test-local reliability reporter
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct CountingState {
    accepted: Cell<u64>,
}

#[derive(Debug)]
struct CountingEndpoint {
    state: Rc<CountingState>,
}

#[async_trait(?Send)]
impl StreamingIssueReporterEndpoint for CountingEndpoint {
    async fn report(
        &self,
        _issue: OrdinaryStreamingIssue,
    ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
        self.state.accepted.set(self.state.accepted.get() + 1);
        Ok(StreamingIssueReportStatus::Accepted)
    }
}

fn acquisition_budget() -> AcquisitionBudget {
    AcquisitionBudget::new(
        StreamingResourceBudget::new(BudgetLimits {
            max_items: 16,
            max_bytes: 1 << 20,
        })
        .expect("valid memory limits"),
        StreamingResourceBudget::new(BudgetLimits {
            max_items: 4,
            max_bytes: 1 << 20,
        })
        .expect("valid disk limits"),
    )
}

fn request_end_line(session: &str, request_id: &str, time_ms: i64, hash: i128) -> String {
    format!(
        r#"{{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":{time_ms},"agent_context":{{"session_id":"{session}"}},"request":{{"request_id":"{request_id}","model":"m","replay":{{"trace_block_size":16,"input_length":16,"input_sequence_hashes":[{hash}]}}}}}}"#
    )
}

// ---------------------------------------------------------------------------
// Host-consumer production path
// ---------------------------------------------------------------------------

/// `PreparedStreamingSnapshot::capture` over the real Dynamo decoder.
///
/// Capture itself refuses a partition whose exhaustion receipt disagrees with the
/// fragments it handed out, and a seal whose partition count disagrees with the
/// partitions it consumed, so a successful capture is exact exhaustion and seal
/// accounting. The event assertions then pin real decoding and real frontier
/// translation.
#[tokio::test(flavor = "current_thread")]
async fn capture_runs_production_decode_frontier_and_exhaustion() {
    let object = format!(
        "{}\n{}\n",
        request_end_line("session-a", "r-1", 10, 1),
        request_end_line("session-b", "r-2", 20, 2),
    );

    let state = Rc::new(CountingState::default());
    let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
        max_items: 64,
        max_bytes: 1 << 20,
    })
    .expect("valid fragment budget");
    let acquisition = acquisition_budget();
    let factory = StreamingDynamoFormatFactory::new(PROFILE_DIGEST);
    let validated = factory
        .validate(&raw(authored_config()), &IN_MEMORY_SOURCE_DESCRIPTOR)
        .expect("authored configuration validates");
    let context = StreamingFormatPrepareContext {
        run: run_identity(),
        stream_semantic_digest: STREAM_DIGEST,
        fragment_budget: fragment_budget.clone(),
        issue_reporter: StreamingIssueReporterHandle::new(CountingEndpoint {
            state: Rc::clone(&state),
        }),
        acquisition_budget: acquisition.clone(),
    };
    let format = factory.prepare(validated, &context).expect("prepare");

    let source = InMemoryFiniteSource {
        bytes: Rc::new(object.into_bytes()),
        step: 0,
        snapshot: SourceSnapshotReceipt {
            digest: SOURCE_SNAPSHOT_DIGEST,
        },
    };
    let decode_batch = DecodeBatchBudget {
        max_fragments: 8,
        max_bytes: 1 << 20,
    };
    let snapshot =
        PreparedStreamingSnapshot::capture(Box::new(source), format, &acquisition, decode_batch)
            .await
            .expect(
                "the host consumer accepts the real decoder's exhaustion receipt and seal count \
         (a wrong fragment_count or partition_count is refused here)",
            );

    assert_eq!(
        snapshot.source_digest, SOURCE_SNAPSHOT_DIGEST,
        "the snapshot carries the source's own discovery-snapshot identity"
    );
    assert_eq!(
        snapshot.format_digest, STREAMING_DYNAMO_DESCRIPTOR.semantic_digest,
        "the snapshot carries the real decoder's semantic identity"
    );

    // Real decoding: exactly the two records, in source order, with their real
    // session identities.
    let mut sessions = Vec::new();
    let mut latest_event_time = None;
    for event in &snapshot.events {
        if let PortableStreamingEvent::Fragment(fragment) = event {
            match &fragment.mutation {
                SessionMutationV1::DeferredRecordedRequest(deferred) => {
                    sessions.push(deferred.producer_session_id.clone());
                }
                other => panic!("expected a deferred recorded request, got {other:?}"),
            }
            if let Some(event_time) = fragment.event_time {
                latest_event_time = Some(event_time.get());
            }
        }
    }
    assert_eq!(
        sessions,
        vec!["session-a".to_owned(), "session-b".to_owned()],
        "capture preserves the real decoder's fragments in emission order"
    );

    // Real frontier translation: `advance_source_frontier` contributes one
    // watermark at the greatest event time actually emitted, and `seal`
    // contributes the closing one.
    let frontiers: Vec<i64> = snapshot
        .events
        .iter()
        .filter_map(|event| match event {
            PortableStreamingEvent::SessionFrontier { through, .. } => Some(through.get()),
            _ => None,
        })
        .collect();
    let expected_latest = latest_event_time.expect("the fixture records carry event time");
    assert_eq!(
        frontiers,
        vec![expected_latest, expected_latest],
        "the source frontier and the seal each translate to the greatest emitted event time"
    );

    // Exactly one seal, at the end, carrying the source's seal digest.
    assert!(
        matches!(
            snapshot.events.last(),
            Some(PortableStreamingEvent::Seal { .. })
        ),
        "the captured sequence ends in exactly one source seal"
    );
    let seals = snapshot
        .events
        .iter()
        .filter(|event| matches!(event, PortableStreamingEvent::Seal { .. }))
        .count();
    assert_eq!(seals, 1, "capture emits exactly one terminal seal");
    assert_eq!(
        snapshot
            .events
            .last()
            .and_then(PortableStreamingEvent::source_seal)
            .map(|seal| seal.digest),
        Some(SOURCE_SNAPSHOT_DIGEST),
        "the terminal seal is the source's own seal, not a synthesized close"
    );

    // The captured sequence is a valid portable artifact and round trips.
    let encoded = snapshot.encode().expect("the captured snapshot encodes");
    let decoded =
        PreparedStreamingSnapshot::decode(&encoded).expect("the captured snapshot decodes");
    assert_eq!(
        decoded.events.len(),
        snapshot.events.len(),
        "the captured sequence survives a portable round trip"
    );

    assert_eq!(
        state.accepted.get(),
        0,
        "a conformant production decode of clean records mints no issue receipt"
    );
}

/// `resume_after` names state *after* the final fragment.
///
/// The product contract (`aiperf_workloads::streaming::format`) defines
/// `DecodedFragmentBatch::resume_after` as the cursor immediately after the last
/// fragment, and the real decoder advances its cursor past every record it
/// consumes. Resuming from that exact cursor must therefore end the partition
/// with the already-consumed count, not replay the fragment.
#[tokio::test(flavor = "current_thread")]
async fn resuming_after_the_final_fragment_ends_instead_of_replaying() {
    let object = format!("{}\n", request_end_line("session-a", "r-1", 10, 1));

    let state = Rc::new(CountingState::default());
    let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
        max_items: 64,
        max_bytes: 1 << 20,
    })
    .expect("valid fragment budget");
    let acquisition = acquisition_budget();
    let factory = StreamingDynamoFormatFactory::new(PROFILE_DIGEST);
    let validated = factory
        .validate(&raw(authored_config()), &IN_MEMORY_SOURCE_DESCRIPTOR)
        .expect("authored configuration validates");
    let context = StreamingFormatPrepareContext {
        run: run_identity(),
        stream_semantic_digest: STREAM_DIGEST,
        fragment_budget: fragment_budget.clone(),
        issue_reporter: StreamingIssueReporterHandle::new(CountingEndpoint {
            state: Rc::clone(&state),
        }),
        acquisition_budget: acquisition.clone(),
    };
    let mut format = factory.prepare(validated, &context).expect("prepare");

    let decode_budget = DecodeBatchBudget {
        max_fragments: 8,
        max_bytes: 1 << 20,
    };
    let bytes = Rc::new(object.into_bytes());
    let partition = InMemoryPartitionContent {
        bytes: Rc::clone(&bytes),
    }
    .acquire(
        PartitionAccessRequest::Sequential { resume_offset: 0 },
        &acquisition,
    )
    .await
    .expect("fresh acquisition");
    let mut decoder = format
        .begin_partition(partition, None)
        .await
        .expect("decoder begins on a fresh partition");
    let batch = match decoder
        .next_batch(decode_budget)
        .await
        .expect("first decoder pull succeeds")
    {
        DecodeStep::Batch(batch) => batch,
        DecodeStep::End(_) => panic!("a nonempty object yields a batch first"),
    };
    assert_eq!(batch.fragments.len(), 1);
    let cursor = batch.resume_after.as_bytes().to_vec();
    drop(batch);

    // Resume from the host-retained cursor at the exact byte offset it names.
    let resume_offset = u64::from_le_bytes(
        cursor[0..8]
            .try_into()
            .expect("the cursor begins with its byte offset"),
    );
    let lease = fragment_budget
        .try_acquire(1, cursor.len())
        .expect("the cursor charge fits the harness budget");
    let checkpoint = DecoderCheckpoint {
        partition: PARTITION_IDENTITY,
        format_semantic_digest: STREAMING_DYNAMO_DESCRIPTOR.semantic_digest,
        state: DecoderResumeState::new(Bytes::from(cursor.clone()), lease)
            .expect("exact cursor charge"),
    };
    let replay = InMemoryPartitionContent {
        bytes: Rc::clone(&bytes),
    }
    .acquire(
        PartitionAccessRequest::Sequential { resume_offset },
        &acquisition,
    )
    .await
    .expect("replay acquisition");
    let mut resumed = format
        .begin_partition(replay, Some(checkpoint))
        .await
        .expect("decoder resumes from the host-retained cursor");

    match resumed
        .next_batch(decode_budget)
        .await
        .expect("resumed decoder pull succeeds")
    {
        DecodeStep::End(receipt) => {
            assert_eq!(
                receipt.fragment_count, 1,
                "the exhaustion receipt counts the fragment already consumed, not a replay"
            );
            assert_eq!(
                receipt.final_state.as_bytes(),
                cursor.as_slice(),
                "ending after the consumed fragment preserves the exact retained cursor"
            );
        }
        DecodeStep::Batch(batch) => panic!(
            "resuming after the final fragment must end the partition, not replay it; \
             got {} fragment(s)",
            batch.fragments.len()
        ),
    }
}
