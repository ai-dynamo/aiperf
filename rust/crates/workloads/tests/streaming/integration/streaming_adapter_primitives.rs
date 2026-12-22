// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executable contract of the streaming source and format *adapter primitives*.
//!
//! One scripted source and one scripted format are driven directly through the
//! adapter seams: strict configuration validation, partition acquisition through
//! `AcquiredPartition`, one leased fragment batch, parking under output
//! backpressure, exact-cursor resumption, and a controlled stop that wakes a
//! parked source without minting an issue or a seal.
//!
//! Scope, stated plainly: both adapters in this suite are test-local, so the
//! assertions prove the *contract shape* an adapter must satisfy, not the
//! behaviour of any production adapter. What they do prove is that a batch holds
//! and releases its exact output charge, that a decoder parks rather than
//! overdraw a budget its own output still holds, that a checkpoint restores byte
//! for byte, and that `resume_after` names state *after* the emitted fragment so
//! resuming from it ends the partition instead of replaying it.
//!
//! What they cannot prove, because no production code runs here, is production
//! decoding, frontier translation, exhaustion accounting, or seal counting. That
//! coverage is supplied separately by
//! the `streaming_snapshot_capture` integration test,
//! which drives the real Dynamo format through the real host consumer
//! (`PreparedStreamingSnapshot::capture`).

use std::cell::Cell;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aiperf_core::clock::SimClock;
use aiperf_workloads::streaming::{
    budget::{BudgetLimits, StreamingResourceBudget},
    failure::{
        AcquisitionFailureCode, DecodeFailureCode, OrderingFailureCode, SourceFailureCode,
        StreamFormatError, StreamSourceError,
    },
    format::{
        DecodeBatchBudget, DecodeReceipt, DecodeStep, DecodedFragmentBatch, DecoderCheckpoint,
        DecoderResumeState, FormatEvent, FormatEventSink, FormatProjection, FormatSealReceipt,
        FormatStateRetention, SessionWatermark, StreamingDatasetFormat,
        StreamingDatasetFormatFactory, StreamingFormatDescriptor, StreamingFormatPrepareContext,
        StreamingPartitionDecoder, ValidatedStreamingFormatConfig,
    },
    identity::{
        ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId, StableOrderKey, StableRecordId,
        StableSessionKey,
    },
    progress::StreamRunIdentity,
    reliability::{
        OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
        StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
    },
    source::{
        AcquiredPartition, AcquisitionBudget, BudgetedSourceChunk, OpenedStreamingDatasetSource,
        PartitionAccessKind, PartitionAccessRequest, PreparedStreamingDatasetSource,
        SequentialSourceChunk, SourceEvent, SourceFrontier, SourcePartition,
        SourcePartitionContent, SourceSeal, SourceSnapshotReceipt, StreamingDatasetSource,
        StreamingDatasetSourceFactory, StreamingResumeGranularity, StreamingSequentialReader,
        StreamingSourceDescriptor, StreamingSourceMode, StreamingSourceOrdering,
        StreamingSourcePlacement, StreamingSourcePrepareContext, StreamingSourceRetention,
        StreamingStopReceiver, ValidatedStreamingSourceConfig, streaming_stop_channel,
    },
    unit::{
        ConversationTurnFragment, EventTimeUtc, SessionFragmentLease, SessionMutationV1,
        SourcePosition, StreamingSessionFragment, UnitProvenance,
    },
};
use async_trait::async_trait;
use bytes::Bytes;
use serde::Deserialize;
use serde_json::value::RawValue;
use smallvec::SmallVec;

const PARTITION_BYTES: &[u8] = b"scripted-partition-bytes";
/// Base cursor identity of the scripted partition, before any progress marker.
const CURSOR_BYTES: &[u8] = b"cursor-1";
const FRAGMENT_CONTENT: &[u8] = b"scripted-turn";
/// Progress marker appended to [`CURSOR_BYTES`]: nothing emitted yet.
const UNCONSUMED_MARKER: u8 = 0;
/// Progress marker appended to [`CURSOR_BYTES`]: the sole record was emitted.
const CONSUMED_MARKER: u8 = 1;

fn run_identity() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32]))
}

fn partition_identity() -> ImmutableObjectIdentity {
    ImmutableObjectIdentity::from_bytes([0x21; 32])
}

fn raw(value: serde_json::Value) -> Box<RawValue> {
    RawValue::from_string(value.to_string()).expect("valid raw configuration")
}

// ---------------------------------------------------------------------------
// Host-owned reliability reporter (test-local, ledger-free)
// ---------------------------------------------------------------------------

/// Counters shared between the sole reporter owner and its erased endpoints.
#[derive(Debug, Default)]
struct CountingState {
    accepted: Cell<u64>,
    is_closed: Cell<bool>,
}

/// Endpoint that counts accepted issues without minting host disposition.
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
        if self.state.is_closed.get() {
            return Err(StreamingIssueReportError::Closed);
        }
        self.state.accepted.set(self.state.accepted.get() + 1);
        Ok(StreamingIssueReportStatus::Accepted)
    }
}

fn reporter(state: &Rc<CountingState>) -> StreamingIssueReporterHandle {
    StreamingIssueReporterHandle::new(CountingEndpoint {
        state: Rc::clone(state),
    })
}

// ---------------------------------------------------------------------------
// Scripted source
// ---------------------------------------------------------------------------

/// Shared gate that parks the first scripted step until the harness releases it.
///
/// Adapter factories are `Send + Sync`, so the gate cannot be an `Rc<Cell<_>>`.
#[derive(Debug, Default)]
struct ScriptGate {
    is_open: AtomicBool,
}

impl ScriptGate {
    fn is_open(&self) -> bool {
        self.is_open.load(Ordering::Relaxed)
    }

    fn open(&self) {
        self.is_open.store(true, Ordering::Relaxed);
    }
}

static SOURCE_DESCRIPTOR: StreamingSourceDescriptor = StreamingSourceDescriptor {
    id: "test_scripted",
    description: "Scripted conformance source",
    modes: &[StreamingSourceMode::Finite],
    access: &[PartitionAccessKind::Sequential],
    ordering: StreamingSourceOrdering::Partition,
    resume: &[StreamingResumeGranularity::Byte],
    has_event_time: false,
    has_stable_record_ids: true,
    retention: StreamingSourceRetention::BoundedMemory,
    placement: StreamingSourcePlacement::ControllerOnly,
    supports_virtual_clock: true,
};

static PARTITION_IDENTITY: ImmutableObjectIdentity =
    ImmutableObjectIdentity::from_bytes([0x21; 32]);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptedSourceConfig {
    partitions: u32,
}

#[derive(Debug)]
struct ScriptedSourceFactory {
    gate: Arc<ScriptGate>,
}

impl StreamingDatasetSourceFactory for ScriptedSourceFactory {
    fn descriptor(&self) -> &'static StreamingSourceDescriptor {
        &SOURCE_DESCRIPTOR
    }

    fn validate(
        &self,
        authored: &RawValue,
    ) -> Result<Box<dyn ValidatedStreamingSourceConfig>, StreamSourceError> {
        let config: ScriptedSourceConfig = serde_json::from_str(authored.get())
            .map_err(|_| StreamSourceError::source(SourceFailureCode::Discovery))?;
        Ok(Box::new(config))
    }

    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingSourceConfig>,
        context: &StreamingSourcePrepareContext,
    ) -> Result<Box<dyn PreparedStreamingDatasetSource>, StreamSourceError> {
        let config = ValidatedStreamingSourceConfig::as_any(&*config)
            .downcast_ref::<ScriptedSourceConfig>()
            .expect("validated scripted source configuration");
        assert_eq!(
            config.partitions, 1,
            "the scripted source declares exactly one partition"
        );
        Ok(Box::new(ScriptedPreparedSource {
            gate: Arc::clone(&self.gate),
            reporter: context.issue_reporter.clone(),
        }))
    }
}

struct ScriptedPreparedSource {
    gate: Arc<ScriptGate>,
    reporter: StreamingIssueReporterHandle,
}

#[async_trait(?Send)]
impl PreparedStreamingDatasetSource for ScriptedPreparedSource {
    async fn open(
        self: Box<Self>,
        stop: StreamingStopReceiver,
    ) -> Result<OpenedStreamingDatasetSource, StreamSourceError> {
        let control = stop.control();
        Ok(OpenedStreamingDatasetSource {
            source: Box::new(ScriptedSource {
                gate: self.gate,
                stop,
                step: 0,
                snapshot: SourceSnapshotReceipt {
                    digest: ContentDigest::from_bytes([0x31; 32]),
                },
                _reporter: self.reporter,
            }),
            control,
        })
    }
}

struct ScriptedSource {
    gate: Arc<ScriptGate>,
    stop: StreamingStopReceiver,
    step: u8,
    snapshot: SourceSnapshotReceipt,
    _reporter: StreamingIssueReporterHandle,
}

#[async_trait(?Send)]
impl StreamingDatasetSource for ScriptedSource {
    fn snapshot(&self) -> &SourceSnapshotReceipt {
        &self.snapshot
    }

    async fn next_event(&mut self) -> Result<SourceEvent, StreamSourceError> {
        // A closed gate parks until the harness either releases it or stops the
        // source. Parking is never a seal.
        while !self.gate.is_open() {
            self.stop.stopped().await?;
        }
        self.step += 1;
        match self.step {
            1 | 2 => Ok(SourceEvent::Partition(SourcePartition::new(
                SourcePosition::new(1),
                Box::new(ScriptedPartitionContent),
            ))),
            3 => Ok(SourceEvent::Frontier(SourceFrontier {
                through: SourcePosition::new(1),
            })),
            _ => Ok(SourceEvent::Seal(SourceSeal {
                final_position: Some(SourcePosition::new(1)),
                digest: ContentDigest::from_bytes([0x31; 32]),
            })),
        }
    }
}

struct ScriptedPartitionContent;

#[async_trait(?Send)]
impl SourcePartitionContent for ScriptedPartitionContent {
    fn identity(&self) -> &ImmutableObjectIdentity {
        &PARTITION_IDENTITY
    }

    fn size_bytes(&self) -> Option<u64> {
        Some(PARTITION_BYTES.len() as u64)
    }

    async fn acquire(
        &self,
        request: PartitionAccessRequest,
        budget: &AcquisitionBudget,
    ) -> Result<AcquiredPartition, StreamSourceError> {
        let PartitionAccessRequest::Sequential { resume_offset } = request else {
            return Err(StreamSourceError::acquisition(AcquisitionFailureCode::Open));
        };
        let authority = budget.acquire_memory(1, 0).await?;
        AcquiredPartition::sequential(
            SourcePosition::new(1),
            partition_identity(),
            Some(PARTITION_BYTES.len() as u64),
            resume_offset,
            Box::new(ScriptedSequentialReader { is_done: false }),
            authority,
        )
    }
}

struct ScriptedSequentialReader {
    is_done: bool,
}

#[async_trait(?Send)]
impl StreamingSequentialReader for ScriptedSequentialReader {
    async fn next_chunk(
        &mut self,
        max_bytes: NonZeroUsize,
        budget: &AcquisitionBudget,
    ) -> Result<Option<SequentialSourceChunk>, StreamSourceError> {
        if self.is_done {
            return Ok(None);
        }
        let length = PARTITION_BYTES.len().min(max_bytes.get());
        let bytes = Bytes::from_static(PARTITION_BYTES).slice(0..length);
        let lease = budget.acquire_memory(1, length).await?;
        let chunk = BudgetedSourceChunk::new(bytes, lease)?;
        self.is_done = length == PARTITION_BYTES.len();
        Ok(Some(SequentialSourceChunk::new(chunk, length as u64)))
    }
}

// ---------------------------------------------------------------------------
// Scripted format
// ---------------------------------------------------------------------------

static FORMAT_DESCRIPTOR: StreamingFormatDescriptor = StreamingFormatDescriptor {
    id: "test_scripted_format",
    description: "Scripted conformance format",
    semantic_digest: ContentDigest::from_bytes([0xf0; 32]),
    media_types: &["application/x-ndjson"],
    input_schemas: &["test.scripted.v1"],
    required_access: PartitionAccessKind::Sequential,
    projection: FormatProjection::FullRecord,
    output_schema: "aiperf.streaming.session_fragment.v1",
    has_event_time: false,
    has_stable_record_ids: true,
    retention: FormatStateRetention::BoundedMemory,
    supports_virtual_clock: true,
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptedFormatConfig {
    fragments: u32,
}

#[derive(Debug)]
struct ScriptedFormatFactory {
    gate: Arc<ScriptGate>,
    fragment_budget: StreamingResourceBudget,
}

impl StreamingDatasetFormatFactory for ScriptedFormatFactory {
    fn descriptor(&self) -> &'static StreamingFormatDescriptor {
        &FORMAT_DESCRIPTOR
    }

    fn validate(
        &self,
        authored: &RawValue,
        source: &StreamingSourceDescriptor,
    ) -> Result<Box<dyn ValidatedStreamingFormatConfig>, StreamFormatError> {
        if !source.access.contains(&FORMAT_DESCRIPTOR.required_access) {
            return Err(StreamFormatError::decode(DecodeFailureCode::Schema));
        }
        let config: ScriptedFormatConfig = serde_json::from_str(authored.get())
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::Schema))?;
        Ok(Box::new(config))
    }

    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingFormatConfig>,
        context: &StreamingFormatPrepareContext,
    ) -> Result<Box<dyn StreamingDatasetFormat>, StreamFormatError> {
        let config = ValidatedStreamingFormatConfig::as_any(&*config)
            .downcast_ref::<ScriptedFormatConfig>()
            .expect("validated scripted format configuration");
        assert_eq!(
            config.fragments, 1,
            "the scripted format emits exactly one fragment"
        );
        Ok(Box::new(ScriptedFormat {
            gate: Arc::clone(&self.gate),
            fragment_budget: self.fragment_budget.clone(),
            partitions_sealed: 0,
            _reporter: context.issue_reporter.clone(),
        }))
    }
}

struct ScriptedFormat {
    gate: Arc<ScriptGate>,
    fragment_budget: StreamingResourceBudget,
    partitions_sealed: u64,
    _reporter: StreamingIssueReporterHandle,
}

#[async_trait(?Send)]
impl StreamingDatasetFormat for ScriptedFormat {
    fn descriptor(&self) -> &'static StreamingFormatDescriptor {
        &FORMAT_DESCRIPTOR
    }

    async fn begin_partition(
        &mut self,
        partition: AcquiredPartition,
        resume: Option<DecoderCheckpoint>,
    ) -> Result<Box<dyn StreamingPartitionDecoder>, StreamFormatError> {
        if let Some(resume) = &resume
            && resume.partition != *partition.identity()
        {
            return Err(StreamFormatError::decode(DecodeFailureCode::InvalidCursor));
        }
        self.partitions_sealed = 1;
        // The scripted cursor carries consumed progress, exactly as the production
        // Dynamo decoder advances its cursor past every record it emits
        // (`aiperf_workloads::streaming::formats::streaming_dynamo`). `resume_after` is
        // therefore state *after* the emitted fragment, so a decoder resumed from
        // it must end the partition rather than replay the fragment.
        let cursor = resume.map_or_else(
            || {
                let mut cursor = CURSOR_BYTES.to_vec();
                cursor.push(UNCONSUMED_MARKER);
                cursor
            },
            |resume| resume.state.as_bytes().to_vec(),
        );
        let fragments_emitted = u64::from(cursor.last().copied() == Some(CONSUMED_MARKER));
        Ok(Box::new(ScriptedDecoder {
            gate: Arc::clone(&self.gate),
            budget: self.fragment_budget.clone(),
            identity: *partition.identity(),
            cursor,
            fragments_emitted,
        }))
    }

    async fn advance_source_frontier(
        &mut self,
        _frontier: SourceFrontier,
        output: &mut dyn FormatEventSink,
    ) -> Result<(), StreamFormatError> {
        output
            .send(FormatEvent::SessionFrontier(SessionWatermark {
                through: EventTimeUtc::new(1)
                    .map_err(|_| StreamFormatError::decode(DecodeFailureCode::Schema))?,
                digest: ContentDigest::from_bytes([0x51; 32]),
            }))
            .await
    }

    async fn seal(
        &mut self,
        _seal: SourceSeal,
        _output: &mut dyn FormatEventSink,
    ) -> Result<FormatSealReceipt, StreamFormatError> {
        Ok(FormatSealReceipt {
            digest: ContentDigest::from_bytes([0x52; 32]),
            partition_count: self.partitions_sealed,
        })
    }
}

struct ScriptedDecoder {
    gate: Arc<ScriptGate>,
    budget: StreamingResourceBudget,
    identity: ImmutableObjectIdentity,
    /// Exact resume state, ending in the consumed-progress marker.
    cursor: Vec<u8>,
    /// Fragments decoded from this partition so far, cumulative across resumes.
    fragments_emitted: u64,
}

#[async_trait(?Send)]
impl StreamingPartitionDecoder for ScriptedDecoder {
    async fn next_batch(
        &mut self,
        budget: DecodeBatchBudget,
    ) -> Result<DecodeStep, StreamFormatError> {
        if self.fragments_emitted > 0 {
            // Parks while the previously issued output lease is outstanding; the
            // harness drops the batch and opens the gate to resume.
            while !self.gate.is_open() {
                let probe =
                    self.budget.acquire(1, 0).await.map_err(|_| {
                        StreamFormatError::decode(DecodeFailureCode::BudgetInvariant)
                    })?;
                drop(probe);
            }
            return Ok(DecodeStep::End(DecodeReceipt {
                partition: self.identity,
                fragment_count: self.fragments_emitted,
                final_state: self.resume_cursor().await?,
            }));
        }
        assert!(budget.max_fragments >= 1);
        let fragment = self.fragment().await?;
        self.fragments_emitted += 1;
        // Consume the record: the cursor handed back as `resume_after` now names
        // the position *after* this fragment.
        if let Some(marker) = self.cursor.last_mut() {
            *marker = CONSUMED_MARKER;
        }
        Ok(DecodeStep::Batch(DecodedFragmentBatch {
            fragments: vec![fragment],
            resume_after: self.resume_cursor().await?,
        }))
    }

    fn resume_state(&self) -> Result<DecoderResumeState, StreamFormatError> {
        let lease = self
            .budget
            .try_acquire(1, self.cursor.len())
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
        DecoderResumeState::new(Bytes::from(self.cursor.clone()), lease)
    }
}

impl ScriptedDecoder {
    async fn resume_cursor(&self) -> Result<DecoderResumeState, StreamFormatError> {
        let lease = self
            .budget
            .acquire(1, self.cursor.len())
            .await
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
        DecoderResumeState::new(Bytes::from(self.cursor.clone()), lease)
    }

    async fn fragment(&self) -> Result<StreamingSessionFragment, StreamFormatError> {
        let content = FRAGMENT_CONTENT.to_vec();
        let lease = self
            .budget
            .acquire(1, content.len())
            .await
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
        let lease = SessionFragmentLease::try_from(lease)
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
        Ok(StreamingSessionFragment {
            record_id: StableRecordId::from_bytes([0x61; 32]),
            session_key: StableSessionKey::from_bytes([0x62; 32]),
            source_position: SourcePosition::new(1),
            source_partition: self.identity,
            event_time: None,
            stable_tie_break: StableOrderKey::from_bytes([0x63; 32]),
            predecessors: SmallVec::new(),
            mutation: SessionMutationV1::ConversationTurn(ConversationTurnFragment {
                role: "user".to_owned(),
                content,
                turn_ordinal: 0,
                request_token_limits: None,
            }),
            provenance: UnitProvenance {
                source_partition: self.identity,
                source_position: SourcePosition::new(1),
                format_semantic_digest: FORMAT_DESCRIPTOR.semantic_digest,
            },
            lease,
        })
    }
}

fn harness_memory_limits() -> BudgetLimits {
    BudgetLimits {
        max_items: 16,
        max_bytes: 65_536,
    }
}

fn harness_disk_limits() -> BudgetLimits {
    BudgetLimits {
        max_items: 4,
        max_bytes: 65_536,
    }
}

fn harness_acquisition_budget() -> AcquisitionBudget {
    AcquisitionBudget::new(
        StreamingResourceBudget::new(harness_memory_limits()).expect("valid memory limits"),
        StreamingResourceBudget::new(harness_disk_limits()).expect("valid disk limits"),
    )
}

// ---------------------------------------------------------------------------
// Named primitive-contract tests
// ---------------------------------------------------------------------------

/// A parked source is not a sealed source, and a controlled stop wakes it
/// without minting an issue receipt.
#[tokio::test(flavor = "current_thread")]
async fn scripted_source_parks_until_released_and_stop_wakes_it() {
    let gate = Arc::new(ScriptGate::default());
    let factory = ScriptedSourceFactory { gate };
    let state = Rc::new(CountingState::default());
    let context = StreamingSourcePrepareContext {
        run: run_identity(),
        stream_semantic_digest: ContentDigest::from_bytes([0x71; 32]),
        clock: Rc::new(SimClock::new()),
        acquisition_budget: harness_acquisition_budget(),
        issue_reporter: reporter(&state),
    };
    let validated = factory
        .validate(&raw(serde_json::json!({ "partitions": 1 })))
        .expect("authored configuration validates");
    assert!(
        factory
            .validate(&raw(serde_json::json!({ "partitions": 1, "extra": true })))
            .is_err(),
        "unknown source configuration is refused before preparation"
    );
    let prepared = factory
        .prepare(validated, &context)
        .expect("source preparation succeeds");
    let (_control, stop) = streaming_stop_channel();
    let mut opened = prepared.open(stop).await.expect("source opens");

    let pending = opened.source.next_event();
    tokio::pin!(pending);
    assert!(
        futures::poll!(&mut pending).is_pending(),
        "a parked source is not a sealed source"
    );

    opened.control.stop();
    // `SourceEvent` carries opaque content authority and is not `Debug`, so the
    // failure path is matched rather than unwrapped.
    let error = match pending.await {
        Ok(_) => panic!("stop wakes the pending source"),
        Err(error) => error,
    };
    assert!(error.is_stopped());
    assert_eq!(
        state.accepted.get(),
        0,
        "a controlled stop mints no issue receipt"
    );
}

/// One leased batch, a parked second pull while the lease is held, resumption
/// after release, and exact-cursor restore.
///
/// Every adapter involved is test-local, so this proves the contract shape only:
/// the batch charge, the budget parking, and the checkpoint round trip. It does
/// not exercise production decoding, frontier translation, exhaustion
/// accounting, or seal counting.
#[tokio::test(flavor = "current_thread")]
async fn scripted_format_primitives_hold_under_budget_and_resume() {
    let gate = Arc::new(ScriptGate::default());
    // Exactly two items: one batch (its fragment plus its resume cursor)
    // saturates the output budget, so the decoder's next pull must park.
    let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
        max_items: 2,
        max_bytes: 4096,
    })
    .expect("valid fragment budget");
    let factory = ScriptedFormatFactory {
        gate: Arc::clone(&gate),
        fragment_budget: fragment_budget.clone(),
    };
    let state = Rc::new(CountingState::default());
    let context = StreamingFormatPrepareContext {
        run: run_identity(),
        stream_semantic_digest: ContentDigest::from_bytes([0x71; 32]),
        issue_reporter: reporter(&state),
        fragment_budget: fragment_budget.clone(),
        acquisition_budget: harness_acquisition_budget(),
    };
    let validated = factory
        .validate(
            &raw(serde_json::json!({ "fragments": 1 })),
            &SOURCE_DESCRIPTOR,
        )
        .expect("authored format configuration validates");
    assert!(
        factory
            .validate(
                &raw(serde_json::json!({ "fragments": 1, "extra": true })),
                &SOURCE_DESCRIPTOR,
            )
            .is_err(),
        "unknown format configuration is refused before preparation"
    );
    let mut format = factory
        .prepare(validated, &context)
        .expect("format preparation succeeds");

    let acquisition = harness_acquisition_budget();
    let partition = ScriptedPartitionContent
        .acquire(
            PartitionAccessRequest::Sequential { resume_offset: 0 },
            &acquisition,
        )
        .await
        .expect("scripted acquisition");
    let decode_budget = DecodeBatchBudget {
        max_fragments: 4,
        max_bytes: 4096,
    };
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
        DecodeStep::End(_) => panic!("a nonempty scripted partition yields a batch first"),
    };
    assert_eq!(batch.fragments.len(), 1);
    assert_eq!(
        batch.fragments[0].record_id,
        StableRecordId::from_bytes([0x61; 32])
    );
    let cursor_bytes = batch.resume_after.as_bytes().to_vec();
    assert!(
        batch.resume_after.charged_bytes() > 0,
        "a retained decoder cursor carries an exact nonzero byte charge"
    );
    assert!(
        fragment_budget.snapshot().used_items > 0,
        "an issued batch holds its exact output charge for as long as it lives"
    );

    // Backpressure: with the output lease outstanding the decoder parks.
    {
        let blocked = decoder.next_batch(decode_budget);
        tokio::pin!(blocked);
        assert!(
            futures::poll!(&mut blocked).is_pending(),
            "a decoder parks rather than exceeding the budget its output still holds"
        );
    }
    drop(batch);
    assert_eq!(
        fragment_budget.snapshot().used_items,
        0,
        "dropping a batch releases its exact output charge"
    );

    gate.open();
    let receipt = match decoder
        .next_batch(decode_budget)
        .await
        .expect("the decoder resumes once its output lease is released")
    {
        DecodeStep::End(receipt) => receipt,
        DecodeStep::Batch(_) => panic!("the scripted partition emits exactly one batch"),
    };
    assert_eq!(receipt.partition, partition_identity());
    assert_eq!(receipt.fragment_count, 1);
    // Release the exhaustion receipt's cursor charge before replaying: the
    // two-item output budget is shared with the resumed decoder.
    drop(receipt);

    // Resuming from the host-retained cursor restores it byte for byte.
    let replay = ScriptedPartitionContent
        .acquire(
            PartitionAccessRequest::Sequential { resume_offset: 0 },
            &acquisition,
        )
        .await
        .expect("replay acquisition");
    let lease = fragment_budget
        .acquire(1, cursor_bytes.len())
        .await
        .expect("cursor charge fits the harness budget");
    let checkpoint = DecoderCheckpoint {
        partition: partition_identity(),
        format_semantic_digest: FORMAT_DESCRIPTOR.semantic_digest,
        state: DecoderResumeState::new(Bytes::from(cursor_bytes.clone()), lease)
            .expect("exact cursor charge"),
    };
    let mut resumed = format
        .begin_partition(replay, Some(checkpoint))
        .await
        .expect("decoder resumes from a host-retained cursor");
    let restored = resumed
        .resume_state()
        .expect("a resumed decoder reports its cursor");
    assert_eq!(
        restored.as_bytes(),
        cursor_bytes.as_slice(),
        "resumption restores the exact retained cursor, byte for byte"
    );
    drop(restored);
    // `resume_after` is state *after* the emitted fragment, so a decoder resumed
    // from it must end the partition rather than replay the fragment. The
    // production Dynamo decoder advances its cursor past every record it emits
    // (`aiperf_workloads::streaming::formats::streaming_dynamo`), and this scripted
    // cursor encodes the same consumed progress.
    let resumed_end = match resumed
        .next_batch(decode_budget)
        .await
        .expect("resumed decoder pull succeeds")
    {
        DecodeStep::End(receipt) => receipt,
        DecodeStep::Batch(batch) => panic!(
            "resuming after the sole fragment must end the partition, not replay it; \
             got {} fragment(s)",
            batch.fragments.len()
        ),
    };
    assert_eq!(
        resumed_end.partition,
        partition_identity(),
        "the resumed decoder exhausts the same immutable partition"
    );
    assert_eq!(
        resumed_end.fragment_count, 1,
        "the exhaustion receipt counts the fragment already consumed, not a replay"
    );
    assert_eq!(
        resumed_end.final_state.as_bytes(),
        cursor_bytes.as_slice(),
        "ending after the consumed fragment preserves the exact retained cursor"
    );
    drop(resumed_end);

    assert_eq!(
        state.accepted.get(),
        0,
        "a conformant adapter mints no ordinary issue receipt"
    );
}

/// Only the paired host stop channel can produce a stopped outcome.
///
/// The crate-private constructor is unreachable from an adapter. The executing
/// proof of that is the `compile_fail` rustdoc on `StreamSourceError` in
/// `aiperf_workloads::streaming::failure`, which runs under
/// `cargo test -p aiperf-workloads --doc`; a `compile_fail`
/// block placed in an integration test would never be collected:
///
/// ```compile_fail
/// use aiperf_workloads::streaming::failure::StreamSourceError;
/// let _ = StreamSourceError::controlled_stop();
/// ```
#[test]
fn external_source_cannot_construct_stopped_error() {
    // Every publicly constructible source error is observably not a stop.
    for error in [
        StreamSourceError::source(SourceFailureCode::Discovery),
        StreamSourceError::source(SourceFailureCode::MutatedObject),
        StreamSourceError::acquisition(AcquisitionFailureCode::IdentityMismatch),
        StreamSourceError::ordering(OrderingFailureCode::LateData),
    ] {
        assert!(
            !error.is_stopped(),
            "no public constructor can forge a controlled stop"
        );
    }

    let (control, receiver) = streaming_stop_channel();
    assert!(!receiver.is_stopped());
    control.stop();
    assert!(receiver.is_stopped());
}
