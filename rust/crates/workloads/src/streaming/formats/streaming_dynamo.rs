// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict bounded decoder for `dynamo.request.trace.v1` request traces.
//!
//! One immutable JSONL object is one partition, read forward in bounded chunks
//! and resumable at an exact byte offset. Each line is validated by the same
//! `crate::graph::dynamo_trace::dynamo::schema` grammar the finite compiler uses, so the
//! two cannot drift on sink envelopes, marker lines, scalar coercions, or the
//! arbitrary-precision cache-block hash domain.
//!
//! This decoder emits *deferred* recorded-request descriptors: validated replay
//! geometry, recorded metric facts, and producer parent/child identity. It never
//! synthesizes content, never resolves a producer root, never infers closure at
//! object EOF, and never allocates the finite compiler's virtual hashes. Content
//! reconstruction happens downstream, after the session coordinator proves the
//! whole producer tree closed.
//!
//! Nothing proportional to the object, the partition inventory, or the session
//! population is ever resident: state is one carry buffer bounded by the
//! authored maximum record size plus a fixed-width cursor.

use std::cell::Cell;
use std::num::NonZeroUsize;
use std::rc::Rc;

use async_trait::async_trait;
use bytes::Bytes;
use serde::Deserialize;
use serde_json::value::RawValue;
use smallvec::SmallVec;

use crate::graph::dynamo_trace::dynamo::schema::{
    AgentContext, EventType, ReplayMetrics, RequestMetrics, TraceRecord, parse_record,
};
use crate::graph::dynamo_trace::{
    NormalizedReplayGeometry, normalize_replay_geometry, validate_request_counts,
    validate_session_id,
};

use crate::streaming::budget::{BudgetLimits, StreamingResourceBudget};
use crate::streaming::failure::{
    DecodeFailureCode, OrdinaryStreamingFailure, StreamFormatError, StreamSourceError,
};
use crate::streaming::format::{
    DecodeBatchBudget, DecodeReceipt, DecodeStep, DecodedFragmentBatch, DecoderCheckpoint,
    DecoderResumeState, FormatEvent, FormatEventSink, FormatProjection, FormatSealReceipt,
    FormatStateRetention, SessionWatermark, StreamingDatasetFormat, StreamingDatasetFormatFactory,
    StreamingFormatDescriptor, StreamingFormatPrepareContext, StreamingPartitionDecoder,
    ValidatedStreamingFormatConfig,
};
use crate::streaming::identity::{
    ContentDigest, ImmutableObjectIdentity, StableOrderKey, physical_record_id,
    stable_record_id_from_key, stable_session_key,
};
use crate::streaming::progress::StreamRunIdentity;
use crate::streaming::reliability::{
    OrdinaryStreamingIssue, StreamingInputDomainIdentity, StreamingIssueClass,
    StreamingIssueReporterHandle,
};
use crate::streaming::source::{
    AcquiredPartition, AcquiredPartitionAccess, AcquiredSequentialPartition, AcquisitionBudget,
    PartitionAccessKind, SourceFrontier, SourceSeal, StreamingSourceDescriptor,
};
use crate::streaming::unit::{
    AgentEventFragment, DeferredRecordedRequestFragment, DeferredReplayGeometry, EventTimeUtc,
    RecordedBlockHash, RecordedRequestFacts, SessionFragmentLease, SessionMutationV1,
    SourcePosition, StreamingSessionFragment, UnitProvenance,
};

/// Stable registry identifier for the strict streaming Dynamo decoder.
pub const STREAMING_DYNAMO_FORMAT_ID: &str = "streaming_dynamo_trace";
/// Exact record schema this decoder accepts.
pub const STREAMING_DYNAMO_INPUT_SCHEMA: &str = "dynamo.request.trace.v1";
/// Canonical event family of a forwarded recorded tool fact.
pub const STREAMING_DYNAMO_TOOL_EVENT_KIND: &str = "aiperf.dynamo.tool-event.v1";

/// Exact encoded width of the decoder's opaque resume cursor.
const CURSOR_BYTES: usize = 72;
/// Upper bound on cursors alive at once: one batch cursor, one receipt, one
/// probe, and one further slot.
const CURSORS_IN_FLIGHT: usize = 4;

/// Compile-time semantic identity of this decoder implementation.
///
/// Bumped whenever emitted fragment content changes. It is not the per-run bound
/// authority digest, which additionally binds the synthesis profile and the
/// first executable block size.
const STREAMING_DYNAMO_SEMANTIC_DIGEST: ContentDigest = ContentDigest::from_bytes([
    0xd7, 0x9a, 0x11, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
]);

/// Immutable registry metadata for the strict streaming Dynamo decoder.
pub static STREAMING_DYNAMO_DESCRIPTOR: StreamingFormatDescriptor = StreamingFormatDescriptor {
    id: STREAMING_DYNAMO_FORMAT_ID,
    description: "Strict streaming Dynamo/NVCF request-trace decoder",
    semantic_digest: STREAMING_DYNAMO_SEMANTIC_DIGEST,
    media_types: &["application/x-ndjson", "application/jsonl"],
    input_schemas: &[STREAMING_DYNAMO_INPUT_SCHEMA],
    required_access: PartitionAccessKind::Sequential,
    projection: FormatProjection::FullRecord,
    output_schema: "aiperf.stream.session-fragment.v1",
    has_event_time: true,
    has_stable_record_ids: true,
    // No cross-record, cross-session, or cross-partition map: every causal fact
    // travels inside its own fragment.
    retention: FormatStateRetention::BoundedMemory,
    supports_virtual_clock: true,
};

/// Immutable registry metadata for the replay-only Dynamo decoder.
///
/// Shadow replay uses a finite sealed source and `FiniteSeal` session closure,
/// so it does not require the source to carry event time. The descriptor is
/// otherwise identical to `STREAMING_DYNAMO_DESCRIPTOR`.
pub static STREAMING_DYNAMO_REPLAY_DESCRIPTOR: StreamingFormatDescriptor =
    StreamingFormatDescriptor {
        id: STREAMING_DYNAMO_FORMAT_ID,
        description: "Strict streaming Dynamo/NVCF request-trace decoder (shadow replay)",
        semantic_digest: STREAMING_DYNAMO_SEMANTIC_DIGEST,
        media_types: &["application/x-ndjson", "application/jsonl"],
        input_schemas: &[STREAMING_DYNAMO_INPUT_SCHEMA],
        required_access: PartitionAccessKind::Sequential,
        projection: FormatProjection::FullRecord,
        output_schema: "aiperf.stream.session-fragment.v1",
        has_event_time: false,
        has_stable_record_ids: false,
        retention: FormatStateRetention::BoundedMemory,
        supports_virtual_clock: true,
    };

/// Strictly authored Dynamo decoding policy, frozen before any partition.
///
/// Finite-only selection keys (`root_limit`, `max_context_length`, `max_osl`,
/// `idle_gap_cap_seconds`, `prompt_corpus`, `content_root_seed`) are refused by
/// `deny_unknown_fields`: they are whole-capture policies a bounded decoder
/// cannot honor, or profile inputs supplied through the prepared synthesis
/// profile rather than through format configuration.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamingDynamoFormatConfig {
    /// Refuse a line longer than this many bytes before any JSON allocation.
    pub max_record_bytes: usize,
    /// Bytes pulled from the sequential reader in one chunk.
    pub max_chunk_bytes: usize,
    /// Refuse a replay record declaring more complete blocks than this.
    pub max_block_hashes_per_record: usize,
    /// Refuse a bound block size above this many tokens.
    pub max_block_size: u32,
    /// Refuse a recorded `input_length` above this many tokens.
    pub max_input_length: u64,
    /// Forward recorded tool events as non-executable agent-event fragments.
    #[serde(default = "default_true")]
    pub emit_tool_events: bool,
}

const fn default_true() -> bool {
    true
}

/// Configuration proven bounded, paired with the frozen profile receipt.
#[derive(Debug)]
struct ValidatedDynamoConfig {
    config: StreamingDynamoFormatConfig,
    canonical_config_bytes: Vec<u8>,
    profile_digest: ContentDigest,
}

fn validate_bounds(config: &StreamingDynamoFormatConfig) -> Result<(), StreamFormatError> {
    let schema = || StreamFormatError::decode(DecodeFailureCode::Schema);
    if config.max_record_bytes == 0
        || config.max_chunk_bytes == 0
        || config.max_block_hashes_per_record == 0
        || config.max_block_size == 0
        || config.max_input_length == 0
    {
        return Err(schema());
    }
    // A chunk larger than the record bound cannot help and would over-retain.
    if config.max_chunk_bytes > config.max_record_bytes {
        return Err(schema());
    }
    Ok(())
}

fn canonical_config_bytes(config: &StreamingDynamoFormatConfig) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(41);
    bytes.extend_from_slice(&(config.max_record_bytes as u64).to_le_bytes());
    bytes.extend_from_slice(&(config.max_chunk_bytes as u64).to_le_bytes());
    bytes.extend_from_slice(&(config.max_block_hashes_per_record as u64).to_le_bytes());
    bytes.extend_from_slice(&config.max_block_size.to_le_bytes());
    bytes.extend_from_slice(&config.max_input_length.to_le_bytes());
    bytes.push(u8::from(config.emit_tool_events));
    bytes
}

fn digest_fields(domain: &[u8], fields: &[&[u8]]) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(domain.len() as u64).to_le_bytes());
    hasher.update(domain);
    for field in fields {
        hasher.update(&(field.len() as u64).to_le_bytes());
        hasher.update(field);
    }
    ContentDigest::from_bytes(*hasher.finalize().as_bytes())
}

/// Fold the frozen synthesis semantics, the bound block size, and the authored
/// decoder bounds into one digest that names this run's content authority.
fn bound_authority_digest(
    profile_digest: &ContentDigest,
    block_size: u32,
    canonical_config: &[u8],
) -> ContentDigest {
    digest_fields(
        b"aiperf.streaming.dynamo.authority.v1",
        &[
            profile_digest.as_bytes(),
            &block_size.to_le_bytes(),
            canonical_config,
        ],
    )
}

/// Whether this run's content-synthesis authority has been bound yet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AuthorityTag {
    /// No executable replay record has been decoded.
    Unbound,
    /// One block size and one authority digest are frozen for the run.
    Bound,
}

/// Frozen content-synthesis authority carried by the format and every cursor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AuthorityState {
    tag: AuthorityTag,
    /// Bound block size in tokens; zero while unbound.
    block_size: u32,
    /// Bound authority digest; all-zero while unbound.
    digest: ContentDigest,
}

impl AuthorityState {
    const fn unbound() -> Self {
        Self {
            tag: AuthorityTag::Unbound,
            block_size: 0,
            digest: ContentDigest::from_bytes([0; 32]),
        }
    }
}

/// Registry entry for the strict streaming Dynamo decoder.
///
/// The factory carries the frozen synthesis-profile receipt because this
/// decoder must verify and checkpoint the bound authority digest. It never
/// synthesizes content: expansion belongs to the deferred-reconstruction owner
/// downstream of producer-tree closure.
#[derive(Clone, Copy, Debug)]
pub struct StreamingDynamoFormatFactory {
    profile_digest: ContentDigest,
    /// Replay mode never synthesizes content, so it carries no profile receipt.
    replay_mode: bool,
}

impl StreamingDynamoFormatFactory {
    /// Bind one host-prepared immutable synthesis-profile receipt.
    ///
    /// The digest must cover every semantic that changes reconstructed content:
    /// tokenizer artifact and revision, corpus identity and implementation
    /// version, content root seed, block-sampling algorithm, hash scope, and the
    /// tail/seed rule version.
    #[must_use]
    pub const fn new(profile_digest: ContentDigest) -> Self {
        Self {
            profile_digest,
            replay_mode: false,
        }
    }

    /// Construct the factory for shadow replay of recorded Dynamo traces.
    ///
    /// Replay dispatches the recorded requests verbatim and never reconstructs
    /// content, so there is no synthesis profile to bind and no profile
    /// authority to demand. The bound authority digest still folds the block
    /// size and the authored decoder bounds, over an all-zero profile field, so
    /// block-size drift and configuration drift stay terminal exactly as they
    /// are under a synthesizing run.
    #[must_use]
    pub const fn for_replay() -> Self {
        Self {
            profile_digest: ContentDigest::from_bytes([0; 32]),
            replay_mode: true,
        }
    }
}

impl StreamingDatasetFormatFactory for StreamingDynamoFormatFactory {
    fn descriptor(&self) -> &'static StreamingFormatDescriptor {
        if self.replay_mode {
            &STREAMING_DYNAMO_REPLAY_DESCRIPTOR
        } else {
            &STREAMING_DYNAMO_DESCRIPTOR
        }
    }

    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingFormatConfig>,
        context: &StreamingFormatPrepareContext,
    ) -> Result<Box<dyn StreamingDatasetFormat>, StreamFormatError> {
        let config: Box<ValidatedDynamoConfig> = config
            .into_any()
            .downcast()
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::Schema))?;
        // Sized from authored bounds, never from any input.
        let cursor_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: CURSORS_IN_FLIGHT,
            max_bytes: CURSOR_BYTES * CURSORS_IN_FLIGHT,
        })
        .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
        Ok(Box::new(StreamingDynamoFormat {
            run: context.run,
            stream_identity: context.stream_semantic_digest,
            reporter: context.issue_reporter.clone(),
            fragment_budget: context.fragment_budget.clone(),
            cursor_budget,
            config: Rc::new(*config),
            authority: Rc::new(Cell::new(AuthorityState::unbound())),
            latest_event_time: Rc::new(Cell::new(None)),
            last_partition: None,
            partitions_begun: 0,
        }))
    }

    fn validate(
        &self,
        authored: &RawValue,
        source: &StreamingSourceDescriptor,
    ) -> Result<Box<dyn ValidatedStreamingFormatConfig>, StreamFormatError> {
        if !source
            .access
            .contains(&STREAMING_DYNAMO_DESCRIPTOR.required_access)
        {
            return Err(StreamFormatError::decode(DecodeFailureCode::Schema));
        }
        if !self.replay_mode && self.profile_digest == ContentDigest::from_bytes([0; 32]) {
            return Err(StreamFormatError::decode(
                DecodeFailureCode::SynthesisProfileUnavailable,
            ));
        }
        let config: StreamingDynamoFormatConfig = serde_json::from_str(authored.get())
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::Schema))?;
        validate_bounds(&config)?;
        Ok(Box::new(ValidatedDynamoConfig {
            canonical_config_bytes: canonical_config_bytes(&config),
            profile_digest: self.profile_digest,
            config,
        }))
    }
}

#[linkme::distributed_slice(crate::streaming::declaration::STREAMING_FORMAT_REGISTRATIONS)]
static STREAMING_DYNAMO_REPLAY_DECLARATION:
    crate::streaming::declaration::StreamingFormatRegistration =
    crate::streaming::declaration::StreamingFormatRegistration {
        bundle_type_id: crate::streaming::declaration::builtin_streaming_formats_bundle_type_id,
        origin: crate::streaming::declaration::DeclarationOrigin {
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: stringify!(StreamingDynamoFormatFactory::for_replay),
        },
        id: STREAMING_DYNAMO_FORMAT_ID,
        factory: || {
            ::std::sync::Arc::new(StreamingDynamoFormatFactory::for_replay())
                as ::std::sync::Arc<dyn crate::streaming::format::StreamingDatasetFormatFactory>
        },
    };

/// Exact decoder-private position inside one immutable JSONL object.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DynamoCursor {
    /// Byte offset of the first unconsumed byte, always a line boundary.
    byte_offset: u64,
    /// Lines consumed, including markers and quarantined records.
    line_ordinal: u64,
    /// Fragments emitted from this partition.
    fragments_emitted: u64,
    /// Records quarantined in this partition.
    quarantined: u64,
    /// Content-synthesis authority as of exactly this offset.
    authority: AuthorityState,
}

impl DynamoCursor {
    const fn fresh(authority: AuthorityState) -> Self {
        Self {
            byte_offset: 0,
            line_ordinal: 0,
            fragments_emitted: 0,
            quarantined: 0,
            authority,
        }
    }

    // 8 + 8 + 8 + 8 + 1 tag + 3 reserved + 4 block_size + 32 digest = 72
    fn encode(self) -> [u8; CURSOR_BYTES] {
        let mut buffer = [0_u8; CURSOR_BYTES];
        buffer[0..8].copy_from_slice(&self.byte_offset.to_le_bytes());
        buffer[8..16].copy_from_slice(&self.line_ordinal.to_le_bytes());
        buffer[16..24].copy_from_slice(&self.fragments_emitted.to_le_bytes());
        buffer[24..32].copy_from_slice(&self.quarantined.to_le_bytes());
        buffer[32] = match self.authority.tag {
            AuthorityTag::Unbound => 0,
            AuthorityTag::Bound => 1,
        };
        buffer[36..40].copy_from_slice(&self.authority.block_size.to_le_bytes());
        buffer[40..72].copy_from_slice(self.authority.digest.as_bytes());
        buffer
    }

    fn decode(bytes: &[u8]) -> Result<Self, StreamFormatError> {
        let invalid = || StreamFormatError::decode(DecodeFailureCode::InvalidCursor);
        // Reserved padding is asserted zero so an unset field cannot be
        // smuggled through a checkpoint.
        if bytes.len() != CURSOR_BYTES || bytes[33..36] != [0, 0, 0] {
            return Err(invalid());
        }
        let tag = match bytes[32] {
            0 => AuthorityTag::Unbound,
            1 => AuthorityTag::Bound,
            _ => return Err(invalid()),
        };
        let block_size = read_u32(&bytes[36..40]).ok_or_else(invalid)?;
        // Unbound must be exactly zero-valued; bound must be positive.
        if (tag == AuthorityTag::Unbound) != (block_size == 0) {
            return Err(invalid());
        }
        let mut digest = [0_u8; 32];
        digest.copy_from_slice(&bytes[40..72]);
        Ok(Self {
            byte_offset: read_u64(&bytes[0..8]).ok_or_else(invalid)?,
            line_ordinal: read_u64(&bytes[8..16]).ok_or_else(invalid)?,
            fragments_emitted: read_u64(&bytes[16..24]).ok_or_else(invalid)?,
            quarantined: read_u64(&bytes[24..32]).ok_or_else(invalid)?,
            authority: AuthorityState {
                tag,
                block_size,
                digest: ContentDigest::from_bytes(digest),
            },
        })
    }
}

fn read_u64(bytes: &[u8]) -> Option<u64> {
    bytes.try_into().ok().map(u64::from_le_bytes)
}

fn read_u32(bytes: &[u8]) -> Option<u32> {
    bytes.try_into().ok().map(u32::from_le_bytes)
}

/// Run-scoped strict Dynamo format owner and checkpoint participant.
struct StreamingDynamoFormat {
    run: StreamRunIdentity,
    stream_identity: ContentDigest,
    reporter: StreamingIssueReporterHandle,
    fragment_budget: StreamingResourceBudget,
    cursor_budget: StreamingResourceBudget,
    config: Rc<ValidatedDynamoConfig>,
    /// Unbound until the first executable replay record; drift after that is terminal.
    authority: Rc<Cell<AuthorityState>>,
    /// Greatest recorded event time any decoder of this run has emitted.
    latest_event_time: Rc<Cell<Option<EventTimeUtc>>>,
    last_partition: Option<ImmutableObjectIdentity>,
    partitions_begun: u64,
}

impl StreamingDynamoFormat {
    fn completeness_digest(&self, through: EventTimeUtc) -> ContentDigest {
        digest_fields(
            b"aiperf.streaming.dynamo.frontier.v1",
            &[
                STREAMING_DYNAMO_SEMANTIC_DIGEST.as_bytes(),
                self.authority.get().digest.as_bytes(),
                &through.get().to_le_bytes(),
            ],
        )
    }

    fn seal_digest(&self) -> ContentDigest {
        digest_fields(
            b"aiperf.streaming.dynamo.seal.v1",
            &[
                STREAMING_DYNAMO_SEMANTIC_DIGEST.as_bytes(),
                self.authority.get().digest.as_bytes(),
                &self.partitions_begun.to_le_bytes(),
            ],
        )
    }

    /// Refuse a restored cursor that contradicts the run's frozen authority.
    ///
    /// A resumed bound cursor with a different block size or digest is drift,
    /// not a fresh binding.
    fn reconcile_restored_authority(&self, cursor: &DynamoCursor) -> Result<(), StreamFormatError> {
        let current = self.authority.get();
        match (current.tag, cursor.authority.tag) {
            (AuthorityTag::Unbound, AuthorityTag::Unbound) => Ok(()),
            (AuthorityTag::Unbound, AuthorityTag::Bound) => {
                self.authority.set(cursor.authority);
                Ok(())
            }
            (AuthorityTag::Bound, AuthorityTag::Unbound) => Err(StreamFormatError::decode(
                DecodeFailureCode::SynthesisAuthorityMismatch,
            )),
            (AuthorityTag::Bound, AuthorityTag::Bound) => {
                if current == cursor.authority {
                    Ok(())
                } else {
                    Err(StreamFormatError::decode(
                        DecodeFailureCode::SynthesisAuthorityMismatch,
                    ))
                }
            }
        }
    }
}

#[async_trait(?Send)]
impl StreamingDatasetFormat for StreamingDynamoFormat {
    fn descriptor(&self) -> &'static StreamingFormatDescriptor {
        // The format instance carries no mode flag, so it reports the replay
        // descriptor for either mode. Both descriptors agree on the semantic
        // digest and required access.
        &STREAMING_DYNAMO_REPLAY_DESCRIPTOR
    }

    async fn begin_partition(
        &mut self,
        partition: AcquiredPartition,
        resume: Option<DecoderCheckpoint>,
    ) -> Result<Box<dyn StreamingPartitionDecoder>, StreamFormatError> {
        let identity = *partition.identity();
        let position = partition.position();
        let AcquiredPartitionAccess::Sequential(access) = partition.into_access() else {
            return Err(StreamFormatError::decode(DecodeFailureCode::Schema));
        };

        let cursor = match resume {
            Some(checkpoint) => {
                if checkpoint.partition != identity
                    || checkpoint.format_semantic_digest != STREAMING_DYNAMO_SEMANTIC_DIGEST
                {
                    return Err(StreamFormatError::decode(DecodeFailureCode::InvalidCursor));
                }
                let cursor = DynamoCursor::decode(checkpoint.state.as_bytes())?;
                self.reconcile_restored_authority(&cursor)?;
                cursor
            }
            None => DynamoCursor::fresh(self.authority.get()),
        };

        if self.last_partition != Some(identity) {
            self.last_partition = Some(identity);
            self.partitions_begun = self.partitions_begun.saturating_add(1);
        }

        // Chunk capacity is transient: one chunk is copied into the carry buffer
        // and released before the next pull, so this budget is a bound on a
        // single in-flight read rather than on retained decoder state. The
        // sequential access shape never touches a local snapshot, so the disk
        // budget is a one-byte floor that no acquisition ever draws from.
        let acquisition_budget = AcquisitionBudget::new(
            StreamingResourceBudget::new(BudgetLimits {
                max_items: 1,
                max_bytes: self.config.config.max_chunk_bytes,
            })
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?,
            StreamingResourceBudget::new(BudgetLimits {
                max_items: 1,
                max_bytes: 1,
            })
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?,
        );

        Ok(Box::new(DynamoPartitionDecoder {
            access,
            acquisition_budget,
            identity,
            position,
            carry: Vec::new(),
            carry_offset: 0,
            carry_scanned: 0,
            cursor,
            config: Rc::clone(&self.config),
            fragment_budget: self.fragment_budget.clone(),
            cursor_budget: self.cursor_budget.clone(),
            input_domain: StreamingInputDomainIdentity::new(self.stream_identity, identity),
            stream_identity: self.stream_identity,
            run: self.run,
            reporter: self.reporter.clone(),
            authority: Rc::clone(&self.authority),
            latest_event_time: Rc::clone(&self.latest_event_time),
        }))
    }

    async fn advance_source_frontier(
        &mut self,
        _frontier: SourceFrontier,
        output: &mut dyn FormatEventSink,
    ) -> Result<(), StreamFormatError> {
        // A source frontier proves discovery completeness over partition
        // positions. Event-time completeness is asserted only through the
        // greatest recorded time this format has actually emitted.
        let Some(through) = self.latest_event_time.get() else {
            return Ok(());
        };
        output
            .send(FormatEvent::SessionFrontier(SessionWatermark {
                through,
                digest: self.completeness_digest(through),
            }))
            .await
    }

    async fn seal(
        &mut self,
        _seal: SourceSeal,
        output: &mut dyn FormatEventSink,
    ) -> Result<FormatSealReceipt, StreamFormatError> {
        if let Some(through) = self.latest_event_time.get() {
            output
                .send(FormatEvent::SessionFrontier(SessionWatermark {
                    through,
                    digest: self.completeness_digest(through),
                }))
                .await?;
        }
        // A seal proves the source inventory exhausted. It is not a producer-tree
        // closure proof: the session coordinator owns that.
        Ok(FormatSealReceipt {
            digest: self.seal_digest(),
            partition_count: self.partitions_begun,
        })
    }
}

/// One complete newline-delimited record and the bytes it consumed.
///
/// Only the framing unit tests materialize the record bytes; the production
/// path hands out a [`LineBounds`] span instead, so no per-record copy is made.
#[cfg(test)]
struct PartitionLine {
    bytes: Vec<u8>,
    consumed: u64,
}

/// Byte span of one complete record inside the decoder's carry buffer.
///
/// `end` is exclusive and includes the terminating newline when one was found;
/// a trailing record with no terminator ends at the buffer length.
#[derive(Clone, Copy)]
struct LineBounds {
    start: usize,
    end: usize,
    consumed: u64,
}

/// Disposition of one decoded line.
enum LineOutcome {
    /// One canonical fragment was appended, charged this many retained bytes.
    Emitted(usize),
    /// One faulty record was excluded and reported.
    Quarantined,
    /// A blank line, a marker line, or a suppressed tool record.
    Skipped,
}

/// One framed line's parse result, owned so no borrow of the carry buffer
/// outlives the parse.
///
/// The record variant holds a fully parsed [`TraceRecord`] by value on purpose:
/// boxing it would put one heap allocation back on the per-record path this
/// decoder exists to keep allocation-free. The value is a short-lived stack
/// temporary, never a retained structure.
#[allow(clippy::large_enum_variant)]
enum ParsedLine {
    /// A complete record, already validated by the shared grammar.
    Record(TraceRecord),
    /// The line failed syntax or schema validation.
    Quarantined(DecodeFailureCode),
    /// A blank line, a marker line, or an unparsable non-record.
    Skipped,
}

/// Bounded strict line decoder for one immutable JSONL object.
///
/// The acquired partition is assumed to already start at the restored cursor's
/// byte offset: the host acquires with `PartitionAccessRequest::Sequential`
/// carrying that offset. The decoder never seeks and never re-reads consumed
/// bytes.
struct DynamoPartitionDecoder {
    access: AcquiredSequentialPartition,
    acquisition_budget: AcquisitionBudget,
    identity: ImmutableObjectIdentity,
    position: SourcePosition,
    /// Bytes of an incomplete trailing line, never a whole-object buffer.
    ///
    /// Complete lines stay in place until the consumed prefix is compacted, so
    /// this holds at most the pending tail plus the bytes of one pulled chunk.
    carry: Vec<u8>,
    /// Offset into `carry` of the first byte not yet handed out as a line.
    ///
    /// Lines are consumed by advancing this offset; the buffer is compacted
    /// once per pulled chunk rather than once per line, so a chunk holding K
    /// lines copies each line once instead of memmoving the whole remaining
    /// buffer K times.
    carry_offset: usize,
    /// Offset into `carry` at which the next delimiter search resumes.
    ///
    /// A record larger than one chunk arrives over many pulls. Searching from
    /// `carry_offset` on every pull would rescan the whole pending prefix each
    /// time — quadratic in the record length. The bytes before this offset are
    /// already known delimiter-free, so the search starts here instead. Always
    /// `carry_offset <= carry_scanned <= carry.len()`; compaction shifts both.
    carry_scanned: usize,
    cursor: DynamoCursor,
    config: Rc<ValidatedDynamoConfig>,
    fragment_budget: StreamingResourceBudget,
    cursor_budget: StreamingResourceBudget,
    input_domain: StreamingInputDomainIdentity,
    stream_identity: ContentDigest,
    run: StreamRunIdentity,
    reporter: StreamingIssueReporterHandle,
    authority: Rc<Cell<AuthorityState>>,
    latest_event_time: Rc<Cell<Option<EventTimeUtc>>>,
}

#[async_trait(?Send)]
impl StreamingPartitionDecoder for DynamoPartitionDecoder {
    async fn next_batch(
        &mut self,
        budget: DecodeBatchBudget,
    ) -> Result<DecodeStep, StreamFormatError> {
        let mut fragments = Vec::new();
        let mut retained_bytes = 0_usize;
        loop {
            if fragments.len() >= budget.max_fragments || retained_bytes >= budget.max_bytes {
                break;
            }
            // Capacity for one record is reserved *before* any source byte is
            // consumed, so a decoder parked on a saturated output budget can be
            // cancelled without losing a line. The reservation is the authored
            // record bound and is shrunk to the fragment's real retained size.
            let permit = self
                .fragment_budget
                .acquire(1, self.config.config.max_record_bytes)
                .await
                .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
            let Some(bounds) = self.next_line_bounds().await? else {
                drop(permit);
                break;
            };
            let outcome = self.decode_line(bounds, permit, &mut fragments).await?;
            match outcome {
                LineOutcome::Emitted(charged) => {
                    retained_bytes = retained_bytes.saturating_add(charged);
                    self.cursor.fragments_emitted += 1;
                }
                LineOutcome::Quarantined => self.cursor.quarantined += 1,
                // A marker line is not a fault and mints no receipt.
                LineOutcome::Skipped => {}
            }
            // Advance only across the exact proven line boundary.
            self.cursor.byte_offset += bounds.consumed;
            self.cursor.line_ordinal += 1;
        }
        if fragments.is_empty() {
            return Ok(DecodeStep::End(DecodeReceipt {
                partition: self.identity,
                fragment_count: self.cursor.fragments_emitted,
                final_state: self.resume_state()?,
            }));
        }
        Ok(DecodeStep::Batch(DecodedFragmentBatch {
            resume_after: self.resume_state()?,
            fragments,
        }))
    }

    fn resume_state(&self) -> Result<DecoderResumeState, StreamFormatError> {
        let encoded = self.cursor.encode();
        let lease = self
            .cursor_budget
            .try_acquire(1, encoded.len())
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
        DecoderResumeState::new(Bytes::copy_from_slice(&encoded), lease)
    }
}

impl DynamoPartitionDecoder {
    /// Return the byte span of the next complete line, pulling bounded chunks
    /// as needed.
    ///
    /// Raw bytes are preserved until a full line exists: a UTF-8 code point may
    /// span file or network chunks, so `carry` is `Vec<u8>` and is never
    /// interpreted as text before the newline is found. A trailing line without
    /// a terminating newline at EOF is a complete record.
    ///
    /// The span is handed out rather than a copy: the caller parses the record
    /// directly out of `carry`, so a record is copied zero times instead of
    /// once per record. Nothing may pull another chunk between the return and
    /// the parse, because a pull compacts the buffer and invalidates the span.
    async fn next_line_bounds(&mut self) -> Result<Option<LineBounds>, StreamFormatError> {
        loop {
            let pending_len = self.carry.len() - self.carry_offset;
            // Resume from where the last pull stopped scanning: the bytes before
            // it are already known delimiter-free, so a record spanning K chunks
            // is examined once instead of K times.
            let search_from = self.carry_scanned.max(self.carry_offset);
            if let Some(index) = self.carry[search_from..]
                .iter()
                .position(|byte| *byte == b'\n')
            {
                let end = search_from + index;
                let consumed = (end + 1 - self.carry_offset) as u64;
                let bounds = LineBounds {
                    start: self.carry_offset,
                    end: end + 1,
                    consumed,
                };
                self.carry_offset = end + 1;
                self.carry_scanned = end + 1;
                return Ok(Some(bounds));
            }
            // No delimiter in the pending bytes; every one of them stays scanned.
            self.carry_scanned = self.carry.len();
            if pending_len > self.config.config.max_record_bytes {
                // Refusal precedes any serde_json allocation.
                return Err(StreamFormatError::decode(
                    DecodeFailureCode::OversizedRecord,
                ));
            }
            let max = NonZeroUsize::new(self.config.config.max_chunk_bytes).ok_or(
                StreamFormatError::decode(DecodeFailureCode::BudgetInvariant),
            )?;
            match self.access.next_chunk(max, &self.acquisition_budget).await {
                Ok(Some(chunk)) => {
                    self.compact_carry();
                    self.carry.extend_from_slice(chunk.as_bytes());
                }
                Ok(None) if pending_len == 0 => return Ok(None),
                Ok(None) => {
                    let bounds = LineBounds {
                        start: self.carry_offset,
                        end: self.carry.len(),
                        consumed: pending_len as u64,
                    };
                    self.carry_offset = self.carry.len();
                    return Ok(Some(bounds));
                }
                Err(error) => return Err(map_source_error(error)),
            }
        }
    }

    /// Materialize the next complete line for the framing unit tests.
    ///
    /// Production hands out a [`LineBounds`] span and parses in place; only the
    /// tests need the owned bytes, so this wrapper keeps the same framing logic
    /// under test without putting a per-record copy back on the hot path.
    #[cfg(test)]
    async fn next_line(&mut self) -> Result<Option<PartitionLine>, StreamFormatError> {
        let Some(bounds) = self.next_line_bounds().await? else {
            return Ok(None);
        };
        Ok(Some(PartitionLine {
            bytes: self.carry[bounds.start..bounds.end].to_vec(),
            consumed: bounds.consumed,
        }))
    }

    /// Drop the already-consumed prefix of the carry buffer.
    ///
    /// Called once per pulled chunk, never once per line: the bytes of a line
    /// handed out since the previous compaction are dropped here in one move
    /// instead of shifting the whole remainder for every line.
    fn compact_carry(&mut self) {
        if self.carry_offset == 0 {
            return;
        }
        self.carry.drain(..self.carry_offset);
        // The scan frontier moves with the bytes it indexed.
        self.carry_scanned = self.carry_scanned.saturating_sub(self.carry_offset);
        self.carry_offset = 0;
    }

    async fn decode_line(
        &mut self,
        bounds: LineBounds,
        permit: crate::streaming::budget::BudgetLease,
        fragments: &mut Vec<StreamingSessionFragment>,
    ) -> Result<LineOutcome, StreamFormatError> {
        let record = match self.parse_line(bounds)? {
            ParsedLine::Skipped => return Ok(LineOutcome::Skipped),
            ParsedLine::Quarantined(code) => {
                self.quarantine_line(code).await;
                return Ok(LineOutcome::Quarantined);
            }
            ParsedLine::Record(record) => record,
        };
        let fragment = match record.event_type {
            EventType::RequestEnd => self.decode_request_end(&record, permit).await?,
            _ if self.config.config.emit_tool_events => {
                self.decode_tool_event(&record, permit).await?
            }
            _ => return Ok(LineOutcome::Skipped),
        };
        let Some(fragment) = fragment else {
            return Ok(LineOutcome::Quarantined);
        };
        // The fragment is appended by move: no per-record heap box stands
        // between the decoder and the batch it is returned in.
        let charged = fragment.lease.charged_bytes();
        fragments.push(fragment);
        Ok(LineOutcome::Emitted(charged))
    }

    /// Parse one framed line directly out of the carry buffer.
    ///
    /// The returned record owns every field, so the immutable borrow of `carry`
    /// ends when this returns and the caller can take `&mut self` to emit or
    /// quarantine. Parsing in place is what keeps a record from being copied
    /// into a per-record `Vec<u8>` before it is read.
    fn parse_line(&self, bounds: LineBounds) -> Result<ParsedLine, StreamFormatError> {
        let trimmed = trim_ascii_line(&self.carry[bounds.start..bounds.end]);
        if trimmed.is_empty() {
            return Ok(ParsedLine::Skipped);
        }
        if trimmed.len() > self.config.config.max_record_bytes {
            return Err(StreamFormatError::decode(
                DecodeFailureCode::OversizedRecord,
            ));
        }
        let Ok(text) = std::str::from_utf8(trimmed) else {
            return Ok(ParsedLine::Quarantined(DecodeFailureCode::Syntax));
        };
        let Ok(raw) = serde_json::from_str::<&RawValue>(text) else {
            return Ok(ParsedLine::Quarantined(DecodeFailureCode::Syntax));
        };
        // The shared grammar: envelope unwrapping, marker detection, exact
        // schema, closed event/status vocabularies, arbitrary-precision hashes.
        match parse_record(raw, self.cursor.line_ordinal as usize) {
            // A marker line is not a record and not a fault.
            Ok(None) => Ok(ParsedLine::Skipped),
            Ok(Some(record)) => Ok(ParsedLine::Record(record)),
            Err(_) => Ok(ParsedLine::Quarantined(DecodeFailureCode::Schema)),
        }
    }

    async fn decode_request_end(
        &mut self,
        record: &TraceRecord,
        permit: crate::streaming::budget::BudgetLease,
    ) -> Result<Option<StreamingSessionFragment>, StreamFormatError> {
        let Some(request) = record.request.as_ref() else {
            self.quarantine_line(DecodeFailureCode::MissingReplayMetadata)
                .await;
            return Ok(None);
        };
        // Session identity: use agent_context when present; for replay-only
        // records without a producer tree (no agent_context field), synthesize
        // a per-request anonymous session keyed by request_id. Content
        // reconstruction from block hashes is a downstream concern; the decoder
        // does not need to quarantine records that lack a producer tree.
        let synthetic_context;
        let context: &AgentContext = match record.context.as_ref() {
            Some(ctx) => {
                if validate_session_id(&ctx.session_id).is_err() {
                    self.quarantine_line(DecodeFailureCode::Schema).await;
                    return Ok(None);
                }
                ctx
            }
            None => {
                if validate_session_id(&request.request_id).is_err() {
                    self.quarantine_line(DecodeFailureCode::Schema).await;
                    return Ok(None);
                }
                synthetic_context = AgentContext {
                    session_id: request.request_id.clone(),
                    parent_session_id: None,
                    parent_trajectory_id: None,
                };
                &synthetic_context
            }
        };
        if validate_request_counts(request, &context.session_id).is_err() {
            self.quarantine_line(DecodeFailureCode::Schema).await;
            return Ok(None);
        }
        // Generation one refuses the finite virtual-hash fallback outright: its
        // inputs are whole-capture facts a bounded decoder cannot reproduce, and
        // a best-effort version would mint different hashes after a restart.
        let Some(replay) = request.replay.as_ref() else {
            self.quarantine_line(DecodeFailureCode::MissingReplayMetadata)
                .await;
            return Ok(None);
        };

        // Authority binding precedes every checked bound and every allocation,
        // so a drifted record can never be masked by an unrelated quarantine.
        let block_size = self.bind_or_verify_block_size(replay).await?;

        if replay.hashes.len() > self.config.config.max_block_hashes_per_record {
            self.quarantine_line(DecodeFailureCode::OversizedRecord)
                .await;
            return Ok(None);
        }
        let Ok(input_length) = usize::try_from(replay.input_length) else {
            self.quarantine_line(DecodeFailureCode::InvalidReplayGeometry)
                .await;
            return Ok(None);
        };
        if input_length as u64 > self.config.config.max_input_length {
            self.quarantine_line(DecodeFailureCode::OversizedRecord)
                .await;
            return Ok(None);
        }
        let Ok(geometry) = normalize_replay_geometry(input_length, block_size, &replay.hashes)
        else {
            self.quarantine_line(DecodeFailureCode::InvalidReplayGeometry)
                .await;
            return Ok(None);
        };
        self.emit_deferred_request(record, context, request, geometry, block_size, permit)
            .map(Some)
    }

    async fn decode_tool_event(
        &mut self,
        record: &TraceRecord,
        permit: crate::streaming::budget::BudgetLease,
    ) -> Result<Option<StreamingSessionFragment>, StreamFormatError> {
        let (Some(context), Some(tool)) = (record.context.as_ref(), record.tool.as_ref()) else {
            self.quarantine_line(DecodeFailureCode::Schema).await;
            return Ok(None);
        };
        if validate_session_id(&context.session_id).is_err() {
            self.quarantine_line(DecodeFailureCode::Schema).await;
            return Ok(None);
        }
        let kind = event_type_tag(record.event_type);
        // Serialized straight from borrowed fields: the intermediate
        // `serde_json::Value` tree this replaces allocated a map node and a
        // owned string per key on every forwarded tool fact.
        let Ok(payload) = serde_json::to_vec(&ToolEventPayload {
            event_type: kind,
            status: tool.status.as_deref(),
            tool_call_id: &tool.tool_call_id,
        }) else {
            self.quarantine_line(DecodeFailureCode::Schema).await;
            return Ok(None);
        };
        // Sized exactly so the key is built with one allocation instead of a
        // growth-reallocation chain on a per-record path.
        let mut producer_key = Vec::with_capacity(
            context.session_id.len() + tool.tool_call_id.len() + kind.len() + 3 + 8,
        );
        producer_key.extend_from_slice(context.session_id.as_bytes());
        producer_key.push(0);
        producer_key.extend_from_slice(tool.tool_call_id.as_bytes());
        producer_key.push(0);
        producer_key.extend_from_slice(kind.as_bytes());
        producer_key.push(0);
        producer_key.extend_from_slice(&record.event_time_ms.to_le_bytes());

        let mutation = SessionMutationV1::AgentEvent(AgentEventFragment {
            event_kind: STREAMING_DYNAMO_TOOL_EVENT_KIND.to_owned(),
            payload,
            // The line ordinal is the only stable ordinal a bounded decoder can
            // prove; per-session ordering is the coordinator's whole-session fact.
            event_ordinal: self.cursor.line_ordinal,
        });
        let retained = agent_event_retained_bytes(&mutation);
        self.finish_fragment(
            record,
            &producer_key,
            &context.session_id,
            mutation,
            retained,
            permit,
        )
        .map(Some)
    }

    /// Bind the first executable positive block size, or refuse later drift.
    async fn bind_or_verify_block_size(
        &mut self,
        replay: &ReplayMetrics,
    ) -> Result<usize, StreamFormatError> {
        let Ok(block_size) = u32::try_from(replay.block_size) else {
            return Err(self.report_authority_drift().await);
        };
        // Positivity is already guaranteed by the shared grammar; re-checking at
        // the boundary keeps the invariant enforced here independently of the
        // grammar's guarantees.
        if block_size == 0 || block_size > self.config.config.max_block_size {
            return Err(self.report_authority_drift().await);
        }
        let current = self.cursor.authority;
        match current.tag {
            AuthorityTag::Bound if current.block_size != block_size => {
                Err(self.report_authority_drift().await)
            }
            AuthorityTag::Bound => Ok(replay.block_size),
            AuthorityTag::Unbound => {
                let bound = AuthorityState {
                    tag: AuthorityTag::Bound,
                    block_size,
                    digest: bound_authority_digest(
                        &self.config.profile_digest,
                        block_size,
                        &self.config.canonical_config_bytes,
                    ),
                };
                self.cursor.authority = bound;
                self.authority.set(bound);
                Ok(replay.block_size)
            }
        }
    }

    /// Report a frozen-semantic drift without membership loss, and return the error.
    ///
    /// Never record scope: drift invalidates the run's frozen semantics, and
    /// quarantining it would silently admit a mixed-semantic stream. Partition
    /// scope is unavailable — `reliability.rs` pairs partition scope with a
    /// source-stage failure only — so the fact is reported at run scope, which
    /// loses no membership and leaves the terminal classification to the host.
    async fn report_authority_drift(&mut self) -> StreamFormatError {
        let failure = StreamFormatError::decode(DecodeFailureCode::SynthesisAuthorityMismatch);
        if let Ok(issue) = OrdinaryStreamingIssue::run_diagnostic(
            self.run,
            StreamingIssueClass::Permanent,
            self.cursor.authority.digest,
            0,
            self.cursor.authority.digest,
            OrdinaryStreamingFailure::Format(failure.clone()),
        ) {
            let _ = self.reporter.report(issue).await;
        }
        failure
    }

    fn emit_deferred_request(
        &mut self,
        record: &TraceRecord,
        context: &AgentContext,
        request: &RequestMetrics,
        geometry: NormalizedReplayGeometry,
        block_size: usize,
        permit: crate::streaming::budget::BudgetLease,
    ) -> Result<StreamingSessionFragment, StreamFormatError> {
        let hashes = geometry
            .complete_block_hashes
            .iter()
            .map(|hash| RecordedBlockHash::new(*hash))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::InvalidReplayGeometry))?;
        let block_size = u32::try_from(block_size)
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::InvalidReplayGeometry))?;

        let fragment = DeferredRecordedRequestFragment {
            producer_session_id: context.session_id.clone(),
            // The parent *identifier*, not a resolved parent record: resolving it
            // needs the whole tree, which only the coordinator can close.
            parent_producer_session_id: producer_parent_id(context).map(str::to_owned),
            producer_request_id: request.request_id.clone(),
            replay: DeferredReplayGeometry {
                block_size,
                input_length: geometry.input_length as u64,
                complete_block_hashes: hashes,
                tail_tokens: geometry.tail_tokens as u64,
            },
            recorded: RecordedRequestFacts {
                model: request.model.clone(),
                event_time_unix_ms: record.event_time_ms,
                request_received_ms: request.request_received_ms,
                total_time_ms: request.total_time_ms,
                ttft_ms: request.ttft_ms,
                input_tokens: request.input_tokens,
                output_tokens: request.output_tokens,
                cached_tokens: request.cached_tokens,
            },
        };
        let retained = deferred_retained_bytes(&fragment);
        // Exact size: one allocation for the whole key.
        let mut producer_key =
            Vec::with_capacity(context.session_id.len() + request.request_id.len() + 1);
        producer_key.extend_from_slice(context.session_id.as_bytes());
        producer_key.push(0);
        producer_key.extend_from_slice(request.request_id.as_bytes());
        self.finish_fragment(
            record,
            &producer_key,
            &context.session_id,
            SessionMutationV1::DeferredRecordedRequest(fragment),
            retained,
            permit,
        )
    }

    fn finish_fragment(
        &mut self,
        record: &TraceRecord,
        producer_key: &[u8],
        session_id: &str,
        mutation: SessionMutationV1,
        retained_bytes: usize,
        permit: crate::streaming::budget::BudgetLease,
    ) -> Result<StreamingSessionFragment, StreamFormatError> {
        let record_id = stable_record_id_from_key(self.stream_identity.as_bytes(), producer_key);
        let session_key =
            stable_session_key(self.stream_identity.as_bytes(), session_id.as_bytes());
        let event_time = record
            .event_time_ms
            .checked_mul(1_000_000)
            .and_then(|nanoseconds| EventTimeUtc::new(nanoseconds).ok())
            .ok_or(StreamFormatError::decode(DecodeFailureCode::Schema))?;

        let mut lease = SessionFragmentLease::try_from(permit)
            .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
        if retained_bytes < lease.charged_bytes() {
            lease
                .shrink_bytes_to(retained_bytes)
                .map_err(|_| StreamFormatError::decode(DecodeFailureCode::BudgetInvariant))?;
        }

        let latest = self
            .latest_event_time
            .get()
            .map_or(event_time, |seen| seen.max(event_time));
        self.latest_event_time.set(Some(latest));

        Ok(StreamingSessionFragment {
            record_id,
            session_key,
            source_position: self.position,
            source_partition: self.identity,
            event_time: Some(event_time),
            stable_tie_break: StableOrderKey::from_bytes(*record_id.as_bytes()),
            // Turn order inside a producer session is a whole-session fact the
            // coordinator owns; a bounded decoder that named one would produce a
            // different answer after a restart or a partition split.
            predecessors: SmallVec::new(),
            mutation,
            provenance: UnitProvenance {
                source_partition: self.identity,
                source_position: self.position,
                format_semantic_digest: STREAMING_DYNAMO_SEMANTIC_DIGEST,
            },
            lease,
        })
    }

    /// Exclude one invalid line and continue at the next proven boundary.
    ///
    /// The identity is derived from the exact partition coordinate so a line
    /// that failed before its producer key could be parsed still has a stable,
    /// reachable receipt. The adapter never selects the disposition.
    async fn quarantine_line(&mut self, code: DecodeFailureCode) {
        let record_id = physical_record_id(
            self.stream_identity.as_bytes(),
            &self.identity,
            &self.cursor.line_ordinal.to_le_bytes(),
            STREAMING_DYNAMO_SEMANTIC_DIGEST.as_bytes(),
        );
        let Ok(issue) = OrdinaryStreamingIssue::record(
            self.run,
            self.input_domain.clone(),
            record_id,
            StreamingIssueClass::Permanent,
            self.cursor.authority.digest,
            self.position,
            0,
            ContentDigest::from_bytes(*record_id.as_bytes()),
            OrdinaryStreamingFailure::Format(StreamFormatError::decode(code)),
        ) else {
            return;
        };
        let _ = self.reporter.report(issue).await;
    }
}

/// Resolve the producer's declared parent session exactly as the finite
/// compiler does.
///
/// `parent_trajectory_id`, when present and non-empty, is *authoritative*: if it
/// names the session itself, the session is a root and `parent_session_id` is
/// deliberately not consulted. Only an absent or empty trajectory id falls back.
/// Collapsing this into `.or_else(..)` would resurrect a stale
/// `parent_session_id` on a self-trajectory root.
fn producer_parent_id(context: &AgentContext) -> Option<&str> {
    match context
        .parent_trajectory_id
        .as_deref()
        .filter(|parent| !parent.is_empty())
    {
        Some(parent) => (parent != context.session_id).then_some(parent),
        None => context
            .parent_session_id
            .as_deref()
            .filter(|parent| !parent.is_empty() && *parent != context.session_id),
    }
}

const fn event_type_tag(event_type: EventType) -> &'static str {
    match event_type {
        EventType::RequestEnd => "request_end",
        EventType::ToolStart => "tool_start",
        EventType::ToolEnd => "tool_end",
        EventType::ToolError => "tool_error",
    }
}

/// Canonical payload of one forwarded recorded tool fact.
///
/// Fields are declared in the exact order the `json!` value this replaces
/// inserted them. The workspace enables `serde_json`'s `preserve_order`
/// feature (through `minijinja`), so that map serializes in insertion order,
/// not sorted order — the declaration order here is what keeps the encoded
/// bytes identical.
#[derive(serde::Serialize)]
struct ToolEventPayload<'a> {
    event_type: &'a str,
    tool_call_id: &'a str,
    status: Option<&'a str>,
}

fn deferred_retained_bytes(fragment: &DeferredRecordedRequestFragment) -> usize {
    fragment
        .producer_session_id
        .capacity()
        .saturating_add(
            fragment
                .parent_producer_session_id
                .as_ref()
                .map_or(0, String::capacity),
        )
        .saturating_add(fragment.producer_request_id.capacity())
        .saturating_add(fragment.recorded.model.as_ref().map_or(0, String::capacity))
        .saturating_add(
            fragment
                .replay
                .complete_block_hashes
                .capacity()
                .saturating_mul(std::mem::size_of::<RecordedBlockHash>()),
        )
        .saturating_add(std::mem::size_of::<DeferredRecordedRequestFragment>())
}

fn agent_event_retained_bytes(mutation: &SessionMutationV1) -> usize {
    match mutation {
        SessionMutationV1::AgentEvent(event) => event
            .event_kind
            .capacity()
            .saturating_add(event.payload.capacity())
            .saturating_add(std::mem::size_of::<AgentEventFragment>()),
        _ => std::mem::size_of::<SessionMutationV1>(),
    }
}

fn trim_ascii_line(line: &[u8]) -> &[u8] {
    let mut start = 0;
    let mut end = line.len();
    while start < end && line[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && line[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    &line[start..end]
}

/// Project an acquisition failure into the format's closed decode vocabulary.
///
/// `StreamFormatError` has no source-stage variant, so a failed read surfaces as
/// a schema-stage refusal of the immutable input rather than as a silent EOF.
const fn map_source_error(_error: StreamSourceError) -> StreamFormatError {
    StreamFormatError::decode(DecodeFailureCode::Schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_round_trips_and_refuses_contradictory_authority() {
        let bound = DynamoCursor {
            byte_offset: 41,
            line_ordinal: 3,
            fragments_emitted: 2,
            quarantined: 1,
            authority: AuthorityState {
                tag: AuthorityTag::Bound,
                block_size: 16,
                digest: ContentDigest::from_bytes([0x9a; 32]),
            },
        };
        let encoded = bound.encode();
        assert_eq!(encoded.len(), CURSOR_BYTES);
        assert_eq!(DynamoCursor::decode(&encoded).expect("round trip"), bound);

        // Bound with a zero block size cannot be smuggled through a checkpoint.
        let mut broken = encoded;
        broken[36..40].copy_from_slice(&0_u32.to_le_bytes());
        assert!(DynamoCursor::decode(&broken).is_err());

        // Reserved padding must stay zero.
        let mut padded = encoded;
        padded[34] = 1;
        assert!(DynamoCursor::decode(&padded).is_err());
    }

    // -----------------------------------------------------------------------
    // Line framing across chunk boundaries
    // -----------------------------------------------------------------------

    use crate::streaming::identity::LogicalReplayRunId;
    use crate::streaming::reliability::{
        StreamingIssueReportError, StreamingIssueReportStatus, StreamingIssueReporterEndpoint,
    };
    use crate::streaming::source::{
        BudgetedSourceChunk, SequentialSourceChunk, StreamingSequentialReader,
    };

    /// A sequential reader that yields exactly the prescribed chunks, so a test
    /// controls where every chunk boundary falls.
    struct ScriptedChunks {
        chunks: Vec<Vec<u8>>,
        next: usize,
        offset: u64,
    }

    #[async_trait(?Send)]
    impl StreamingSequentialReader for ScriptedChunks {
        async fn next_chunk(
            &mut self,
            max_bytes: NonZeroUsize,
            budget: &AcquisitionBudget,
        ) -> Result<Option<SequentialSourceChunk>, StreamSourceError> {
            let Some(chunk) = self.chunks.get(self.next) else {
                return Ok(None);
            };
            assert!(
                chunk.len() <= max_bytes.get(),
                "a scripted chunk respects the pull bound"
            );
            let lease = budget
                .acquire_memory(1, chunk.len())
                .await
                .expect("chunk capacity is available");
            let bytes = BudgetedSourceChunk::new(Bytes::copy_from_slice(chunk), lease)
                .expect("bounded chunk");
            self.next += 1;
            self.offset += chunk.len() as u64;
            Ok(Some(SequentialSourceChunk::new(bytes, self.offset)))
        }
    }

    #[derive(Default)]
    struct SilentReporter;

    #[async_trait(?Send)]
    impl StreamingIssueReporterEndpoint for SilentReporter {
        async fn report(
            &self,
            _issue: OrdinaryStreamingIssue,
        ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
            Ok(StreamingIssueReportStatus::Accepted)
        }
    }

    fn limits(max_items: usize, max_bytes: usize) -> StreamingResourceBudget {
        StreamingResourceBudget::new(BudgetLimits {
            max_items,
            max_bytes,
        })
        .expect("valid limits")
    }

    /// Build a decoder over prescribed chunks, bypassing the factory so a test
    /// can place chunk boundaries exactly.
    async fn scripted_decoder(
        chunks: Vec<Vec<u8>>,
        max_chunk_bytes: usize,
    ) -> DynamoPartitionDecoder {
        let total: usize = chunks.iter().map(Vec::len).sum();
        let handle_budget = AcquisitionBudget::new(limits(1, 1), limits(1, 1));
        let authority = handle_budget
            .acquire_memory(1, 0)
            .await
            .expect("handle capacity is available");
        let partition = AcquiredPartition::sequential(
            SourcePosition::new(1),
            ImmutableObjectIdentity::from_bytes([0x21; 32]),
            Some(total as u64),
            0,
            Box::new(ScriptedChunks {
                chunks,
                next: 0,
                offset: 0,
            }),
            authority,
        )
        .expect("scripted sequential acquisition");
        let AcquiredPartitionAccess::Sequential(access) = partition.into_access() else {
            panic!("the scripted partition is sequential");
        };
        let stream_identity = ContentDigest::from_bytes([0x71; 32]);
        let identity = ImmutableObjectIdentity::from_bytes([0x21; 32]);
        DynamoPartitionDecoder {
            access,
            acquisition_budget: AcquisitionBudget::new(limits(1, max_chunk_bytes), limits(1, 1)),
            identity,
            position: SourcePosition::new(1),
            carry: Vec::new(),
            carry_offset: 0,
            carry_scanned: 0,
            cursor: DynamoCursor::fresh(AuthorityState::unbound()),
            config: Rc::new(ValidatedDynamoConfig {
                config: StreamingDynamoFormatConfig {
                    max_record_bytes: 4096,
                    max_chunk_bytes,
                    max_block_hashes_per_record: 64,
                    max_block_size: 1024,
                    max_input_length: 1 << 20,
                    emit_tool_events: true,
                },
                canonical_config_bytes: Vec::new(),
                profile_digest: ContentDigest::from_bytes([0xa5; 32]),
            }),
            fragment_budget: limits(8, 1 << 20),
            cursor_budget: limits(8, 1 << 20),
            input_domain: StreamingInputDomainIdentity::new(stream_identity, identity),
            stream_identity,
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32])),
            reporter: StreamingIssueReporterHandle::new(SilentReporter),
            authority: Rc::new(Cell::new(AuthorityState::unbound())),
            latest_event_time: Rc::new(Cell::new(None)),
        }
    }

    /// Pull every line the decoder can produce, returning `(bytes, consumed)`.
    async fn drain_lines(decoder: &mut DynamoPartitionDecoder) -> Vec<(Vec<u8>, u64)> {
        let mut lines = Vec::new();
        while let Some(line) = decoder.next_line().await.expect("framing succeeds") {
            lines.push((line.bytes, line.consumed));
        }
        lines
    }

    #[tokio::test]
    async fn next_line_frames_lines_across_chunk_boundaries() {
        // One chunk holding two complete lines, a line split across two chunks,
        // and a final chunk that ends exactly on a line boundary.
        let chunks = vec![
            b"alpha\nbeta\n".to_vec(),
            b"gamma\ndelt".to_vec(),
            b"a\n".to_vec(),
        ];
        let mut decoder = scripted_decoder(chunks, 12).await;

        let lines = drain_lines(&mut decoder).await;
        assert_eq!(
            lines,
            vec![
                (b"alpha\n".to_vec(), 6),
                (b"beta\n".to_vec(), 5),
                (b"gamma\n".to_vec(), 6),
                (b"delta\n".to_vec(), 6),
            ],
            "every line is framed exactly once, in order, across the chunk boundaries"
        );
        assert_eq!(
            lines.iter().map(|(_, consumed)| consumed).sum::<u64>(),
            23,
            "the consumed counts account for every byte of the object"
        );
        assert_eq!(
            decoder.carry.len(),
            decoder.carry_offset,
            "no consumed byte is left pending after the object is exhausted"
        );
    }

    #[tokio::test]
    async fn next_line_flushes_a_trailing_line_without_a_newline() {
        let chunks = vec![b"alpha\nbe".to_vec(), b"ta".to_vec()];
        let mut decoder = scripted_decoder(chunks, 8).await;

        let lines = drain_lines(&mut decoder).await;
        assert_eq!(
            lines,
            vec![(b"alpha\n".to_vec(), 6), (b"beta".to_vec(), 4)],
            "a trailing line with no terminator is a complete record at EOF"
        );
    }

    #[tokio::test]
    async fn next_line_consumes_by_offset_and_compacts_once_per_chunk() {
        // Three complete lines plus a partial one in the first chunk: the
        // consumed prefix stays in place while lines are handed out, and is
        // dropped in one move when the next chunk is pulled.
        let chunks = vec![b"a\nb\nc\npar".to_vec(), b"tial\n".to_vec()];
        let mut decoder = scripted_decoder(chunks, 9).await;

        for (expected, consumed) in [(b"a\n", 2_u64), (b"b\n", 2), (b"c\n", 2)] {
            let line = decoder
                .next_line()
                .await
                .expect("framing succeeds")
                .expect("a complete line is available");
            assert_eq!(line.bytes, expected);
            assert_eq!(line.consumed, consumed);
        }
        assert_eq!(
            (decoder.carry.len(), decoder.carry_offset),
            (9, 6),
            "the three consumed lines are still in place, not shifted per line"
        );

        // Pulling the next chunk compacts the consumed prefix away.
        let line = decoder
            .next_line()
            .await
            .expect("framing succeeds")
            .expect("the split line completes once the next chunk arrives");
        assert_eq!(line.bytes, b"partial\n");
        assert_eq!(line.consumed, 8);
        assert_eq!(
            (decoder.carry.len(), decoder.carry_offset),
            (8, 8),
            "compaction dropped the six consumed bytes before appending the chunk"
        );
        assert!(
            decoder
                .next_line()
                .await
                .expect("framing succeeds")
                .is_none(),
            "the object is exhausted"
        );
    }

    #[test]
    fn authoritative_self_trajectory_does_not_use_fallback_parent() {
        let context = AgentContext {
            session_id: "s".to_owned(),
            parent_session_id: Some("stale".to_owned()),
            parent_trajectory_id: Some("s".to_owned()),
        };
        assert_eq!(producer_parent_id(&context), None);

        let context = AgentContext {
            session_id: "s".to_owned(),
            parent_session_id: Some("p".to_owned()),
            parent_trajectory_id: None,
        };
        assert_eq!(producer_parent_id(&context), Some("p"));
    }

    #[test]
    fn bound_authority_digest_binds_profile_block_size_and_config() {
        let profile = ContentDigest::from_bytes([0x11; 32]);
        let config = b"config".as_slice();
        assert_ne!(
            bound_authority_digest(&profile, 16, config),
            bound_authority_digest(&profile, 32, config)
        );
        assert_ne!(
            bound_authority_digest(&profile, 16, config),
            bound_authority_digest(&ContentDigest::from_bytes([0x12; 32]), 16, config)
        );
    }
}
