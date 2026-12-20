// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming-format framing calibration:
//! `cargo bench -p aiperf-workloads --bench streaming_formats_load_speed`.
//!
//! Two formats are measured through their exact public decode seam — the same
//! `StreamingDatasetFormatFactory::validate` → `prepare` →
//! `StreamingDatasetFormat::begin_partition` →
//! `StreamingPartitionDecoder::next_batch` path the engine drives:
//!
//! 1. `streaming_dynamo` — JSONL line framing over an in-memory sequential
//!    source. The fixture is a few thousand records, and `max_chunk_bytes` is
//!    deliberately smaller than a record so every record spans chunk pulls and
//!    the carry/compaction path runs; one record is ~10 chunks long so the
//!    resume-offset scan is exercised over many pulls.
//! 2. `baseten` — Parquet row-group framing over an in-memory seekable
//!    snapshot. The fixture is generated into a temporary directory at startup
//!    (nothing large is committed) and decoded row group by row group.
//!
//! Primary instrument: allocation counts from a counting global allocator.
//! They are deterministic integers, so an interleaved before/after comparison
//! is airtight; wall-clock nanoseconds are reported as a secondary signal only.
//! The checksum folds every emitted fragment field, so a byte-identical decode
//! must produce an identical checksum before and after an optimization.
//!
//! Prints exactly one JSON line per format:
//!
//! ```text
//! {"format":"streaming_dynamo","iterations":N,"allocation_count":..,
//!  "allocated_bytes":..,"allocs_per_frame":..,"nanoseconds":..,
//!  "ns_per_frame":..,"checksum":..}
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::num::NonZeroUsize;
use std::rc::Rc;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_workloads::streaming::budget::{BudgetLimits, StreamingResourceBudget};
use aiperf_workloads::streaming::failure::StreamSourceError;
use aiperf_workloads::streaming::format::{
    DecodeBatchBudget, DecodeStep, StreamingDatasetFormatFactory, StreamingFormatPrepareContext,
};
use aiperf_workloads::streaming::formats::streaming_dynamo::StreamingDynamoFormatFactory;
use aiperf_workloads::streaming::identity::{
    ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId,
};
use aiperf_workloads::streaming::progress::StreamRunIdentity;
use aiperf_workloads::streaming::reliability::{
    OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
    StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
};
use aiperf_workloads::streaming::source::StreamingSeekableLocalSnapshot;
use aiperf_workloads::streaming::source::{
    AcquiredPartition, AcquisitionBudget, BudgetedSourceChunk, PartitionAccessKind,
    SequentialSourceChunk, StreamingResumeGranularity, StreamingSequentialReader,
    StreamingSourceDescriptor, StreamingSourceMode, StreamingSourceOrdering,
    StreamingSourcePlacement, StreamingSourceRetention,
};
use aiperf_workloads::streaming::unit::{
    SessionMutationV1, SourcePosition, StreamingSessionFragment,
};
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::value::RawValue;

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Records in the JSONL fixture (request-end and tool-event lines).
const DYNAMO_RECORDS: usize = 3_000;
/// Sessions the JSONL fixture spreads across.
const DYNAMO_SESSIONS: usize = 50;
/// Pull size for the JSONL source: far smaller than one record, so every
/// record spans several chunks and the carry/compaction path always runs.
const DYNAMO_CHUNK_BYTES: usize = 512;
/// Authored record bound for the JSONL fixture.
const DYNAMO_MAX_RECORD_BYTES: usize = 64 * 1024;
/// Hashes on the one deliberately oversized record (~10 chunks long).
const DYNAMO_OVERSIZED_HASHES: usize = 1_024;
/// Complete-block hashes on every ordinary request record.
const DYNAMO_HASHES: usize = 16;
/// Block size shared by every request record.
const DYNAMO_BLOCK_SIZE: i64 = 16;

/// Rows in the Parquet fixture.
const BASETEN_ROWS: usize = 2_000;
/// Sessions the Parquet fixture spreads across.
const BASETEN_SESSIONS: usize = 20;
/// Approximate literal prompt size per row.
const BASETEN_PROMPT_BYTES: usize = 1_400;

const DEFAULT_ITERATIONS: u32 = 10;
const WARMUP_PASSES: u32 = 3;

const PARTITION_IDENTITY: ImmutableObjectIdentity = ImmutableObjectIdentity::from_bytes([0x21; 32]);
const STREAM_DIGEST: ContentDigest = ContentDigest::from_bytes([0x71; 32]);
const PROFILE_DIGEST: ContentDigest = ContentDigest::from_bytes([0xa5; 32]);

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }
    let iterations = std::env::var("AIPERF_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(DEFAULT_ITERATIONS);
    assert!(iterations > 0, "iteration count must be positive");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");

    measure_dynamo(&runtime, iterations);
    measure_baseten(&runtime, iterations);
}

// ---------------------------------------------------------------------------
// streaming_dynamo: JSONL line framing over a sequential source
// ---------------------------------------------------------------------------

static DYNAMO_SOURCE: StreamingSourceDescriptor = StreamingSourceDescriptor {
    id: "bench_in_memory_jsonl",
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

/// Sequential reader that slices one in-memory object into bounded pulls.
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

fn measure_dynamo(runtime: &tokio::runtime::Runtime, iterations: u32) {
    let bytes = Rc::new(dynamo_fixture());
    let expected_frames = DYNAMO_RECORDS;
    let factory = StreamingDynamoFormatFactory::new(PROFILE_DIGEST);
    let authored = RawValue::from_string(
        serde_json::json!({
            "max_record_bytes": DYNAMO_MAX_RECORD_BYTES,
            "max_chunk_bytes": DYNAMO_CHUNK_BYTES,
            "max_block_hashes_per_record": DYNAMO_OVERSIZED_HASHES,
            "max_block_size": DYNAMO_BLOCK_SIZE,
            "max_input_length": 1 << 20,
            "emit_tool_events": true,
        })
        .to_string(),
    )
    .expect("authored JSONL configuration");

    let mut expected_checksum = 0_u64;
    for pass in 0..WARMUP_PASSES {
        let (frames, checksum) = drive_dynamo(
            runtime,
            &factory,
            &authored,
            Rc::clone(&bytes),
            expected_frames,
        );
        assert_eq!(frames, expected_frames, "warmup pass {pass} frame count");
        if pass == 0 {
            expected_checksum = checksum;
        } else {
            assert_eq!(checksum, expected_checksum, "JSONL decode drifted");
        }
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut nanoseconds = 0_u128;
    for _ in 0..iterations {
        let probe = AllocationProbe::start();
        let started = Instant::now();
        let (frames, checksum) = drive_dynamo(
            runtime,
            &factory,
            &authored,
            Rc::clone(&bytes),
            expected_frames,
        );
        nanoseconds += started.elapsed().as_nanos();
        let sample = probe.finish();
        assert_eq!(frames, expected_frames, "measured frame count");
        assert_eq!(checksum, expected_checksum, "JSONL decode drifted");
        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;
    }

    report(
        "streaming_dynamo",
        iterations,
        allocation_count,
        allocated_bytes,
        nanoseconds,
        expected_frames as u64,
        expected_checksum,
    );
}

/// Drive one full decode of the JSONL fixture, returning `(frames, checksum)`.
fn drive_dynamo(
    runtime: &tokio::runtime::Runtime,
    factory: &StreamingDynamoFormatFactory,
    authored: &RawValue,
    bytes: Rc<Vec<u8>>,
    expected_frames: usize,
) -> (usize, u64) {
    runtime.block_on(async {
        let fragment_budget = budget(64, 1 << 24);
        let acquisition_budget = acquisition_budget(16, 1 << 20);
        let validated = factory
            .validate(authored, &DYNAMO_SOURCE)
            .expect("JSONL configuration validates");
        let context = StreamingFormatPrepareContext {
            run: run_identity(),
            stream_semantic_digest: STREAM_DIGEST,
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            fragment_budget: fragment_budget.clone(),
            acquisition_budget: acquisition_budget.clone(),
        };
        let mut format = factory
            .prepare(validated, &context)
            .expect("JSONL format preparation");
        let partition = acquire_sequential(Rc::clone(&bytes), &acquisition_budget).await;
        let mut decoder = format
            .begin_partition(partition, None)
            .await
            .expect("JSONL decoder begins");

        let mut fold = Fold::default();
        let mut frames = 0_usize;
        loop {
            let step = decoder
                .next_batch(DecodeBatchBudget {
                    max_fragments: 32,
                    max_bytes: 1 << 20,
                })
                .await
                .expect("JSONL decode");
            match step {
                DecodeStep::Batch(batch) => {
                    frames += batch.fragments.len();
                    for fragment in &batch.fragments {
                        fold.fragment(fragment);
                    }
                }
                DecodeStep::End(_) => break,
            }
        }
        assert_eq!(frames, expected_frames, "every fixture record is emitted");
        (frames, fold.0)
    })
}

async fn acquire_sequential(bytes: Rc<Vec<u8>>, budget: &AcquisitionBudget) -> AcquiredPartition {
    let authority = budget
        .acquire_memory(1, 0)
        .await
        .expect("handle capacity is available");
    AcquiredPartition::sequential(
        SourcePosition::new(1),
        PARTITION_IDENTITY,
        Some(bytes.len() as u64),
        0,
        Box::new(SliceReader { bytes, next: 0 }),
        authority,
    )
    .expect("in-memory sequential acquisition")
}

/// Build the JSONL corpus: request-end records plus interleaved tool events,
/// with one oversized record that spans many chunk pulls.
fn dynamo_fixture() -> Vec<u8> {
    let mut out = String::with_capacity(DYNAMO_RECORDS * 640);
    let oversized_at = DYNAMO_RECORDS / 2;
    for index in 0..DYNAMO_RECORDS {
        let session = format!("session-{:04}", index % DYNAMO_SESSIONS);
        let time_ms = 1_750_000_000_000_i64 + index as i64;
        if index == oversized_at {
            push_request_end(&mut out, &session, index, time_ms, DYNAMO_OVERSIZED_HASHES);
        } else if index % 5 == 4 {
            let event_type = if index % 10 == 4 {
                "tool_start"
            } else {
                "tool_end"
            };
            let status = if event_type == "tool_start" {
                "running"
            } else {
                "succeeded"
            };
            out.push_str(&format!(
                r#"{{"schema":"dynamo.request.trace.v1","event_type":"{event_type}","event_time_unix_ms":{time_ms},"agent_context":{{"session_id":"{session}"}},"tool":{{"tool_call_id":"call-{index:06}","tool_class":"shell","status":"{status}"}}}}"#
            ));
            out.push('\n');
        } else {
            push_request_end(&mut out, &session, index, time_ms, DYNAMO_HASHES);
        }
    }
    out.into_bytes()
}

fn push_request_end(out: &mut String, session: &str, index: usize, time_ms: i64, hashes: usize) {
    let input_length = hashes as i64 * DYNAMO_BLOCK_SIZE;
    out.push_str(&format!(
        r#"{{"schema":"dynamo.request.trace.v1","event_type":"request_end","event_time_unix_ms":{time_ms},"agent_context":{{"session_id":"{session}"}},"request":{{"request_id":"req-{index:06}","model":"fixture-model","input_tokens":{input_length},"output_tokens":64,"request_received_ms":{time_ms},"total_time_ms":12.5,"ttft_ms":1.25,"replay":{{"trace_block_size":{DYNAMO_BLOCK_SIZE},"input_length":{input_length},"input_sequence_hashes":["#
    ));
    for hash in 0..hashes {
        if hash > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{}",
            (index as i128 * 37 + hash as i128 * 11) % 9_973
        ));
    }
    out.push_str("]}}}");
    out.push('\n');
}

// ---------------------------------------------------------------------------
// baseten: Parquet row-group framing over a seekable snapshot
// ---------------------------------------------------------------------------

static BASETEN_SOURCE: StreamingSourceDescriptor = StreamingSourceDescriptor {
    id: "bench_in_memory_parquet",
    description: "In-memory immutable Parquet snapshot",
    modes: &[StreamingSourceMode::Finite],
    access: &[
        PartitionAccessKind::Sequential,
        PartitionAccessKind::SeekableLocal,
    ],
    ordering: StreamingSourceOrdering::Partition,
    resume: &[
        StreamingResumeGranularity::Partition,
        StreamingResumeGranularity::RowGroup,
    ],
    has_event_time: true,
    has_stable_record_ids: true,
    retention: StreamingSourceRetention::ResumeRootReachability,
    placement: StreamingSourcePlacement::ImmutablePartitionAssignment,
    supports_virtual_clock: true,
};

/// In-memory seekable snapshot over the generated Parquet bytes.
struct MemorySnapshot {
    bytes: Bytes,
}

#[async_trait(?Send)]
impl StreamingSeekableLocalSnapshot for MemorySnapshot {
    async fn read_at(
        &self,
        offset: u64,
        max_bytes: NonZeroUsize,
        budget: &AcquisitionBudget,
    ) -> Result<BudgetedSourceChunk, StreamSourceError> {
        let start = usize::try_from(offset).unwrap_or(self.bytes.len());
        let start = start.min(self.bytes.len());
        let end = start.saturating_add(max_bytes.get()).min(self.bytes.len());
        let slice = self.bytes.slice(start..end);
        let lease = budget.acquire_memory(1, slice.len()).await?;
        BudgetedSourceChunk::new(slice, lease)
    }
}

fn measure_baseten(runtime: &tokio::runtime::Runtime, iterations: u32) {
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let path = write_baseten_fixture(directory.path());
    let bytes = Rc::new(std::fs::read(&path).expect("read Parquet fixture"));
    let expected_frames = BASETEN_ROWS * 2;

    let factory = aiperf_workloads::streaming::formats::baseten::BasetenFormatFactory::new();
    let authored = RawValue::from_string(
        serde_json::json!({
            "max_row_group_bytes": 64 * 1024 * 1024,
            "max_prompt_bytes": 1 << 16,
        })
        .to_string(),
    )
    .expect("authored Parquet configuration");

    let mut expected_checksum = 0_u64;
    for pass in 0..WARMUP_PASSES {
        let (frames, checksum) = drive_baseten(
            runtime,
            &factory,
            &authored,
            Rc::clone(&bytes),
            expected_frames,
        );
        assert_eq!(frames, expected_frames, "warmup pass {pass} frame count");
        if pass == 0 {
            expected_checksum = checksum;
        } else {
            assert_eq!(checksum, expected_checksum, "Parquet decode drifted");
        }
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut nanoseconds = 0_u128;
    for _ in 0..iterations {
        let probe = AllocationProbe::start();
        let started = Instant::now();
        let (frames, checksum) = drive_baseten(
            runtime,
            &factory,
            &authored,
            Rc::clone(&bytes),
            expected_frames,
        );
        nanoseconds += started.elapsed().as_nanos();
        let sample = probe.finish();
        assert_eq!(frames, expected_frames, "measured frame count");
        assert_eq!(checksum, expected_checksum, "Parquet decode drifted");
        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;
    }

    report(
        "baseten",
        iterations,
        allocation_count,
        allocated_bytes,
        nanoseconds,
        expected_frames as u64,
        expected_checksum,
    );
}

fn drive_baseten(
    runtime: &tokio::runtime::Runtime,
    factory: &aiperf_workloads::streaming::formats::baseten::BasetenFormatFactory,
    authored: &RawValue,
    bytes: Rc<Vec<u8>>,
    expected_frames: usize,
) -> (usize, u64) {
    runtime.block_on(async {
        let fragment_budget = budget(64, 1 << 24);
        let acquisition_budget = acquisition_budget(16, 1 << 26);
        let validated = factory
            .validate(authored, &BASETEN_SOURCE)
            .expect("Parquet configuration validates");
        let context = StreamingFormatPrepareContext {
            run: run_identity(),
            stream_semantic_digest: STREAM_DIGEST,
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            fragment_budget: fragment_budget.clone(),
            acquisition_budget: acquisition_budget.clone(),
        };
        let mut format = factory
            .prepare(validated, &context)
            .expect("Parquet format preparation");
        let partition = acquire_seekable(&bytes, &acquisition_budget).await;
        let mut decoder = format
            .begin_partition(partition, None)
            .await
            .expect("Parquet decoder begins");

        let mut fold = Fold::default();
        let mut frames = 0_usize;
        loop {
            let step = decoder
                .next_batch(DecodeBatchBudget {
                    max_fragments: 32,
                    max_bytes: 1 << 20,
                })
                .await
                .expect("Parquet decode");
            match step {
                DecodeStep::Batch(batch) => {
                    frames += batch.fragments.len();
                    for fragment in &batch.fragments {
                        fold.fragment(fragment);
                    }
                }
                DecodeStep::End(_) => break,
            }
        }
        assert_eq!(frames, expected_frames, "every fixture row is emitted");
        (frames, fold.0)
    })
}

async fn acquire_seekable(bytes: &Rc<Vec<u8>>, budget: &AcquisitionBudget) -> AcquiredPartition {
    let size = bytes.len();
    let lease = budget
        .acquire_disk(1, size)
        .await
        .expect("disk capacity is available");
    AcquiredPartition::seekable_local(
        SourcePosition::new(1),
        PARTITION_IDENTITY,
        size as u64,
        Box::new(MemorySnapshot {
            bytes: Bytes::from(bytes.as_ref().clone()),
        }),
        lease,
    )
    .expect("in-memory seekable acquisition")
}

/// Write a representative Baseten capture and return its path.
fn write_baseten_fixture(directory: &std::path::Path) -> std::path::PathBuf {
    use arrow::array::{ArrayRef, Float64Array, Int64Array, ListArray, StringArray};
    use arrow::datatypes::{DataType, Field, Int64Type, Schema};
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let mut timestamps = Vec::with_capacity(BASETEN_ROWS);
    let mut prompts = Vec::with_capacity(BASETEN_ROWS);
    let mut input_tokens = Vec::with_capacity(BASETEN_ROWS);
    let mut output_tokens = Vec::with_capacity(BASETEN_ROWS);
    let mut sessions = Vec::with_capacity(BASETEN_ROWS);
    let mut durations_e2e = Vec::with_capacity(BASETEN_ROWS);
    let mut durations_ttft = Vec::with_capacity(BASETEN_ROWS);
    let mut cached = Vec::with_capacity(BASETEN_ROWS);
    let mut hashes: Vec<Vec<i64>> = Vec::with_capacity(BASETEN_ROWS);
    let mut block_sizes = Vec::with_capacity(BASETEN_ROWS);

    let turns = BASETEN_ROWS / BASETEN_SESSIONS;
    for turn in 0..turns {
        for session in 0..BASETEN_SESSIONS {
            let ordinal = turn * BASETEN_SESSIONS + session;
            timestamps.push(1_700_000_000_000_i64 + turn as i64 * 1_000 + session as i64 * 7);
            prompts.push(baseten_prompt(session, turn));
            input_tokens.push(320 + (ordinal as i64 % 311));
            output_tokens.push(40 + (ordinal as i64 % 57));
            sessions.push(format!("sess-{session:04}"));
            durations_e2e.push(420.0 + f64::from((ordinal % 43) as u32));
            durations_ttft.push(61.0 + f64::from((ordinal % 17) as u32));
            cached.push(256 + (ordinal as i64 % 97));
            hashes.push(
                (0..32_i64)
                    .map(|index| (ordinal as i64 * 37 + index * 11) % 9_973)
                    .collect(),
            );
            block_sizes.push(16_i64);
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_start_unix_ms", DataType::Int64, false),
        Field::new("prompt", DataType::Utf8, false),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("provided_session_id", DataType::Utf8, false),
        Field::new("duration_e2e_ms", DataType::Float64, true),
        Field::new("duration_ttft_ms", DataType::Float64, true),
        Field::new("cached_tokens_reference", DataType::Int64, true),
        Field::new(
            "total_hashes",
            DataType::new_list(DataType::Int64, true),
            true,
        ),
        Field::new("block_size", DataType::Int64, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(timestamps)),
        Arc::new(StringArray::from_iter_values(
            prompts.iter().map(String::as_str),
        )),
        Arc::new(Int64Array::from_iter_values(input_tokens)),
        Arc::new(Int64Array::from_iter_values(output_tokens)),
        Arc::new(StringArray::from_iter_values(
            sessions.iter().map(String::as_str),
        )),
        Arc::new(Float64Array::from_iter_values(durations_e2e)),
        Arc::new(Float64Array::from_iter_values(durations_ttft)),
        Arc::new(Int64Array::from_iter_values(cached)),
        Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
            hashes
                .iter()
                .map(|values| Some(values.iter().copied().map(Some))),
        )),
        Arc::new(Int64Array::from_iter_values(block_sizes)),
    ];
    let batch = arrow::record_batch::RecordBatch::try_new(schema.clone(), columns)
        .expect("fixture record batch");
    let path = directory.join("baseten-trace.parquet");
    let file = std::fs::File::create(&path).expect("create fixture file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("write fixture batch");
    writer.close().expect("close parquet writer");
    path
}

fn baseten_prompt(session: usize, turn: usize) -> String {
    const WORDS: [&str; 16] = [
        "summarize",
        "the",
        "following",
        "customer",
        "transcript",
        "and",
        "list",
        "every",
        "action",
        "item",
        "with",
        "its",
        "owner",
        "deadline",
        "priority",
        "context",
    ];
    let mut prompt = format!(
        "Session {session} turn {turn}: you are a support operations assistant replaying a \
         recorded production conversation. "
    );
    let mut index = 0_usize;
    while prompt.len() < BASETEN_PROMPT_BYTES {
        prompt.push_str(WORDS[index % WORDS.len()]);
        prompt.push(' ');
        index += 1;
    }
    prompt.push_str(&format!("ref={session}/{turn}/{index}"));
    prompt
}

// ---------------------------------------------------------------------------
// Shared harness
// ---------------------------------------------------------------------------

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

fn run_identity() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32]))
}

fn budget(max_items: usize, max_bytes: usize) -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items,
        max_bytes,
    })
    .expect("valid budget limits")
}

fn acquisition_budget(max_items: usize, max_bytes: usize) -> AcquisitionBudget {
    AcquisitionBudget::new(budget(max_items, max_bytes), budget(max_items, max_bytes))
}

fn report(
    format: &str,
    iterations: u32,
    allocation_count: u64,
    allocated_bytes: u64,
    nanoseconds: u128,
    frames: u64,
    checksum: u64,
) {
    let measured_frames = frames * u64::from(iterations);
    let allocs_per_frame = allocation_count as f64 / measured_frames as f64;
    let ns_per_frame = nanoseconds as f64 / measured_frames as f64;
    println!(
        "{{\"format\":\"{format}\",\"iterations\":{iterations},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"allocs_per_frame\":{allocs_per_frame:.3},\"nanoseconds\":{nanoseconds},\
         \"ns_per_frame\":{ns_per_frame:.1},\"checksum\":{checksum}}}"
    );
}

/// FNV-1a folding in 8-byte words, allocation-free.
struct Fold(u64);

impl Default for Fold {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fold {
    fn bytes(&mut self, bytes: &[u8]) {
        let mut hash = self.0;
        let (chunks, remainder) = bytes.as_chunks::<8>();
        for chunk in chunks {
            let word = u64::from_le_bytes(*chunk);
            hash = (hash ^ word).wrapping_mul(0x100_0000_01b3);
        }
        for &byte in remainder {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
        hash = (hash ^ bytes.len() as u64).wrapping_mul(0x100_0000_01b3);
        self.0 = hash;
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn i64(&mut self, value: i64) {
        self.bytes(&value.to_le_bytes());
    }

    fn option_str(&mut self, value: Option<&str>) {
        match value {
            Some(value) => {
                self.u64(1);
                self.bytes(value.as_bytes());
            }
            None => self.u64(0),
        }
    }

    fn option_i64(&mut self, value: Option<i64>) {
        match value {
            Some(value) => {
                self.u64(1);
                self.i64(value);
            }
            None => self.u64(0),
        }
    }

    fn option_f64(&mut self, value: Option<f64>) {
        match value {
            Some(value) => {
                self.u64(1);
                self.u64(value.to_bits());
            }
            None => self.u64(0),
        }
    }

    /// Fold every field of one emitted fragment.
    fn fragment(&mut self, fragment: &StreamingSessionFragment) {
        self.bytes(fragment.record_id.as_bytes());
        self.bytes(fragment.session_key.as_bytes());
        self.u64(fragment.source_position.get());
        self.bytes(fragment.source_partition.as_bytes());
        match fragment.event_time {
            Some(time) => self.i64(time.get()),
            None => self.u64(u64::MAX),
        }
        self.u64(fragment.predecessors.len() as u64);
        for predecessor in &fragment.predecessors {
            self.bytes(predecessor.as_bytes());
        }
        match &fragment.mutation {
            SessionMutationV1::ConversationTurn(turn) => {
                self.u64(1);
                self.bytes(turn.role.as_bytes());
                self.bytes(&turn.content);
                self.u64(turn.turn_ordinal);
            }
            SessionMutationV1::AgentEvent(event) => {
                self.u64(2);
                self.bytes(event.event_kind.as_bytes());
                self.bytes(&event.payload);
                self.u64(event.event_ordinal);
            }
            SessionMutationV1::DeferredRecordedRequest(request) => {
                self.u64(3);
                self.bytes(request.producer_session_id.as_bytes());
                self.option_str(request.parent_producer_session_id.as_deref());
                self.bytes(request.producer_request_id.as_bytes());
                self.u64(u64::from(request.replay.block_size));
                self.u64(request.replay.input_length);
                self.u64(request.replay.complete_block_hashes.len() as u64);
                for hash in &request.replay.complete_block_hashes {
                    self.bytes(&hash.get().to_le_bytes());
                }
                self.u64(request.replay.tail_tokens);
                self.option_str(request.recorded.model.as_deref());
                self.i64(request.recorded.event_time_unix_ms);
                self.option_i64(request.recorded.request_received_ms);
                self.option_f64(request.recorded.total_time_ms);
                self.option_f64(request.recorded.ttft_ms);
                self.option_i64(request.recorded.input_tokens);
                self.option_i64(request.recorded.output_tokens);
                self.option_i64(request.recorded.cached_tokens);
            }
            other => {
                self.u64(99);
                self.bytes(format!("{other:?}").as_bytes());
            }
        }
        self.bytes(fragment.provenance.format_semantic_digest.as_bytes());
        self.u64(fragment.lease.charged_bytes() as u64);
    }
}
