// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical single-turn and multi-turn JSONL loaders.
//!
//! These loaders provide modality validation,
//! session grouping, per-turn timing/output overrides, named batches, local
//! media encoding, and insertion-order preservation.

use std::collections::HashMap;

#[cfg(test)]
use aiperf_core::model::exchange::endpoint::Handle;
use async_trait::async_trait;
use bytes::Bytes;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};
use smallvec::SmallVec;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::file::FramedRecord;
use crate::dataset::loader::single_turn::{
    AuthoredBatch, AuthoredGroup, SingleTurnRow, refuse_positional_groups, refuse_positional_row,
};
use crate::dataset::loader::{
    DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow, RowOrigin, TypedRowPayload,
    parquet,
};
use crate::dataset::loaders::compose::{
    ComposeConfig, ComposeState, Composer, SessionIdGenerator, count_texts_in_order,
};
use crate::dataset::loaders::trace::{DelayCapTracker, format_option_f64};
use crate::dataset::media::MediaResolver;
use crate::dataset::model::{
    ContentGroup, Conversation, ConversationContextMode, ModelId, SessionId, Turn,
};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::segment::MediaKind;

/// Loader for one request per JSONL row, optionally grouped by `session_id`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SingleTurnDatasetLoader;

/// Composer paired with [`SingleTurnDatasetLoader`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SingleTurnComposer;

/// Loader for JSONL rows containing a non-empty `turns` array.
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiTurnDatasetLoader;

/// Composer paired with [`MultiTurnDatasetLoader`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiTurnComposer;

/// Drop image content for UUIDs repeated within one session (`--uuid-and-strip`).
///
/// Images repeated within one row keep their payload (the server resolves
/// that request's cache misses before populating its cache); only UUIDs
/// whose content this loader observed in an *earlier* row for the same
/// session are stripped. Explicit cache-only references (empty content
/// authored directly) pass through regardless of local history. Ports
/// Python's `SingleTurnDatasetLoader._dedup_repeated_images_inplace`,
/// applied per-row here since one `single_turn` row is one turn.
fn dedup_repeated_images_inplace(
    row: &mut SingleTurnRow,
    seen: &mut std::collections::HashSet<String>,
) {
    let mut new_uuids = std::collections::HashSet::new();
    match &mut row.images {
        Some(AuthoredBatch::Strings(contents)) => {
            if let Some(uuids) = &row.image_uuids {
                strip_group(contents, uuids, seen, &mut new_uuids);
            }
        }
        Some(AuthoredBatch::Groups(groups)) => {
            for group in groups {
                if let Some(uuids) = &group.image_uuids {
                    strip_group(&mut group.contents, uuids, seen, &mut new_uuids);
                }
            }
        }
        None => {}
    }
    seen.extend(new_uuids);
}

fn strip_group(
    contents: &mut [String],
    uuids: &[String],
    seen: &std::collections::HashSet<String>,
    newly_seen: &mut std::collections::HashSet<String>,
) {
    for (content, uuid) in contents.iter_mut().zip(uuids) {
        if seen.contains(uuid) {
            content.clear();
        } else if !content.is_empty() {
            newly_seen.insert(uuid.clone());
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct MultiTurnRow {
    #[serde(default)]
    session_id: Option<String>,
    turns: Vec<SingleTurnRow>,
}

impl MultiTurnRow {
    fn parse(value: Value, origin: &impl std::fmt::Display) -> Result<Self> {
        Self::check_shape(&value, origin)?;
        let row: Self = serde_json::from_value(value).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid multi_turn row: {error}"))
        })?;
        row.finish(origin)
    }

    /// [`Self::parse`] over a borrowed row value; see
    /// [`SingleTurnRow::parse_ref`] for why the load pass borrows.
    fn parse_ref(value: &Value, origin: &impl std::fmt::Display) -> Result<Self> {
        Self::check_shape(value, origin)?;
        let row: Self = Self::deserialize(value).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid multi_turn row: {error}"))
        })?;
        row.finish(origin)
    }

    /// Row-shape rules the oracle applies before the typed decode.
    fn check_shape(value: &Value, origin: &impl std::fmt::Display) -> Result<()> {
        crate::dataset::loader::refuse_mismatched_row_type(value, origin, "multi_turn")?;
        refuse_positional_row(value, origin, "multi_turn")?;
        if let Some(turns) = value.get("turns").and_then(Value::as_array) {
            for turn in turns {
                if !turn.is_object() {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: multi_turn turns entries must be JSON objects"
                    )));
                }
                // The oracle's MultiTurn.turns are SingleTurn rows: each
                // nested turn's `type` must be absent or "single_turn".
                crate::dataset::loader::refuse_mismatched_row_type(turn, origin, "single_turn")?;
                refuse_positional_groups(turn, origin, "multi_turn turn")?;
            }
        }
        Ok(())
    }

    /// Post-decode checks shared by the owned and borrowed parses.
    fn finish(self, origin: &impl std::fmt::Display) -> Result<Self> {
        if self.turns.is_empty() {
            return Err(DatasetError::Validation(format!(
                "{origin}: at least one turn must be provided"
            )));
        }
        for turn in &self.turns {
            turn.validate(origin)?;
        }
        Ok(self)
    }
}

#[async_trait]
impl DatasetLoader for SingleTurnDatasetLoader {
    fn name(&self) -> &str {
        "single_turn"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        let Some(value) = &probe.value else {
            return false;
        };
        value
            .get("type")
            .is_none_or(|kind| kind.as_str() == Some("single_turn"))
            && SingleTurnRow::parse_ref(value, &"probe").is_ok()
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        load_single_turn_rows(&config.source)
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }

    fn reads_parquet(&self) -> bool {
        true
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SingleTurnDatasetLoader",
        },
        id: "single_turn",
        registration_order: 23,
        register: |registry| registry.register_declared(
            "single_turn",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SingleTurnDatasetLoader),
                ::std::sync::Arc::new(SingleTurnComposer),
            )
        ),
    }
);

/// How many framed records one plain-JSONL read batches before decoding them.
///
/// The batch is the unit of parallel work: framing stays serial (one file
/// handle, sequential record boundaries), while the per-record trim, typed
/// decode, origin construction, and push run on the decode pool. The batch
/// bounds the transient cost — one buffer of framed bytes, about 5 MB for a
/// 1 KB-row corpus — so a parallel read never holds the whole file.
const SINGLE_TURN_READ_BATCH: usize = 4096;

/// Byte ceiling for one batch's framed records.
///
/// The row cap bounds a narrow corpus; this bounds a wide one (a row carrying a
/// long prompt or a base64 media payload), so a batch's transient buffer cannot
/// grow to the whole file before the fan-out runs. It counts the **raw** framed
/// bytes ([`FramedRecord::raw_len`]), not the trimmed length: a
/// whitespace-padded record occupies its full raw length in the buffer.
///
/// It is a *soft* ceiling — checked before the next record is framed, so one
/// record larger than the cap still enters the batch alone.
const SINGLE_TURN_READ_BATCH_BYTES: usize = 32 * 1024 * 1024;

/// Below this many framed records a batch is decoded on the calling thread.
///
/// A tiny corpus (a smoke fixture, the tail of a large one) has less decode
/// work than one fan-out costs, and the serial path is what the loader has
/// always done for it. Together with [`SINGLE_TURN_READ_BATCH_BYTES`] this is
/// the parallel gate: a corpus of long rows reaches the byte ceiling after a
/// handful of records and decodes serially.
const SINGLE_TURN_PARALLEL_MIN_ROWS: usize = 256;

/// Upper bound on the decode pool's threads.
///
/// One record's decode is a small JSON parse, so the fan-out is memory-bound
/// well before it is core-bound; past this width extra workers add allocator
/// and scheduler contention, and a small load pays the pool's startup for
/// nothing. The cap matches the dataset prepass pool's, which was measured on
/// the same 128-core hosts.
const MAX_SINGLE_TURN_DECODE_THREADS: usize = 16;

/// The bounded pool the `single_turn` decode fan-out runs on.
///
/// A dedicated pool rather than the process-wide one: the load is one burst of
/// short parses, and sizing it from the affinity mask and cgroup quota keeps a
/// CPU-limited pod from starting one worker per node core. `None` when the pool
/// could not be built **or when only one CPU is available**; the caller then
/// decodes serially. A one-worker pool is strictly more work than the serial
/// leg — the caller blocks on the hand-off and the worker does the same parse —
/// so real parallelism is the gate, as it is for `warmup_parallel`.
fn decode_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        if cpus <= 1 {
            return None;
        }
        let threads = cpus.clamp(2, MAX_SINGLE_TURN_DECODE_THREADS);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("aiperf-single-turn-decode-{index}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Rows of a `.json` source that holds one whole JSON document, in authored
/// order; `None` when the source is line-delimited or not `.json`.
///
/// Format detection accepts a whole JSON document for a `.json` path
/// (`crate::dataset::loader::read_json_document`, the probe's own decision) and
/// selects `single_turn`/`multi_turn` for it. Reading the same document here
/// keeps detection and loading in agreement; a JSONL corpus returns `None` and
/// keeps the line-wise path, so nothing that loads today changes framing.
fn whole_document_values(path: &std::path::Path) -> Result<Option<Vec<(Value, RowOrigin)>>> {
    let Some(document) = crate::dataset::loader::read_json_document(path)? else {
        return Ok(None);
    };
    // `RowOrigin::JsonPointer::path` is `Option<Arc<Path>>` so that every row a
    // reader frames from one file shares a single allocation, exactly as the
    // `FileLine` origin does below (`std::sync::Arc::from(path.as_path())`).
    let shared_path: Option<std::sync::Arc<std::path::Path>> = Some(std::sync::Arc::from(path));
    // An array element is addressed by its zero-based index; a singleton
    // document is the root itself, whose RFC 6901 pointer is the empty string.
    let pointed = match document {
        Value::Array(values) => values
            .into_iter()
            .enumerate()
            .map(|(index, value)| (value, format!("/{index}")))
            .collect(),
        other => vec![(other, String::new())],
    };
    Ok(Some(
        pointed
            .into_iter()
            .map(|(value, pointer)| {
                let origin = RowOrigin::JsonPointer {
                    path: shared_path.clone(),
                    pointer,
                };
                (value, origin)
            })
            .collect(),
    ))
}

/// Read and validate every `single_turn` row, handing the composer a typed row.
///
/// A plain JSONL file is decoded one record at a time straight into
/// [`SingleTurnRow`] (`SingleTurnRow::decode_streamed`), so a large corpus pays
/// one decode per row and never materializes a `serde_json::Value` tree for it.
/// Any record the streaming decoder does not reproduce exactly — an unknown
/// key, `type`, a media batch, a dispatch map, a non-object top level, invalid
/// UTF-8, or a decode error — is decoded through `Value` instead, which is the
/// acceptance boundary and error text the loader has always used.
///
/// Framing is serial: one `BufReader` walks the file and hands out record
/// boundaries in order. The per-record work after framing is independent, so a
/// plain file frames a bounded batch of records into one buffer and then
/// decodes that batch on the bounded decode pool. The batch output is filled in
/// file order and the batches are appended in order, so the returned rows — and
/// the first error, when one exists — are exactly the serial loop's. A read
/// failure after a batch was framed is reported only after that batch's rows
/// have been decoded, so a row error inside it still wins, as it did serially.
///
/// Every other source (inline records, in-memory bytes, Parquet) keeps the
/// whole-file reader's framing and decode unchanged, and then hands the parsed
/// row on through the typed channel.
///
/// The typed channel is what removes the second decode: the composer used to
/// re-parse each row from the `Value` the loader had already validated.
fn load_single_turn_rows(source: &DatasetSource) -> Result<Vec<RawRow>> {
    if let DatasetSource::Path(path) = source
        && !parquet::is_parquet_input(path)?
    {
        if let Some(values) = whole_document_values(path)? {
            return values
                .into_iter()
                .map(|(value, origin)| {
                    let row = SingleTurnRow::parse(value, &origin)?;
                    Ok(typed_single_turn_row(row, &origin))
                })
                .collect();
        }
        let mut lines = crate::dataset::loader::file::JsonlLines::open(path)?;
        let shared_path = std::sync::Arc::<std::path::Path>::from(path.as_path());
        let mut rows = Vec::new();
        // Sized from the first record (see the reserve below), not from the
        // corpus: one batch is `SINGLE_TURN_READ_BATCH` rows, so a narrow-row
        // corpus must not reserve the byte cap. The capacity is retained across
        // batches, so the one growth is paid once per load.
        let mut framed = Vec::new();
        let mut framed_reserved = false;
        let mut batch: Vec<FramedRecord> = Vec::new();
        let mut decoded = Vec::new();
        loop {
            framed.clear();
            batch.clear();
            let mut batch_bytes = 0_usize;
            // A read failure after records were already framed must not preempt
            // a row error among them: the batch is decoded first, then the read
            // error is reported — the order the serial loop produced.
            let mut read_error = None;
            while batch.len() < SINGLE_TURN_READ_BATCH && batch_bytes < SINGLE_TURN_READ_BATCH_BYTES
            {
                match lines.next_line_append(&mut framed) {
                    Ok(Some(record)) => {
                        if !framed_reserved {
                            // One batch is `SINGLE_TURN_READ_BATCH` records, so
                            // the first record's raw length estimates it, and the
                            // byte cap bounds the estimate for a wide-row corpus.
                            // The ceiling is soft — it is checked before the next
                            // record is framed, so a batch can exceed it by one
                            // record — hence the one-record slack. A first record
                            // at or over the cap is the whole batch, so it must
                            // not also carry the slack. A later record larger
                            // than the first only grows the buffer.
                            let estimate = if record.raw_len >= SINGLE_TURN_READ_BATCH_BYTES {
                                record.raw_len
                            } else {
                                SINGLE_TURN_READ_BATCH.saturating_mul(record.raw_len).min(
                                    SINGLE_TURN_READ_BATCH_BYTES.saturating_add(record.raw_len),
                                )
                            };
                            framed.reserve(estimate.saturating_sub(framed.len()));
                            framed_reserved = true;
                        }
                        // The buffer holds the *raw* record, so the ceiling
                        // counts that. A padded record's trimmed length would
                        // let `framed` grow past the cap unnoticed.
                        batch_bytes += record.raw_len;
                        batch.push(record);
                    }
                    Ok(None) => break,
                    Err(error) => {
                        read_error = Some(error);
                        break;
                    }
                }
            }
            if !batch.is_empty() {
                decode_single_turn_batch(&framed, &batch, &shared_path, true, &mut decoded);
                // The batch is filled in file order, so the first failure here
                // is the first failing record in file order, exactly as the
                // serial loop reported.
                for row in decoded.drain(..) {
                    rows.push(row?);
                }
            }
            if let Some(error) = read_error {
                return Err(error);
            }
            if batch.is_empty() {
                break;
            }
        }
        return Ok(rows);
    }
    crate::dataset::loaders::streamed_jsonl_rows(source)?
        .into_iter()
        .map(|row| {
            let typed = SingleTurnRow::parse_ref(&row.value, &row.origin)?;
            Ok(typed_single_turn_row(typed, &row.origin))
        })
        .collect()
}

/// Decode one framed batch of records into `decoded`, in file order.
///
/// The parallel leg is an *indexed* `par_iter`, so `collect_into_vec` fills
/// `decoded` in input order regardless of completion order. The serial leg is
/// the identical closure over `iter`, and is what a batch below
/// [`SINGLE_TURN_PARALLEL_MIN_ROWS`] (or a failed pool build, or a single-CPU
/// host) uses. `decoded` is empty on entry — the caller drains it — and both
/// arms fill it from the start.
fn decode_single_turn_batch(
    framed: &[u8],
    batch: &[FramedRecord],
    shared_path: &std::sync::Arc<std::path::Path>,
    allow_parallel: bool,
    decoded: &mut Vec<Result<RawRow>>,
) {
    let decode = |record: &FramedRecord| {
        let origin = RowOrigin::FileLine {
            path: std::sync::Arc::clone(shared_path),
            line: record.line,
        };
        // `next_line_append` already trimmed the record, so this is the exact
        // slice the serial loop handed to `single_turn_row_from_line`.
        single_turn_row_from_line(&framed[record.start..record.end], &origin)
    };
    // Exact, so neither arm pays growth churn on the output vector.
    decoded.reserve(batch.len().saturating_sub(decoded.len()));
    if allow_parallel
        && batch.len() >= SINGLE_TURN_PARALLEL_MIN_ROWS
        && let Some(pool) = decode_pool()
    {
        use rayon::prelude::*;
        pool.install(|| batch.par_iter().map(decode).collect_into_vec(decoded));
        return;
    }
    decoded.extend(batch.iter().map(decode));
}

/// Decode one framed record, preferring the streaming decoder.
fn single_turn_row_from_line(line: &[u8], origin: &RowOrigin) -> Result<RawRow> {
    if let Ok(mut row) = SingleTurnRow::decode_streamed(line) {
        row.finish(origin)?;
        return Ok(typed_single_turn_row(row, origin));
    }
    // The exact pre-existing path: the whole-file reader's `Value` decode and
    // error text, then the borrowed typed parse.
    let value: Value = serde_json::from_slice(line)
        .map_err(|error| DatasetError::Validation(format!("{origin}: invalid JSON: {error}")))?;
    let row = SingleTurnRow::parse_ref(&value, origin)?;
    Ok(typed_single_turn_row(row, origin))
}

/// One loaded row whose content is the typed channel, not a decoded `Value`.
fn typed_single_turn_row(row: SingleTurnRow, origin: &RowOrigin) -> RawRow {
    RawRow {
        source_scope: None,
        value: Value::Null,
        wire: None,
        session_id: None,
        group_key: None,
        typed: Some(TypedRowPayload::SingleTurn(Box::new(row))),
        origin: origin.clone(),
    }
}

#[async_trait]
impl DatasetLoader for MultiTurnDatasetLoader {
    fn name(&self) -> &str {
        "multi_turn"
    }

    fn option_capabilities(&self) -> &'static [aiperf_core::registry::registry_option::Capability] {
        &[aiperf_core::registry::registry_option::Capability::MultiTurnDataset]
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe.value.as_ref().is_some_and(|value| {
            value
                .get("type")
                .is_none_or(|kind| kind.as_str() == Some("multi_turn"))
                && MultiTurnRow::parse_ref(value, &"probe").is_ok()
        })
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        if config
            .options
            .get("uuid_and_strip")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(DatasetError::Validation(
                "--uuid-and-strip is not supported with --custom-dataset-type multi_turn. \
                 Load-time dedup of repeated images is only implemented for the \
                 single_turn loader. Use --custom-dataset-type single_turn (with \
                 session_id-grouped rows) for cache-reuse benchmarks."
                    .into(),
            ));
        }
        if let DatasetSource::Path(path) = &config.source
            && let Some(values) = whole_document_values(path)?
        {
            let mut rows = Vec::with_capacity(values.len());
            for (value, origin) in values {
                MultiTurnRow::parse_ref(&value, &origin)?;
                rows.push(RawRow {
                    source_scope: None,
                    value,
                    wire: None,
                    session_id: None,
                    group_key: None,
                    typed: None,
                    origin,
                });
            }
            return Ok(rows);
        }
        let rows = crate::dataset::loaders::streamed_jsonl_rows(&config.source)?;
        for row in &rows {
            MultiTurnRow::parse_ref(&row.value, &row.origin)?;
        }
        Ok(rows)
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }

    fn reads_parquet(&self) -> bool {
        true
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "MultiTurnDatasetLoader",
        },
        id: "multi_turn",
        registration_order: 22,
        register: |registry| registry.register_declared(
            "multi_turn",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(MultiTurnDatasetLoader),
                ::std::sync::Arc::new(MultiTurnComposer),
            )
        ),
    }
);

impl Composer for SingleTurnComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner(
            rows,
            config,
            tokenizer,
            segments,
            programs,
            session_ids,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compose_timed(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner(
            rows,
            config,
            tokenizer,
            segments,
            programs,
            session_ids,
            timing,
        )
    }
}

impl SingleTurnComposer {
    /// Compose one-turn rows, optionally reporting the stage split.
    ///
    /// The stages are the shared state setup, the corpus gather and batch
    /// decision, and the parse/intern/accumulate loop. `compose_tokenize`
    /// measures the gather, the batch decision, and — only when the tokenizer
    /// takes the batch — the parallel count. A backend that keeps the serial
    /// path (HuggingFace, or a cold build below the amortize bound) tokenizes
    /// inline in the loop instead, so for those `compose_tokenize` is only the
    /// gather and `compose_rows_loop` carries the tokenization cost. Do not
    /// compare the two legs' `compose_tokenize` as if both contained
    /// tokenization.
    ///
    /// The loop itself is serial unless the batch and configuration admit the
    /// fan-out; when it does, `compose_group`, `compose_parse`, `compose_fanout`,
    /// and `compose_merge` split `compose_rows_loop` into its stages. Those four
    /// are absent on the serial leg, which reports the per-row aggregates
    /// (`compose_parse`, `compose_session`, `compose_turn`, `compose_intern`,
    /// `compose_finalize`) instead.
    #[allow(clippy::too_many_arguments)]
    fn compose_inner(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner_with_mode(
            rows,
            config,
            tokenizer,
            segments,
            session_ids,
            timing,
            ComposeMode::Auto,
            COMPOSE_FANOUT_MAX_THREADS,
            None,
        )
        .map(|(conversations, _)| conversations)
    }

    /// [`Self::compose_inner`] with the lowering path forced, for tests.
    ///
    /// The second element reports whether the fan-out ran, so a test that means
    /// to exercise the parallel leg fails loudly instead of silently comparing
    /// the serial loop with itself.
    #[allow(clippy::too_many_arguments)]
    fn compose_inner_with_mode(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
        mode: ComposeMode,
        workers: usize,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(Vec<Conversation>, bool)> {
        let uuid_and_strip = config
            .format_options
            .get("uuid_and_strip")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        // The fan-out gives every worker a private staging writer and its own
        // finalizer, so it is admissible only when the finalizer's sequence does
        // not depend on how many turns preceded a row, when no per-session dedup
        // pass has to see the rows in order, and when the batch is large enough
        // to repay the position pass and the serial merge.
        let fanout = match mode {
            ComposeMode::Serial => None,
            ComposeMode::Parallel | ComposeMode::Auto => {
                // A caller-supplied pool wins; otherwise the process-wide one.
                // The match (rather than `or_else`) lets the `'static` pool
                // coerce down to the caller's lifetime.
                let pool = match pool {
                    Some(pool) => Some(pool),
                    None => compose_fanout_pool(),
                };
                pool.filter(|_| !uuid_and_strip)
                    .filter(|_| config.compose_is_order_independent())
                    .filter(|_| {
                        mode == ComposeMode::Parallel || rows.len() >= COMPOSE_FANOUT_MIN_ROWS
                    })
            }
        };

        // Tokenizing each row's authored text is the dominant cost of this
        // path, and it touches only the row's own JSON — not the shared segment
        // pool or the session-id generator. Gather every authored text in row
        // order so the whole corpus can be counted as one batch, then intern the
        // results in the loop below. A backend that declines the batch keeps the
        // inline per-text count in `compose_simple_turn`.
        //
        // The batch is chosen from its combined size, not from the short-batch
        // preference alone: a cold build whose corpus repays the one-time setup
        // publishes the rank table first and then takes the parallel batch, so
        // a large first load avoids tokenizing every text serially on the
        // slow encoder. A small first load keeps the serial path.
        //
        // The total is summed with no allocation before the decision, so a
        // backend that declines the batch never pays for a gathered list it
        // would discard. Only the counts are retained for the batch path: the
        // composer reads each text's token count and never its ids, so keeping
        // the vectors would hold the whole corpus's tokens for the duration of
        // the pass.
        //
        // `row_text_counts` records how many counts each row contributes, so
        // the fan-out can hand each row its own slice of the batch instead of
        // consuming one shared iterator. The serial loop keeps the shared
        // iterator and never builds this, so a serial load pays nothing for it.
        //
        // The walk reads the row's authored text from whichever channel the
        // producer filled — the typed row the loader validated, or the raw
        // `Value` an untyped producer left — and keeps parse and compose error
        // precedence unchanged: the first failing row in file order is still the
        // error that surfaces, on either path.
        let (encoded_text, row_text_counts) = {
            let _span = timing.map(|timing| timing.span("compose_tokenize"));
            let mut row_text_counts = fanout.is_some().then(|| Vec::with_capacity(rows.len()));
            let (total_bytes, text_count) = rows.iter().fold((0_usize, 0_usize), |acc, raw| {
                let (mut bytes, mut count) = acc;
                let mut row_count = 0_u32;
                for_each_row_text(raw, |text| {
                    bytes += text.len();
                    count += 1;
                    row_count += 1;
                });
                if let Some(counts) = row_text_counts.as_mut() {
                    counts.push(row_count);
                }
                (bytes, count)
            });
            // `count_texts_in_order` divides the batch across the process-wide
            // pool, so the preparation is amortized against work the pool
            // divides and the bound scales with that width.
            let encoded_text = tokenizer
                .prepare_batch_for(total_bytes, tokenizer.count_batch_parallelism())
                .then(|| {
                    let mut text_refs = Vec::with_capacity(text_count);
                    for raw in &rows {
                        for_each_row_text(raw, |text| text_refs.push(text));
                    }
                    count_texts_in_order(tokenizer, &text_refs)
                });
            (encoded_text, row_text_counts)
        };

        // Warm before BOTH lowering paths, but keep ordinary in-order resolve
        // when local media could fail or the existing token batch already knows
        // a failure. Do not open paths, tokenize again, or report errors here:
        // the real compose loop retains parse/local/token error precedence.
        if config.media_resolver.needs_prefetch() {
            let has_local_media = rows.iter().any(row_has_local_media);
            let has_token_failure = encoded_text
                .as_ref()
                .is_some_and(|counts| counts.iter().any(token_count_blocks_prefetch));
            if has_local_media || has_token_failure {
                tracing::debug!(
                    has_local_media,
                    has_token_failure,
                    "skipping media warm-up; composition will resolve in order"
                );
            } else {
                let _span = timing.map(|timing| timing.span("prefetch_media"));
                prefetch_row_images(
                    &rows,
                    config.media_resolver.as_ref(),
                    uuid_and_strip,
                    session_ids,
                );
            }
        }

        // The fan-out builds the per-row text counts whenever it is selected.
        if let (Some(pool), Some(row_text_counts)) = (fanout, row_text_counts.as_deref()) {
            let _loop_span = timing.map(|timing| timing.span("compose_rows_loop"));
            let conversations = compose_rows_parallel(
                rows,
                config,
                tokenizer,
                segments,
                session_ids,
                encoded_text,
                row_text_counts,
                pool,
                workers,
                timing,
            )?;
            return Ok((conversations, true));
        }

        // `compose_state` opens before `compose_rows_loop` on the serial path, so
        // the shared state setup is not counted inside the loop it precedes.
        let mut state = {
            let _span = timing.map(|timing| timing.span("compose_state"));
            config.state(tokenizer, segments)?
        };
        let _loop_span = timing.map(|timing| timing.span("compose_rows_loop"));
        let mut acc = ConversationAccumulator::new();
        let mut seen_uuids = HashMap::<SessionId, std::collections::HashSet<String>>::new();
        let mut text_counts = encoded_text.map(|counts| counts.into_iter());
        for raw in rows {
            // The loader hands its validated row through the typed channel,
            // so a row is decoded once. A row from any other producer (a
            // test fixture, or a loader that keeps the generic channel)
            // still takes the generic parse.
            let mut row = {
                let _parse = timing.map(|timing| timing.span_aggregate("compose_parse"));
                match raw.typed {
                    Some(crate::dataset::loader::TypedRowPayload::SingleTurn(row)) => *row,
                    _ => SingleTurnRow::parse(raw.value, &raw.origin)?,
                }
            };
            let position = {
                let _session = timing.map(|timing| timing.span_aggregate("compose_session"));
                if uuid_and_strip {
                    // The dedup map keys by owned id, and dedup mutates the
                    // row, so this rare path resolves the id first.
                    let session_id = row
                        .session_id
                        .as_deref()
                        .filter(|session_id| !session_id.is_empty())
                        .map(SessionId::from)
                        .unwrap_or_else(|| session_ids.next_id());
                    dedup_repeated_images_inplace(
                        &mut row,
                        seen_uuids.entry(session_id.clone()).or_default(),
                    );
                    acc.ensure_conversation(session_id, &mut state, || {})?
                } else {
                    // An authored id is probed by borrowed text and only
                    // allocated when the session is first seen; a generated
                    // id is already owned.
                    match row
                        .session_id
                        .as_deref()
                        .filter(|session_id| !session_id.is_empty())
                    {
                        Some(authored) => {
                            acc.ensure_conversation_str(authored, &mut state, || {})?
                        }
                        None => {
                            acc.ensure_conversation(session_ids.next_id(), &mut state, || {})?
                        }
                    }
                }
            };
            let turn = {
                let _turn = timing.map(|timing| timing.span_aggregate("compose_turn"));
                compose_simple_turn(
                    row,
                    &mut state,
                    None,
                    text_counts
                        .as_mut()
                        .map(|counts| counts as &mut dyn Iterator<Item = Result<usize>>),
                    timing,
                )?
            };
            acc.conversations[position].turns.push(turn);
        }
        for conversation in &mut acc.conversations {
            if conversation.turns.len() > 1 {
                conversation.context_mode =
                    config.stamped_context_mode(ConversationContextMode::MessageArrayWithResponses);
            }
        }
        Ok((acc.conversations, false))
    }
}

/// How [`SingleTurnComposer`] lowers a row batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComposeMode {
    /// Fan out when the batch and configuration admit it.
    Auto,
    /// Always take the serial loop.
    ///
    /// Only tests construct it: the automatic path already keeps the serial
    /// loop whenever a gate fails, and this variant exists so a test can pin the
    /// reference leg without depending on the gates.
    #[cfg_attr(not(test), allow(dead_code))]
    Serial,
    /// Take the fan-out whenever its correctness gates pass, ignoring the batch
    /// size. Tests use it so a small corpus still exercises the parallel leg.
    Parallel,
}

/// Rows below this count stay on the serial loop.
///
/// The fan-out pays a position pass, one staging writer per worker, and a
/// serial adoption of every staged node; below this size that fixed cost is
/// larger than the interning it divides.
const COMPOSE_FANOUT_MIN_ROWS: usize = 512;

/// Staging chunk target for a worker's private content writer.
///
/// A staging writer's bytes are adopted by `Arc` and never copied, so a smaller
/// target only bounds each worker's transient buffer; the merged layout is the
/// resident writer's.
const COMPOSE_STAGING_CHUNK_TARGET_BYTES: usize = 128 * 1024;

/// Upper bound on the fan-out's worker count.
///
/// Interning is memory-bound: every worker hashes and copies the corpus's bytes,
/// so past a point extra workers only add allocator and bandwidth contention.
/// The bound is conservative and was not swept.
const COMPOSE_FANOUT_MAX_THREADS: usize = 16;

/// The bounded pool the single-turn compose fan-out runs on.
///
/// The pool is built for any CPU count, including one. `None` only when the
/// build itself fails; the caller then keeps the serial loop rather than falling
/// back to the process-wide pool. That is a degrade path, and it is the one case
/// where the published layer layout depends on the host rather than on the
/// corpus: a failed build means no `adopt_layers`, so the store has no extra
/// layers.
fn compose_fanout_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        // `available_parallelism` honors the affinity mask and cgroup CPU
        // quota, so a CPU-limited pod does not size the pool from node CPUs.
        //
        // The pool is built even for a single CPU. Whether the fan-out runs must
        // not depend on the host's CPU count: `adopt_layers` publishes one layer
        // per range and `SegmentStoreArchive` encodes that partition, so a
        // host-dependent decision would make the same dataset produce different
        // artifact bytes on different machines. The range count is a constant
        // and the pool width only decides how many ranges run at once.
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = cpus.clamp(1, COMPOSE_FANOUT_MAX_THREADS);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("aiperf-compose-{index}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// One worker's staged output.
struct StagedRange {
    /// Frozen staging store the conversations' handles refer into.
    store: aiperf_core::segment_store::LayeredSegmentStore,
    /// The worker's conversations, in conversation-position order.
    conversations: Vec<Conversation>,
}

/// A worker's failure, tagged with the original row index so the fan-out can
/// report the same error the serial loop would have.
type RangeOutcome = std::result::Result<StagedRange, (usize, DatasetError)>;

/// Lower the batch on a bounded fan-out and merge the staged content.
///
/// Each worker owns a contiguous run of conversations and a private
/// [`LayeredSegmentBuilder`]; it freezes that writer when done. The merge adopts
/// every staged layer into `segments` by `Arc` (no payload byte is copied) and
/// readdresses the conversations' handles onto the adopted owners. This is the
/// same staging-freeze-adopt mechanism the trace loaders use, not a second
/// implementation of it: `adopt_layers` is the shared merge.
///
/// Ordering is preserved by construction: conversation positions are assigned in
/// first-appearance order before the fan-out, each worker's conversations keep
/// that order, and adoption runs in worker order. Dedup is preserved too —
/// `adopt_layers` dedups across sources, so identical content staged by two
/// workers ends up as one node, exactly as the serial pass would have interned
/// it once.
#[allow(clippy::too_many_arguments)]
fn compose_rows_parallel(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
    encoded_text: Option<Vec<Result<usize>>>,
    row_text_counts: &[u32],
    pool: &rayon::ThreadPool,
    workers: usize,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<Vec<Conversation>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }

    // Parse every row on the fan-out, in row order, and stop at the first
    // failure. The serial loop never composes a row after a failing one, so the
    // rows past it are neither needed nor composed; the failure is carried out
    // and arbitrated against the first compose failure at the end, which is what
    // keeps parse and compose errors in file order relative to each other.
    let (parsed, parse_failure): (Vec<SingleTurnRow>, Option<(usize, DatasetError)>) = {
        let _parse = timing.map(|timing| timing.span("compose_parse"));
        let results: Vec<Result<SingleTurnRow>> = pool.install(|| {
            rows.into_par_iter()
                .map(|raw| match raw.typed {
                    Some(crate::dataset::loader::TypedRowPayload::SingleTurn(row)) => Ok(*row),
                    _ => SingleTurnRow::parse(raw.value, &raw.origin),
                })
                .collect()
        });
        let mut parsed = Vec::with_capacity(results.len());
        let mut failure = None;
        for (row_index, result) in results.into_iter().enumerate() {
            match result {
                Ok(row) => parsed.push(row),
                Err(error) => {
                    failure = Some((row_index, error));
                    break;
                }
            }
        }
        (parsed, failure)
    };

    // Assign each row its conversation position in first-appearance order. This
    // is the fan-out's only inherently serial step — positions are defined by
    // the order sessions first appear, and a generated id comes from a durable
    // counter — and it performs no interning, so it stays cheap relative to the
    // work it feeds.
    let (positions, session_of_position) = {
        let _group = timing.map(|timing| timing.span("compose_group"));
        let mut positions = Vec::with_capacity(parsed.len());
        let mut session_of_position: Vec<SessionId> = Vec::new();
        let mut index: HashMap<SessionId, u32> = HashMap::new();
        for row in &parsed {
            let position = match row
                .session_id
                .as_deref()
                .filter(|session_id| !session_id.is_empty())
            {
                // An authored id is probed by borrowed text and only allocated
                // when the session is first seen.
                Some(authored) => match index.get(authored).copied() {
                    Some(position) => position,
                    None => {
                        let owned = SessionId::from(authored);
                        let position = session_of_position.len() as u32;
                        index.insert(owned.clone(), position);
                        session_of_position.push(owned);
                        position
                    }
                },
                None => {
                    let owned = session_ids.next_id();
                    match index.get(owned.as_str()).copied() {
                        Some(position) => position,
                        None => {
                            let position = session_of_position.len() as u32;
                            index.insert(owned.clone(), position);
                            session_of_position.push(owned);
                            position
                        }
                    }
                }
            };
            positions.push(position);
        }
        (positions, session_of_position)
    };

    let conversation_count = session_of_position.len();
    if conversation_count == 0 {
        // Every row failed to parse, so there is nothing to compose and the
        // parse failure is the only outcome.
        if let Some((_, error)) = parse_failure {
            return Err(error);
        }
        return Ok(Vec::new());
    }

    // Parsing stops at the first failure, so the parsed rows are a prefix of the
    // file-order rows. The batch counts, by contrast, cover every row: they were
    // gathered before parsing. Every bound on the counts below is therefore
    // expressed against the parsed prefix — `ordered_text_counts` has one entry
    // per parsed row — never against the whole batch.

    // Group rows by position in one counting pass, then reorder the parsed rows
    // so each conversation's rows are contiguous. That is what lets one worker
    // own a conversation outright while every worker keeps a private writer.
    //
    // A corpus whose sessions never repeat — the row-oriented shape the
    // single_turn loader is normally used for — already has positions equal to
    // row indices, so the reorder is the identity and the rows move into their
    // final vector instead of being copied through a permutation. That matters:
    // the permutation holds the whole parsed corpus twice, and the corpus is
    // the load's largest allocation.
    let identity_order = positions
        .iter()
        .enumerate()
        .all(|(row_index, &position)| position as usize == row_index);
    let mut offsets = vec![0_u32; conversation_count + 1];
    for &position in &positions {
        offsets[position as usize + 1] += 1;
    }
    for index in 0..conversation_count {
        offsets[index + 1] += offsets[index];
    }
    let mut cursor = offsets[..conversation_count].to_vec();
    let mut row_order = vec![0_u32; parsed.len()];
    for (row_index, &position) in positions.iter().enumerate() {
        row_order[cursor[position as usize] as usize] = row_index as u32;
        cursor[position as usize] += 1;
    }
    drop(cursor);
    drop(positions);
    let (mut ordered, ordered_text_counts): (Vec<SingleTurnRow>, Vec<u32>) = if identity_order {
        (parsed, row_text_counts.to_vec())
    } else {
        let mut slots: Vec<Option<SingleTurnRow>> = parsed.into_iter().map(Some).collect();
        let ordered: Vec<SingleTurnRow> = row_order
            .iter()
            .map(|&row_index| {
                slots[row_index as usize].take().ok_or_else(|| {
                    DatasetError::Validation(
                        "internal composition invariant violated: the conversation row order \
                         is not a permutation of the parsed rows"
                            .to_string(),
                    )
                })
            })
            .collect::<Result<_>>()?;
        drop(slots);
        let ordered_text_counts = row_order
            .iter()
            .map(|&row_index| row_text_counts[row_index as usize])
            .collect();
        (ordered, ordered_text_counts)
    };

    // `encoded_text` is gathered in file order, but the rows have just moved
    // into conversation order. The counts must move with them: each row's
    // counts feed both the turn's `input_tokens` and the interned node's
    // token-count metadata, so handing a row another row's count would corrupt
    // the composed corpus silently.
    let encoded_text = match encoded_text {
        Some(counts) if !identity_order => {
            // Where each file-order row's counts start in the flat vector.
            let mut file_offset = Vec::with_capacity(row_text_counts.len() + 1);
            let mut next = 0_usize;
            file_offset.push(next);
            for &count in row_text_counts {
                next += count as usize;
                file_offset.push(next);
            }
            let mut slots: Vec<Option<Result<usize>>> = counts.into_iter().map(Some).collect();
            let mut ordered_counts = Vec::with_capacity(slots.len());
            for &row_index in &row_order {
                let start = file_offset[row_index as usize];
                let end = file_offset[row_index as usize + 1];
                for slot in &mut slots[start..end] {
                    ordered_counts.push(slot.take().ok_or_else(|| {
                        DatasetError::Validation(
                            "internal composition invariant violated: the batch token counts \
                             are not grouped by row in file order"
                                .to_string(),
                        )
                    })?);
                }
            }
            debug_assert_eq!(
                ordered_counts.len(),
                file_offset[ordered_text_counts.len()],
                "the reordered counts cover exactly the parsed rows"
            );
            Some(ordered_counts)
        }
        other => other,
    };

    // The range count is a pure function of the corpus and the fixed worker
    // constant, never of the host's CPU count: `adopt_layers` publishes one
    // layer per range, and a `SegmentStoreArchive` encodes the layer partition
    // and chunk numbering, so a host-dependent count would make the same
    // dataset produce different artifact bytes on different machines.
    let ranges = balanced_position_ranges(&offsets, workers);

    // Split the reordered rows and the batch counts into one slice per worker.
    // Both are in the same order, so the same lengths split both.
    let mut row_slices: Vec<&mut [SingleTurnRow]> = Vec::with_capacity(ranges.len());
    {
        let mut rest: &mut [SingleTurnRow] = &mut ordered;
        for &(start, end) in &ranges {
            let len = (offsets[end as usize] - offsets[start as usize]) as usize;
            let (head, tail) = rest.split_at_mut(len);
            row_slices.push(head);
            rest = tail;
        }
    }
    let mut batch_slots: Option<Vec<Option<Result<usize>>>> =
        encoded_text.map(|counts| counts.into_iter().map(Some).collect());
    let mut count_slices: Vec<Option<&mut [Option<Result<usize>>]>> =
        Vec::with_capacity(ranges.len());
    if let Some(slots) = batch_slots.as_mut() {
        let mut rest: &mut [Option<Result<usize>>] = slots;
        let mut row_cursor = 0_usize;
        for &(start, end) in &ranges {
            let row_len = (offsets[end as usize] - offsets[start as usize]) as usize;
            let text_len: usize = ordered_text_counts[row_cursor..row_cursor + row_len]
                .iter()
                .map(|&count| count as usize)
                .sum();
            let (head, tail) = rest.split_at_mut(text_len);
            count_slices.push(Some(head));
            rest = tail;
            row_cursor += row_len;
        }
    } else {
        count_slices.resize_with(ranges.len(), || None);
    }

    // A hosted preparation can pin construction on its caller thread. Capture
    // that policy before fan-out so each worker's finalizer uses the same
    // backend, even when its output-length RNG is currently undrawn.
    let rng_backend = aiperf_core::rng::configured_runtime_rng_backend();
    let staged: Vec<RangeOutcome> = {
        let _fanout = timing.map(|timing| timing.span("compose_fanout"));
        pool.install(|| {
            row_slices
                .into_par_iter()
                .zip(count_slices)
                .zip(ranges.par_iter().copied())
                .map(|((rows, counts), (start, end))| {
                    aiperf_core::rng::with_runtime_rng_backend(rng_backend, || {
                        compose_staged_range(
                            rows,
                            counts,
                            start,
                            end,
                            &offsets,
                            &row_order,
                            &ordered_text_counts
                                [offsets[start as usize] as usize..offsets[end as usize] as usize],
                            &session_of_position,
                            config,
                            tokenizer,
                        )
                    })
                })
                .collect()
        })
    };

    // Report the first failure in file order, exactly as the serial loop would
    // have stopped at it.
    let mut good: Vec<StagedRange> = Vec::with_capacity(staged.len());
    let mut failure: Option<(usize, DatasetError)> = None;
    for outcome in staged {
        match outcome {
            Ok(staged) => good.push(staged),
            Err((row_index, error)) => {
                if failure.as_ref().is_none_or(|(best, _)| row_index < *best) {
                    failure = Some((row_index, error));
                }
            }
        }
    }
    // Report the first failure in file order, exactly as the serial loop would
    // have stopped at it. Parse and compose failures are arbitrated by row
    // index, because the serial loop interleaves the two: a compose failure on
    // an earlier row outranks a parse failure on a later one.
    if let Some((compose_index, error)) = failure
        && parse_failure
            .as_ref()
            .is_none_or(|(parse_index, _)| compose_index < *parse_index)
    {
        return Err(error);
    }
    if let Some((_, error)) = parse_failure {
        return Err(error);
    }

    let _merge = timing.map(|timing| timing.span("compose_merge"));
    // A content fingerprint is a pure function of a node, so it leaves the
    // serial pass. Adoption itself mutates one merged accumulator and stays
    // serial; it is the fan-out's merge cost.
    let fingerprints: Vec<Vec<u64>> = pool.install(|| {
        good.par_iter()
            .map(|staged| -> Result<Vec<u64>> {
                use aiperf_core::segment_store::SegmentStore as _;
                staged
                    .store
                    .handles()
                    .map(|handle| {
                        let node = staged.store.required_node(handle)?;
                        let bytes = node
                            .bytes
                            .map(|view| staged.store.bytes(view))
                            .transpose()?;
                        Ok(segments.content_fingerprint(node.metadata, bytes))
                    })
                    .collect()
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let sources: Vec<aiperf_core::segment_store::AdoptionSource<'_>> = good
        .iter()
        .zip(&fingerprints)
        .map(
            |(staged, fingerprints)| aiperf_core::segment_store::AdoptionSource {
                store: &staged.store,
                fingerprints,
            },
        )
        .collect();
    let relocations = segments.adopt_layers(&sources)?;
    drop(sources);

    // Readdress every conversation's handles onto the adopted owners. The
    // relocation is read-only, so this runs on the same fan-out.
    let relocated: Vec<Result<Vec<Conversation>>> = pool.install(|| {
        good.into_par_iter()
            .zip(relocations)
            .map(|(staged, relocation)| -> Result<Vec<Conversation>> {
                let mut conversations = staged.conversations;
                for conversation in &mut conversations {
                    conversation.relocate_handles(&relocation)?;
                }
                Ok(conversations)
            })
            .collect()
    });

    let mut conversations = Vec::with_capacity(conversation_count);
    for range in relocated {
        conversations.extend(range?);
    }
    for conversation in &mut conversations {
        if conversation.turns.len() > 1 {
            conversation.context_mode =
                config.stamped_context_mode(ConversationContextMode::MessageArrayWithResponses);
        }
    }
    Ok(conversations)
}

/// Compose one worker's contiguous run of conversations into a private staging
/// writer, then freeze it.
#[allow(clippy::too_many_arguments)]
fn compose_staged_range(
    rows: &mut [SingleTurnRow],
    mut counts: Option<&mut [Option<Result<usize>>]>,
    position_start: u32,
    position_end: u32,
    offsets: &[u32],
    row_order: &[u32],
    row_text_counts: &[u32],
    session_of_position: &[SessionId],
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
) -> RangeOutcome {
    // `row_order` and `offsets` are global; the range's own slices are indexed
    // from zero, so translate through the range's first row.
    let row_base = offsets[position_start as usize] as usize;
    let first_row = row_order[row_base] as usize;
    let mut staging = LayeredSegmentBuilder::with_chunk_target(COMPOSE_STAGING_CHUNK_TARGET_BYTES)
        .map_err(|error| (first_row, DatasetError::from(error)))?;
    let mut state = config
        .state(tokenizer, &mut staging)
        .map_err(|error| (first_row, error))?;
    let mut conversations = Vec::with_capacity((position_end - position_start) as usize);
    // The serial loop walks rows in file order and stops at the first failure,
    // but this range walks them in conversation order: with interleaved
    // sessions, a later conversation can hold an earlier failing row than the
    // one this range met first. A failure therefore does not end the range. It
    // ends its own conversation, and the range keeps composing only rows before
    // the lowest failing row seen so far. A conversation's rows ascend in file
    // order, so every row skipped this way lies at or past the final answer,
    // and every row before it was composed, as the serial loop would have.
    let mut failure: Option<(usize, DatasetError)> = None;
    let precedes_failure = |failure: &Option<(usize, DatasetError)>, row_index: usize| {
        failure
            .as_ref()
            .is_none_or(|(failed, _)| row_index < *failed)
    };
    let mut cursor = 0_usize;
    for position in position_start..position_end {
        let row_count = (offsets[position as usize + 1] - offsets[position as usize]) as usize;
        let position_first_row = row_order[offsets[position as usize] as usize] as usize;
        let mut conversation = None;
        if precedes_failure(&failure, position_first_row) {
            match start_conversation(
                session_of_position[position as usize].clone(),
                position as usize,
                &mut state,
            ) {
                Ok(started) => conversation = Some(started),
                Err(error) => failure = Some((position_first_row, error)),
            }
        }
        for offset in 0..row_count {
            let row_index = row_order[row_base + cursor + offset] as usize;
            // Each row consumes its own slice of the batch counts, so the
            // workers never share an iterator. A skipped row still consumes
            // its slice, which keeps every later row aligned with its counts.
            let row_counts = match counts.as_mut() {
                Some(slots) => {
                    let (head, tail) = std::mem::take(slots)
                        .split_at_mut(row_text_counts[cursor + offset] as usize);
                    *slots = tail;
                    Some(head)
                }
                None => None,
            };
            if !precedes_failure(&failure, row_index) {
                conversation = None;
            }
            let Some(open) = conversation.as_mut() else {
                continue;
            };
            let row = std::mem::take(&mut rows[cursor + offset]);
            let mut text_tokens =
                row_counts.map(|counts| counts.iter_mut().filter_map(Option::take));
            let composed = compose_simple_turn(
                row,
                &mut state,
                None,
                text_tokens
                    .as_mut()
                    .map(|counts| counts as &mut dyn Iterator<Item = Result<usize>>),
                // Per-row timing aggregates take a recorder-wide lock, which
                // would serialise the fan-out; the enclosing `compose_fanout`
                // span measures this work instead.
                None,
            );
            match composed {
                Ok(turn) => open.turns.push(turn),
                Err(error) => {
                    // Only rows before the recorded failure are composed, so
                    // this failure is the lowest one so far.
                    failure = Some((row_index, error));
                    conversation = None;
                }
            }
        }
        cursor += row_count;
        if failure.is_none()
            && let Some(conversation) = conversation
        {
            conversations.push(conversation);
        }
    }
    drop(state);
    if let Some(failure) = failure {
        return Err(failure);
    }
    let store = staging
        .freeze()
        .map_err(|error| (first_row, DatasetError::from(error)))?;
    Ok(StagedRange {
        store,
        conversations,
    })
}

/// Split conversation positions into at most `workers` contiguous ranges,
/// balanced by row count.
///
/// A conversation larger than the per-range target becomes its own range and
/// cannot be merged into a neighbour, so the greedy pass can produce more ranges
/// than `workers`. The tail ranges are then merged until the count is at most
/// `workers`, which bounds the number of staging writers — and therefore the
/// number of layers `adopt_layers` publishes — by a constant rather than by the
/// corpus's conversation count.
fn balanced_position_ranges(offsets: &[u32], workers: usize) -> Vec<(u32, u32)> {
    let conversation_count = offsets.len().saturating_sub(1);
    if conversation_count == 0 {
        return Vec::new();
    }
    let workers = workers.clamp(1, conversation_count);
    let target = (offsets[conversation_count] as usize).div_ceil(workers);
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0_usize;
    while start < conversation_count {
        let mut end = start + 1;
        while end < conversation_count && (offsets[end + 1] - offsets[start]) as usize <= target {
            end += 1;
        }
        ranges.push((start as u32, end as u32));
        start = end;
    }
    // Merge the tail ranges into the `workers`-th one (`workers >= 1`).
    if ranges.len() > workers {
        let tail_end = ranges.last().map(|range| range.1);
        ranges.truncate(workers);
        if let (Some(last), Some(tail_end)) = (ranges.last_mut(), tail_end) {
            last.1 = tail_end;
        }
    }
    ranges
}

impl Composer for MultiTurnComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner(
            rows,
            config,
            tokenizer,
            segments,
            programs,
            session_ids,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compose_timed(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner(
            rows,
            config,
            tokenizer,
            segments,
            programs,
            session_ids,
            timing,
        )
    }
}

impl MultiTurnComposer {
    /// Compose multi-turn rows, optionally reporting the stage split.
    ///
    /// The stages mirror [`SingleTurnComposer::compose_inner`]: shared state
    /// setup, the corpus gather and batch decision, and the serial
    /// parse/intern/accumulate loop. `compose_tokenize` measures the gather,
    /// the batch decision, and — only when the tokenizer takes the batch — the
    /// parallel count. A backend that keeps the serial path (HuggingFace, or a
    /// cold build below the amortize bound) tokenizes inline in the loop
    /// instead, so for those `compose_tokenize` is only the gather and
    /// `compose_rows_loop` carries the tokenization cost.
    #[allow(clippy::too_many_arguments)]
    fn compose_inner(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        let mut state = {
            let _span = timing.map(|timing| timing.span("compose_state"));
            config.state(tokenizer, segments)?
        };
        let mut acc = ConversationAccumulator::new();
        // `--inter-turn-delay-cap-seconds` clamps every turn's recorded
        // delay, matching the oracle's `DelayCapTracker` built in
        // `MultiTurnDatasetLoader.__init__` and applied in `_build_turn`;
        // the single_turn composer has no tracker. The tracker also carries
        // the always-on uncapped-huge-delay warning and per-compose
        // summaries.
        let mut delay_cap = DelayCapTracker::new(
            format_option_f64(config, "inter_turn_delay_cap_seconds")?
                .map(|seconds| seconds * 1000.0),
        );
        // A leading authored `system` turn eligible for hoisting is held here
        // (not yet interned) until the NEXT turn of its session decides its
        // fate: a following non-system turn commits the hoist into
        // `conversation.system`; a second consecutive leading `system` turn, or
        // no further turn at all, un-hoists it back to a normal dispatched turn
        // under the leading-system-turn hoisting rules. Endpoint formatting
        // follows each target's phase-independent merge; hoisting is a
        // separate composer decision.
        // Deferring avoids interning and rewriting the stored context later.
        // Indexed by conversation position.
        let mut pending_system = Vec::<Option<PendingSystemTurn>>::new();

        // Tokenizing each authored turn's text is the dominant cost of this
        // path, and it touches only the row's own JSON — not the shared segment
        // pool or the session-id generator. Gather every authored text so the
        // whole corpus can be counted as one batch, then intern the results in
        // the serial pass below. A backend that declines the batch keeps the
        // inline per-text count in `compose_simple_turn`.
        //
        // The counts are keyed by `(row, turn)` rather than consumed in
        // traversal order, because the leading-`system` hoist composes a
        // deferred turn later — after the session's next turn, or after every
        // other row when it is flushed — so a flat in-order list would hand one
        // turn's count to a different turn and silently change the benchmark's
        // input lengths.
        let mut batch_counts = {
            let _span = timing.map(|timing| timing.span("compose_tokenize"));
            // The joined hoist text is only tokenized when the hoist can run;
            // otherwise a `system` turn is composed as an ordinary turn and
            // counting the join too would tokenize its text twice for nothing.
            let hoist = state.config.hoist_leading_system_message;
            let total_bytes = multi_turn_batch_bytes(&rows, hoist);
            // `count_multi_turn_batch` hands the whole corpus to
            // `count_texts_in_order`, which divides it across the process-wide
            // pool, so the bound scales with that width.
            tokenizer
                .prepare_batch_for(total_bytes, tokenizer.count_batch_parallelism())
                .then(|| count_multi_turn_batch(tokenizer, &rows, hoist))
        };

        // Preserve the real loop's error authority, including deferred system
        // turns: a suspect batch stays cold instead of running a second compose.
        if config.media_resolver.needs_prefetch() {
            let has_local_media = rows
                .iter()
                .any(|raw| raw_turns(&raw.value).any(raw_has_local_media));
            let has_token_failure = batch_counts.as_ref().is_some_and(|rows| {
                rows.iter().flatten().any(|turn| {
                    turn.normal
                        .iter()
                        .chain(turn.hoist.iter())
                        .any(token_count_blocks_prefetch)
                })
            });
            if has_local_media || has_token_failure {
                tracing::debug!(
                    has_local_media,
                    has_token_failure,
                    "skipping media warm-up; composition will resolve in order"
                );
            } else {
                let _span = timing.map(|timing| timing.span("prefetch_media"));
                prefetch_multi_turn_images(&rows, config.media_resolver.as_ref());
            }
        }

        {
            let _span = timing.map(|timing| timing.span("compose_rows_loop"));
            for (row_index, raw) in rows.into_iter().enumerate() {
                let row = MultiTurnRow::parse(raw.value, &raw.origin)?;
                // Probe an authored id by borrowed text so a repeated session
                // does not allocate an owned id per row; a generated id is
                // already owned.
                let position = match row
                    .session_id
                    .as_deref()
                    .filter(|session_id| !session_id.is_empty())
                {
                    Some(authored) => acc.ensure_conversation_str(authored, &mut state, || {
                        pending_system.push(None)
                    })?,
                    None => acc.ensure_conversation(session_ids.next_id(), &mut state, || {
                        pending_system.push(None)
                    })?,
                };
                for (turn_index, authored_turn) in row.turns.into_iter().enumerate() {
                    let mut counts = batch_counts
                        .as_mut()
                        .map(|rows| std::mem::take(&mut rows[row_index][turn_index]))
                        .unwrap_or_default();
                    if state.config.hoist_leading_system_message {
                        if let Some(mut pending) = pending_system[position].take() {
                            // A leading system turn is deferred; this turn resolves it.
                            if authored_turn.role.as_deref() == Some("system") {
                                // Second consecutive leading system turn: un-hoist the
                                // deferred one as a normal turn, then fall through so
                                // this one dispatches normally too.
                                let mut normal = pending.counts.take_normal();
                                let turn = compose_simple_turn(
                                    pending.row,
                                    &mut state,
                                    Some(&mut delay_cap),
                                    normal.as_mut().map(|counts| {
                                        counts as &mut dyn Iterator<Item = Result<usize>>
                                    }),
                                    timing,
                                )?;
                                acc.conversations[position].turns.push(turn);
                            } else {
                                // Commit the hoist: intern the deferred system text at
                                // the conversation level, then fall through to dispatch
                                // this (non-system) turn normally.
                                let hoist = pending.counts.take_hoist_count();
                                commit_system_hoist(
                                    &mut acc.conversations[position],
                                    &pending.row,
                                    &mut state,
                                    hoist,
                                )?;
                            }
                        } else if acc.conversations[position].turns.is_empty()
                            && acc.conversations[position].system.is_none()
                            && hoistable_system_text(&authored_turn).is_some()
                        {
                            // Defer this leading, text-only system turn.
                            pending_system[position] = Some(PendingSystemTurn {
                                row: authored_turn,
                                counts,
                            });
                            continue;
                        }
                    }
                    let mut normal = counts.take_normal();
                    let turn = compose_simple_turn(
                        authored_turn,
                        &mut state,
                        Some(&mut delay_cap),
                        normal
                            .as_mut()
                            .map(|counts| counts as &mut dyn Iterator<Item = Result<usize>>),
                        timing,
                    )?;
                    acc.conversations[position].turns.push(turn);
                }
            }

            // Flush any still-deferred leading system turn: it was the session's only
            // turn, so a conversation-level system message would leave it
            // undispatchable. Restore it as a normal turn (pre-hoist behavior).
            // Indexes the parallel arrays (`pending_system`,
            // `acc.conversations`) by the same position, so a range loop is required.
            #[allow(clippy::needless_range_loop)]
            for position in 0..acc.conversations.len() {
                if let Some(mut pending) = pending_system[position].take() {
                    let mut normal = pending.counts.take_normal();
                    let turn = compose_simple_turn(
                        pending.row,
                        &mut state,
                        Some(&mut delay_cap),
                        normal
                            .as_mut()
                            .map(|counts| counts as &mut dyn Iterator<Item = Result<usize>>),
                        timing,
                    )?;
                    acc.conversations[position].turns.push(turn);
                }
            }
        }
        delay_cap.log_summary();
        Ok(acc.conversations)
    }
}

/// A leading `system` turn held back until the next turn of its session decides
/// whether it becomes the conversation-level system message.
struct PendingSystemTurn {
    row: SingleTurnRow,
    /// Batch-counted token counts for `row`, empty when the tokenizer kept the
    /// serial path.
    counts: TurnTextCounts,
}

/// Batch-counted token counts for one authored turn of a multi-turn row.
///
/// Keyed by the turn's `(row, turn)` position, not consumed in traversal order:
/// the leading-`system` hoist defers a turn and composes it when the session's
/// next turn arrives — or flushes it after every other row — so a flat in-order
/// list would hand one turn's count to another.
#[derive(Debug, Default)]
struct TurnTextCounts {
    /// Counts for the turn's authored texts, in [`append_modality`] order.
    normal: Vec<Result<usize>>,
    /// Count for the joined text [`commit_system_hoist`] interns. `None` when
    /// the joined text is the turn's only authored text — `normal` already
    /// holds its count — or when the batch was not taken.
    hoist: Option<Result<usize>>,
}

impl TurnTextCounts {
    /// The iterator [`append_modality`] consumes, or `None` to count inline.
    fn take_normal(&mut self) -> Option<std::vec::IntoIter<Result<usize>>> {
        (!self.normal.is_empty()).then(|| std::mem::take(&mut self.normal).into_iter())
    }

    /// The batch count for the joined hoist text, when one was measured.
    ///
    /// `None` sends [`commit_system_hoist`] to its serial `encode` fallback.
    fn take_hoist_count(&mut self) -> Option<Result<usize>> {
        match self.hoist.take() {
            Some(count) => Some(count),
            // The joined text is the turn's only authored text, so the normal
            // count already measures it.
            None if self.normal.len() == 1 => Some(self.normal.remove(0)),
            None => None,
        }
    }
}

/// Plain text of a leading authored `system` turn eligible for hoisting into
/// `conversation.system`, or `None` when the row does not qualify. Mirrors the
/// guard in Python `MultiTurnDatasetLoader._try_hoist_system_message`: role is
/// `system`, text only (no image/audio/video, no raw token ids), and no
/// dispatch-time metadata (`timestamp`, `delay`, `output_length`, `extra`) —
/// a conversation-level system message has no turn to carry those, so a system
/// turn that sets any of them falls through to normal handling rather than
/// silently dropping it.
fn hoistable_system_text(row: &SingleTurnRow) -> Option<String> {
    if row.role.as_deref() != Some("system")
        || row.timestamp.is_some()
        || row.delay.is_some()
        || row.output_length.is_some()
        || row.extra.is_some()
        || row.raw_token_ids.is_some()
        || row.image.is_some()
        || row.images.is_some()
        || row.audio.is_some()
        || row.audios.is_some()
        || row.video.is_some()
        || row.videos.is_some()
    {
        return None;
    }
    let mut parts = Vec::<String>::new();
    if let Some(text) = &row.text {
        parts.push(text.clone());
    }
    match &row.texts {
        Some(AuthoredBatch::Strings(strings)) => parts.extend(strings.iter().cloned()),
        Some(AuthoredBatch::Groups(groups)) => {
            for group in groups {
                parts.extend(group.contents.iter().cloned());
            }
        }
        None => {}
    }
    let text = parts.join("\n");
    (!text.is_empty()).then_some(text)
}

/// Intern a deferred leading system turn's text as the conversation-level system
/// message, mirroring how `start_conversation` interns `shared_system_prompt`.
/// Program lowering places the resulting system context before authored turns.
///
/// `precomputed_tokens` carries the batch count for the joined text; `None`
/// falls back to a serial `encode`, which yields the same count.
fn commit_system_hoist(
    conversation: &mut Conversation,
    row: &SingleTurnRow,
    state: &mut ComposeState<'_>,
    precomputed_tokens: Option<Result<usize>>,
) -> Result<()> {
    let text = hoistable_system_text(row).ok_or_else(|| {
        DatasetError::Validation(
            "internal composition invariant violated: a system hoist was committed for a \
             turn without hoistable system text"
                .to_string(),
        )
    })?;
    let token_count = match precomputed_tokens {
        Some(count) => count?,
        None => state.tokenizer.count(&text)?,
    };
    // `text` is an owned `String` and therefore already valid UTF-8; the
    // byte-taking entry point would re-validate it and copy it into a `Bytes`
    // only to hand the bytes straight back.
    let handle = state.segments.intern_text_str(
        "system",
        &text,
        u32::try_from(token_count).map_err(|_| {
            crate::dataset::error::DatasetError::Validation("text token count exceeds u32".into())
        })?,
    )?;
    conversation.system = Some(handle);
    Ok(())
}

/// Per-session conversation accumulator shared by the single- and multi-turn
/// composers.
///
/// Both composers grow one conversation per distinct session id, indexed through
/// `positions`. Content nodes themselves carry no conversation ancestry.
struct ConversationAccumulator {
    /// Growing conversations, one per session position.
    conversations: Vec<Conversation>,
    /// Session id to its position in `conversations`.
    positions: HashMap<SessionId, usize>,
}

impl ConversationAccumulator {
    /// An empty accumulator.
    fn new() -> Self {
        Self {
            conversations: Vec::new(),
            positions: HashMap::new(),
        }
    }

    /// Return the position of `session_id`'s conversation, starting a new one the
    /// first time a session is seen. `on_new` runs exactly once per created
    /// conversation, letting a caller extend its own parallel per-conversation
    /// array (e.g. the multi-turn `pending_system`) in lockstep with this one.
    ///
    /// The position index is probed through the entry API so a first-seen
    /// session hashes its id once, not once for the lookup and again for the
    /// insert. The id is cloned into the conversation with a refcount bump.
    fn ensure_conversation(
        &mut self,
        session_id: SessionId,
        state: &mut ComposeState<'_>,
        on_new: impl FnOnce(),
    ) -> Result<usize> {
        match self.positions.entry(session_id) {
            std::collections::hash_map::Entry::Occupied(entry) => Ok(*entry.get()),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let position = self.conversations.len();
                let conversation = start_conversation(entry.key().clone(), position, state)?;
                self.conversations.push(conversation);
                entry.insert(position);
                on_new();
                Ok(position)
            }
        }
    }

    /// [`Self::ensure_conversation`] for an authored session id still owned by
    /// the row.
    ///
    /// A repeated session is resolved without allocating an owned id: the
    /// index is probed by borrowed text, and the `SessionId` is built only when
    /// the session is first seen. A row-oriented corpus still allocates one id
    /// per conversation; a multi-turn corpus stops allocating one per turn.
    fn ensure_conversation_str(
        &mut self,
        session_id: &str,
        state: &mut ComposeState<'_>,
        on_new: impl FnOnce(),
    ) -> Result<usize> {
        if let Some(position) = self.positions.get(session_id).copied() {
            return Ok(position);
        }
        let owned = SessionId::from(session_id);
        let position = self.conversations.len();
        let conversation = start_conversation(owned.clone(), position, state)?;
        self.conversations.push(conversation);
        self.positions.insert(owned, position);
        on_new();
        Ok(position)
    }
}

fn start_conversation(
    session_id: SessionId,
    position: usize,
    state: &mut ComposeState<'_>,
) -> Result<Conversation> {
    let mut conversation = Conversation::new(session_id);
    if state.config.requires_raw_token_ids {
        conversation.context_mode = state
            .config
            .stamped_context_mode(state.config.default_context_mode);
    }
    if let Some(system) = &state.config.shared_system_prompt {
        let tokens = state.tokenizer.encode(system)?;
        // `system` is a `String` from the config and therefore already valid
        // UTF-8; the byte-taking entry point would re-validate it and copy it
        // into a `Bytes` only to hand the bytes straight back.
        let handle = state.segments.intern_text_str(
            "system",
            system,
            u32::try_from(tokens.len()).map_err(|_| {
                crate::dataset::error::DatasetError::Validation(
                    "text token count exceeds u32".into(),
                )
            })?,
        )?;
        conversation.system = Some(handle);
    }
    if !state.config.user_context_prompts.is_empty() {
        let context = state
            .config
            .user_context_prompts
            .get(position)
            .ok_or_else(|| {
                DatasetError::Validation(format!(
                    "missing user context prompt for conversation index {position}"
                ))
            })?;
        let tokens = state.tokenizer.encode(context)?;
        // `context` is a `String` from the config and therefore already valid
        // UTF-8; the byte-taking entry point would re-validate it and copy it
        // into a `Bytes` only to hand the bytes straight back.
        let handle = state.segments.intern_text_str(
            "user",
            context,
            u32::try_from(tokens.len()).map_err(|_| {
                crate::dataset::error::DatasetError::Validation(
                    "text token count exceeds u32".into(),
                )
            })?,
        )?;
        conversation.user_context = Some(handle);
    }
    Ok(conversation)
}

/// Visit the ordered text contents a single-turn row will intern, read from its
/// raw JSON value before typed validation.
///
/// Mirrors [`append_modality`]'s selection exactly: a present non-null `text`
/// wins over `texts`; otherwise `texts` contributes its strings, or each
/// group's contents in order. Reading the raw value (rather than the parsed row)
/// lets the batch count run before the serial parse/compose pass, so row
/// validation and composition errors keep their original precedence. For any
/// row that parses successfully the visited list is exactly the list
/// `append_modality` consumes, so the precomputed counts stay aligned with the
/// turn they belong to.
///
/// Visiting rather than returning a `Vec` lets the caller sum the corpus size
/// with no allocation before deciding whether to gather it.
fn for_each_raw_text<'a>(value: &'a Value, mut visit: impl FnMut(&'a str)) {
    if let Some(text) = value.get("text").and_then(Value::as_str) {
        visit(text);
        return;
    }
    let Some(texts) = value.get("texts").and_then(Value::as_array) else {
        return;
    };
    for entry in texts {
        if let Some(text) = entry.as_str() {
            visit(text);
        } else if let Some(group_contents) = entry
            .as_object()
            .and_then(|group| group.get("contents"))
            .and_then(Value::as_array)
        {
            for text in group_contents.iter().filter_map(Value::as_str) {
                visit(text);
            }
        }
    }
}

/// Visit one loaded row's authored text, from whichever channel it carries.
///
/// A `single_turn` loader hands its validated row through the typed channel and
/// keeps no `Value`, so the batch prepass must read the text from that row.
/// [`for_each_row_text`] visits exactly what [`append_modality`] consumes for
/// the typed row — a present `text` wins, otherwise `texts` contributes its
/// strings or each group's contents in order — so the precomputed counts stay
/// aligned with the turn they belong to. Any other row keeps the raw-value walk.
fn for_each_row_text<'a>(row: &'a RawRow, mut visit: impl FnMut(&'a str)) {
    let Some(TypedRowPayload::SingleTurn(typed)) = &row.typed else {
        for_each_raw_text(&row.value, visit);
        return;
    };
    if let Some(text) = typed.text.as_deref() {
        visit(text);
        return;
    }
    match &typed.texts {
        Some(AuthoredBatch::Strings(values)) => {
            for value in values {
                visit(value);
            }
        }
        Some(AuthoredBatch::Groups(groups)) => {
            for group in groups {
                for value in &group.contents {
                    visit(value);
                }
            }
        }
        None => {}
    }
}

/// A precomputed count that the real compose pass cannot consume successfully.
/// Inspect only: returning it here would change error precedence.
fn token_count_blocks_prefetch(count: &Result<usize>) -> bool {
    match count {
        Err(_) => true,
        Ok(count) => u32::try_from(*count).is_err(),
    }
}

/// Conservative local-media gate, not a path validator. No filesystem access,
/// parsing, encoding, or resolver call occurs here; the original path-opening
/// boundary and error order stay in composition. Hidden/stripped fields may
/// decline warming unnecessarily, which is safer than speculative suffix I/O.
fn row_has_local_media(raw: &RawRow) -> bool {
    let Some(TypedRowPayload::SingleTurn(row)) = &raw.typed else {
        return raw_has_local_media(&raw.value);
    };
    [
        row.image.as_deref(),
        row.audio.as_deref(),
        row.video.as_deref(),
    ]
    .into_iter()
    .flatten()
    .any(is_local_media_candidate)
        || [
            row.images.as_ref(),
            row.audios.as_ref(),
            row.videos.as_ref(),
        ]
        .into_iter()
        .flatten()
        .any(|batch| match batch {
            AuthoredBatch::Strings(contents) => contents
                .iter()
                .any(|content| is_local_media_candidate(content)),
            AuthoredBatch::Groups(groups) => groups.iter().any(|group| {
                group
                    .contents
                    .iter()
                    .any(|content| is_local_media_candidate(content))
            }),
        })
}

/// Raw-channel superset of local references; it need not repeat singular-wins
/// or UUID stripping because a false positive only retains ordinary resolution.
fn raw_has_local_media(value: &Value) -> bool {
    for field in ["image", "audio", "video"] {
        if value
            .get(field)
            .and_then(Value::as_str)
            .is_some_and(is_local_media_candidate)
        {
            return true;
        }
    }
    for field in ["images", "audios", "videos"] {
        let Some(entries) = value.get(field).and_then(Value::as_array) else {
            continue;
        };
        for entry in entries {
            if entry.as_str().is_some_and(is_local_media_candidate) {
                return true;
            }
            if entry
                .get("contents")
                .and_then(Value::as_array)
                .is_some_and(|contents| {
                    contents
                        .iter()
                        .filter_map(Value::as_str)
                        .any(is_local_media_candidate)
                })
            {
                return true;
            }
        }
    }
    false
}

/// Treat every nonempty non-URL media reference as potentially local, including
/// embedded values. The conservative fallback avoids duplicating the resolver's
/// modality-specific encoding rules and never opens a path.
fn is_local_media_candidate(content: &str) -> bool {
    !content.is_empty() && !content.contains("://")
}

/// Visit one loaded row's authored image references, from whichever channel it
/// carries.
///
/// Mirrors [`append_modality`]'s singular-wins selection for the image field, so
/// the prefetch pass sees exactly the references composition will resolve: a
/// present `image` wins, otherwise `images` contributes its strings or each
/// group's contents in order.
fn for_each_row_image<'a>(row: &'a RawRow, visit: impl FnMut(&'a str)) {
    let Some(TypedRowPayload::SingleTurn(typed)) = &row.typed else {
        for_each_raw_image(&row.value, visit);
        return;
    };
    for_each_typed_image(typed, visit);
}

/// The image fields that composition selects from a parsed single turn.
fn for_each_typed_image<'a>(typed: &'a SingleTurnRow, mut visit: impl FnMut(&'a str)) {
    if let Some(image) = typed.image.as_deref() {
        visit(image);
        return;
    }
    match &typed.images {
        Some(AuthoredBatch::Strings(values)) => {
            for value in values {
                visit(value);
            }
        }
        Some(AuthoredBatch::Groups(groups)) => {
            for group in groups {
                for value in &group.contents {
                    visit(value);
                }
            }
        }
        None => {}
    }
}

/// Visit the authored image references of one raw row value.
///
/// Mirrors [`for_each_raw_text`] for the image field: a present `image` wins,
/// otherwise `images` contributes its strings or each group's contents.
fn for_each_raw_image<'a>(value: &'a Value, mut visit: impl FnMut(&'a str)) {
    if let Some(image) = value.get("image").and_then(Value::as_str) {
        visit(image);
        return;
    }
    let Some(images) = value.get("images").and_then(Value::as_array) else {
        return;
    };
    for entry in images {
        if let Some(image) = entry.as_str() {
            visit(image);
        } else if let Some(group_contents) = entry
            .as_object()
            .and_then(|group| group.get("contents"))
            .and_then(Value::as_array)
        {
            for image in group_contents.iter().filter_map(Value::as_str) {
                visit(image);
            }
        }
    }
}

/// Warm images selected by composition; empty UUID-only references never resolve.
///
/// The rare stripping path clones a parsed row and runs the authoritative
/// mutation once on the clone. This avoids a second UUID-rule implementation,
/// including grouped UUID bookkeeping when a falsy singular image wins.
fn prefetch_row_images(
    rows: &[RawRow],
    resolver: &dyn MediaResolver,
    uuid_and_strip: bool,
    session_ids: &SessionIdGenerator,
) {
    if uuid_and_strip {
        // Generated names share the authored namespace. Preview the same IDs
        // without consuming the real generator, including its window offset.
        let mut session_ids = session_ids.clone();
        let mut seen = HashMap::<SessionId, std::collections::HashSet<String>>::new();
        let mut images = Vec::new();
        for raw in rows {
            let mut row = match &raw.typed {
                Some(TypedRowPayload::SingleTurn(row)) => (**row).clone(),
                _ => match SingleTurnRow::parse_ref(&raw.value, &raw.origin) {
                    Ok(row) => row,
                    // Composition retains authority over this parse error.
                    Err(_) => break,
                },
            };
            let session_id = row
                .session_id
                .as_deref()
                .filter(|session_id| !session_id.is_empty())
                .map(SessionId::from)
                .unwrap_or_else(|| session_ids.next_id());
            dedup_repeated_images_inplace(&mut row, seen.entry(session_id).or_default());
            for_each_typed_image(&row, |image| {
                if !image.is_empty() {
                    images.push(image.to_string());
                }
            });
        }
        let references: Vec<&str> = images.iter().map(String::as_str).collect();
        if !references.is_empty() {
            resolver.prefetch(&references);
        }
        return;
    }
    let mut images = Vec::new();
    for raw in rows {
        for_each_row_image(raw, |image| {
            if !image.is_empty() {
                images.push(image);
            }
        });
    }
    if !images.is_empty() {
        resolver.prefetch(&images);
    }
}

/// [`prefetch_row_images`] for multi-turn rows: every authored turn's images.
fn prefetch_multi_turn_images(rows: &[RawRow], resolver: &dyn MediaResolver) {
    let mut images = Vec::new();
    for raw in rows {
        for turn in raw_turns(&raw.value) {
            for_each_raw_image(turn, |image| {
                if !image.is_empty() {
                    images.push(image);
                }
            });
        }
    }
    if !images.is_empty() {
        resolver.prefetch(&images);
    }
}

/// Iterate the authored turn objects of a multi-turn row's raw JSON.
///
/// A row whose `turns` is absent or not an array yields nothing here and is
/// rejected by [`MultiTurnRow::parse`] in the serial pass, so the batch prepass
/// never turns a shape error into a count error.
fn raw_turns(value: &Value) -> impl Iterator<Item = &Value> {
    value
        .get("turns")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// Visit the authored text parts [`hoistable_system_text`] joins for a turn.
///
/// Unlike [`for_each_raw_text`], which mirrors [`append_modality`]'s
/// singular-wins selection, this visits `text` *and* every `texts` part: the
/// hoisted system message concatenates both fields.
fn for_each_hoist_part<'a>(value: &'a Value, mut visit: impl FnMut(&'a str)) {
    if let Some(text) = value.get("text").and_then(Value::as_str) {
        visit(text);
    }
    let Some(texts) = value.get("texts").and_then(Value::as_array) else {
        return;
    };
    for entry in texts {
        if let Some(text) = entry.as_str() {
            visit(text);
        } else if let Some(group_contents) = entry
            .as_object()
            .and_then(|group| group.get("contents"))
            .and_then(Value::as_array)
        {
            for text in group_contents.iter().filter_map(Value::as_str) {
                visit(text);
            }
        }
    }
}

/// The joined text [`commit_system_hoist`] interns for a `system` turn, built
/// from the raw JSON exactly as [`hoistable_system_text`] builds it from the
/// parsed row.
///
/// `None` for a non-`system` turn or an empty join. A `system` turn that carries
/// media or dispatch metadata is counted here but never hoisted — the parsed
/// guard rejects it and the turn takes its normal counts instead — so the extra
/// count is simply unused.
fn raw_hoist_text(value: &Value) -> Option<String> {
    if value.get("role").and_then(Value::as_str) != Some("system") {
        return None;
    }
    let mut parts = Vec::<&str>::new();
    for_each_hoist_part(value, |text| parts.push(text));
    let text = parts.join("\n");
    (!text.is_empty()).then_some(text)
}

/// Byte length of [`raw_hoist_text`]'s join, computed without building it.
fn raw_hoist_text_len(value: &Value) -> usize {
    if value.get("role").and_then(Value::as_str) != Some("system") {
        return 0;
    }
    let mut bytes = 0_usize;
    let mut parts = 0_usize;
    for_each_hoist_part(value, |text| {
        bytes += text.len();
        parts += 1;
    });
    // One newline separates each pair of parts.
    bytes + parts.saturating_sub(1)
}

/// Total authored text bytes a multi-turn corpus will tokenize.
///
/// Summed with no allocation before the batch decision, so a backend that
/// declines the batch never pays for a gathered list it would discard. With
/// `hoist`, a `system` turn also contributes the joined text
/// [`commit_system_hoist`] may intern, which the batch counts; the total may
/// overstate by that turn's text when the joined text is the turn's only
/// authored text and its count is reused. [`TextTokenizer::prepare_batch_for`]
/// treats the total as approximate.
fn multi_turn_batch_bytes(rows: &[RawRow], hoist: bool) -> usize {
    let mut total = 0_usize;
    for raw in rows {
        for turn in raw_turns(&raw.value) {
            for_each_raw_text(turn, |text| total += text.len());
            if hoist {
                total += raw_hoist_text_len(turn);
            }
        }
    }
    total
}

/// Where one authored turn's counts land in the flat batch result.
struct TurnBatchLayout {
    /// Authored texts this turn contributes, in [`append_modality`] order.
    normal_len: usize,
    /// Whether the joined hoist text is counted separately from `normal`.
    has_hoist: bool,
}

/// Batch-count every authored text a multi-turn corpus will tokenize.
///
/// Returns counts keyed by `[row][turn]`, in corpus order. The caller reads them
/// by position rather than in traversal order, so the deferred leading `system`
/// turn — composed after the session's next turn, or flushed after every other
/// row — still reads its own counts.
///
/// `hoist` is the hoist configuration: without it no joined system text is
/// counted, because no turn will be hoisted.
#[expect(
    clippy::expect_used,
    reason = "invariant: `joined` and the flat count batch are built from the same turn traversal, one slot per turn and one hoist count per has_hoist turn"
)]
fn count_multi_turn_batch(
    tokenizer: &dyn TextTokenizer,
    rows: &[RawRow],
    hoist: bool,
) -> Vec<Vec<TurnTextCounts>> {
    // The joined `system` texts are owned, so they are built first and stay
    // alive while the flat batch borrows them. One slot per authored turn.
    let mut joined = Vec::<Option<String>>::new();
    let mut layout = Vec::<Vec<TurnBatchLayout>>::new();
    for raw in rows {
        let mut row_layout = Vec::new();
        for turn in raw_turns(&raw.value) {
            let mut normal_len = 0_usize;
            let mut normal_first = None::<&str>;
            for_each_raw_text(turn, |text| {
                normal_len += 1;
                if normal_first.is_none() {
                    normal_first = Some(text);
                }
            });
            let joined_text = hoist.then(|| raw_hoist_text(turn)).flatten();
            // Reuse the normal count when the joined text is the turn's only
            // authored text: joining one part adds no separator, so both
            // measure the same string.
            let has_hoist = match joined_text.as_deref() {
                Some(text) => !(normal_len == 1 && normal_first == Some(text)),
                None => false,
            };
            joined.push(joined_text);
            row_layout.push(TurnBatchLayout {
                normal_len,
                has_hoist,
            });
        }
        layout.push(row_layout);
    }

    let mut texts = Vec::<&str>::new();
    let mut joined_slots = joined.iter();
    for (row_index, raw) in rows.iter().enumerate() {
        for (turn_index, turn) in raw_turns(&raw.value).enumerate() {
            for_each_raw_text(turn, |text| texts.push(text));
            // `joined` is flat in the same traversal order as the turns above.
            let slot = joined_slots
                .next()
                .expect("one joined slot per authored turn");
            if layout[row_index][turn_index].has_hoist {
                texts.push(
                    slot.as_deref()
                        .expect("has_hoist implies a joined system text"),
                );
            }
        }
    }
    let counted = count_texts_in_order(tokenizer, &texts);
    drop(texts);

    // Each turn's block is contiguous — its normal counts, then its hoist
    // count — so the flat result splits back out in the same order.
    let mut counted = counted.into_iter();
    let mut counts = Vec::with_capacity(layout.len());
    for row_layout in layout {
        let mut row = Vec::with_capacity(row_layout.len());
        for turn in row_layout {
            let normal = counted.by_ref().take(turn.normal_len).collect();
            let hoist = turn
                .has_hoist
                .then(|| counted.next().expect("one hoist count per has_hoist turn"));
            row.push(TurnTextCounts { normal, hoist });
        }
        counts.push(row);
    }
    counts
}

/// Compose one turn from a validated row. `delay_cap` is the multi_turn
/// path's per-compose tracker; the single_turn path passes `None` and
/// keeps authored delays raw.
///
/// `precomputed_text` carries the batch-counted token counts for this row's
/// authored text, in the order [`append_modality`] consumes them. It is `None`
/// on paths that still tokenize inline; a missing entry falls back to a single
/// [`TextTokenizer::count`] so the produced token count is never wrong.
fn compose_simple_turn(
    mut row: SingleTurnRow,
    state: &mut ComposeState<'_>,
    delay_cap: Option<&mut DelayCapTracker>,
    precomputed_text: Option<&mut dyn Iterator<Item = Result<usize>>>,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<Turn> {
    let sampling_max_tokens = if state.config.requires_raw_token_ids {
        token_native_sampling_max_tokens(row.extra.as_ref())?
    } else {
        row.extra
            .as_ref()
            .and_then(|extra| extra.get("sampling_params"))
            .and_then(Value::as_object)
            .and_then(|sampling| sampling.get("max_tokens"))
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .filter(|value| *value > 0)
    };
    let max_tokens = if state.config.requires_raw_token_ids {
        sampling_max_tokens.or(row.output_length)
    } else {
        row.output_length.or(sampling_max_tokens)
    };
    let promoted_token_ids = if state.config.requires_raw_token_ids {
        take_extra_token_ids(row.extra.as_mut())?
    } else {
        None
    };
    let raw_token_ids = match (row.raw_token_ids.take(), promoted_token_ids) {
        (Some(_), Some(_)) => {
            return Err(DatasetError::Validation(
                "raw token IDs were authored in both raw_token_ids and extra.token_ids".into(),
            ));
        }
        (Some(token_ids), None) | (None, Some(token_ids)) => Some(token_ids),
        (None, None) => None,
    };
    let role = row.role.clone().unwrap_or_else(|| "user".to_string());
    let mut turn = Turn {
        role: row.role,
        model: row.model.map(ModelId::from),
        endpoint: row.endpoint,
        streaming: row.streaming,
        max_tokens,
        audio_duration_seconds: row.audio_duration_seconds,
        timestamp_ms: row.timestamp,
        delay_ms: match delay_cap {
            Some(cap) => cap.clamp(row.delay),
            None => row.delay,
        },
        ..Turn::default()
    };
    {
        let _intern = timing.map(|timing| timing.span_aggregate("compose_intern"));
        append_modality(
            &mut turn,
            MediaKind::Text,
            row.text,
            row.texts,
            None,
            &role,
            state,
            precomputed_text,
        )?;
    }
    append_modality(
        &mut turn,
        MediaKind::Image,
        row.image,
        row.images,
        row.image_uuids,
        &role,
        state,
        None,
    )?;
    append_modality(
        &mut turn,
        MediaKind::Audio,
        row.audio,
        row.audios,
        None,
        &role,
        state,
        None,
    )?;
    append_modality(
        &mut turn,
        MediaKind::Video,
        row.video,
        row.videos,
        None,
        &role,
        state,
        None,
    )?;
    if let Some(token_ids) = raw_token_ids {
        if !turn.content.is_empty() {
            return Err(DatasetError::Validation(
                "raw_token_ids cannot be combined with text or media fields".into(),
            ));
        }
        turn.input_tokens = Some(
            u64::try_from(token_ids.len())
                .map_err(|_| DatasetError::Validation("raw token count exceeds u64".into()))?,
        );
        let handle = state
            .segments
            .intern_token_ids(token_ids.into_boxed_slice())?;
        turn.body = Turn::dispatch_body(None, Some(handle), &[]);
    }
    if let Some(extra) = row.extra {
        let wire = serde_json::to_vec(&Value::Object(extra))?;
        turn.extra_body = Some(state.segments.intern_raw(Bytes::from(wire))?);
    }
    if let Some(headers) = row.extra_headers {
        turn.extra_headers = Some(
            state
                .segments
                .intern_raw(Bytes::from(serde_json::to_vec(&Value::Object(headers))?))?,
        );
    }
    if let Some(parameters) = row.request_parameters {
        turn.request_parameters = Some(
            state
                .segments
                .intern_raw(Bytes::from(serde_json::to_vec(&Value::Object(parameters))?))?,
        );
    }
    {
        let _finalize = timing.map(|timing| timing.span_aggregate("compose_finalize"));
        state.finalize_turn(&mut turn)?;
    }
    Ok(turn)
}

fn token_native_sampling_max_tokens(extra: Option<&Map<String, Value>>) -> Result<Option<u32>> {
    let Some(value) = extra.and_then(|extra| extra.get("sampling_params")) else {
        return Ok(None);
    };
    let Some(sampling) = value.as_object() else {
        if value.is_null() {
            return Ok(None);
        }
        return Err(DatasetError::Validation(
            "sampling_params must be an object for a token-native row".into(),
        ));
    };
    let Some(value) = sampling.get("max_tokens") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value > 0)
        .map(Some)
        .ok_or_else(|| {
            DatasetError::Validation(
                "sampling_params.max_tokens must be a positive unsigned 32-bit integer".into(),
            )
        })
}

fn take_extra_token_ids(extra: Option<&mut Map<String, Value>>) -> Result<Option<Vec<u32>>> {
    let Some(extra) = extra else {
        return Ok(None);
    };
    let value = match (extra.remove("raw_token_ids"), extra.remove("token_ids")) {
        (Some(_), Some(_)) => {
            return Err(DatasetError::Validation(
                "extra cannot contain both raw_token_ids and token_ids".into(),
            ));
        }
        (Some(value), None) | (None, Some(value)) => value,
        (None, None) => return Ok(None),
    };
    parse_token_ids(&value, "extra.token_ids").map(Some)
}

fn parse_token_ids(value: &Value, field: &str) -> Result<Vec<u32>> {
    let values = value
        .as_array()
        .filter(|values| !values.is_empty())
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "{field} must be a non-empty list of unsigned 32-bit integers"
            ))
        })?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "{field}[{index}] must be an unsigned 32-bit integer"
                    ))
                })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn append_modality(
    turn: &mut Turn,
    kind: MediaKind,
    singular: Option<String>,
    plural: Option<AuthoredBatch>,
    uuids: Option<Vec<String>>,
    role: &str,
    state: &mut ComposeState<'_>,
    mut text_tokens: Option<&mut dyn Iterator<Item = Result<usize>>>,
) -> Result<()> {
    let groups = match (singular, plural) {
        // A present singular wins over the plural batch, matching the
        // oracle's presence-ordered selection (the singular field is checked
        // first). Row validation admits the pair only when
        // one side is falsy, so this arm means the singular is the falsy
        // one (for example `text: ""` alongside `texts: [...]`).
        (Some(value), _) => vec![AuthoredGroup {
            name: String::new(),
            contents: vec![value],
            image_uuids: None,
        }],
        (None, Some(AuthoredBatch::Strings(contents))) => vec![AuthoredGroup {
            name: String::new(),
            contents,
            image_uuids: uuids,
        }],
        (None, Some(AuthoredBatch::Groups(groups))) => groups,
        (None, None) => return Ok(()),
    };
    // Row-level UUIDs are attached to the single unnamed string group above;
    // named groups retain their own aligned UUID vectors.
    for group in groups {
        let mut handles = SmallVec::new();
        for content in group.contents {
            let handle = if kind == MediaKind::Text {
                // Use the batch-counted list when the caller supplied one; a
                // missing entry (a path that still counts inline) falls back to
                // a single count, which yields the same number. The per-item
                // `Result` is surfaced here, on this row's turn, so a count
                // error keeps the serial loop's precedence relative to row
                // parse and composition errors.
                let token_count = match text_tokens.as_mut().and_then(|counts| counts.next()) {
                    Some(count) => count?,
                    None => state.tokenizer.count(&content)?,
                };
                turn.input_tokens = Some(
                    turn.input_tokens
                        .unwrap_or(0)
                        .checked_add(token_count as u64)
                        .ok_or_else(|| {
                            DatasetError::Validation("turn input token count overflowed u64".into())
                        })?,
                );
                state.segments.intern_text_str(
                    role,
                    &content,
                    u32::try_from(token_count).map_err(|_| {
                        crate::dataset::error::DatasetError::Validation(
                            "text token count exceeds u32".into(),
                        )
                    })?,
                )?
            } else if content.is_empty() {
                // A UUID-only cache reference: no payload to resolve as a
                // local file/URL, just an empty content-addressed slot that
                // reads back as "" in `content_string`.
                state.segments.intern_media(kind, Bytes::new())?
            } else {
                let bytes = state.config.media_resolver.resolve(kind, &content)?;
                state.segments.intern_media(kind, bytes)?
            };
            handles.push(handle);
        }
        turn.content.push(ContentGroup {
            kind,
            name: group.name.into(),
            uuids: group
                .image_uuids
                .map(SmallVec::from_vec)
                .unwrap_or_default(),
            handles,
            intentional_empty: false,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    #[test]
    fn authored_multi_turn_names_match_serde_fields_and_aliases() {
        crate::dataset::loader::assert_authored_fields_match_serde::<super::MultiTurnRow>(
            super::super::authored_fields::MULTI_TURN_FIELDS,
            &["type"],
        );
    }

    /// Explicit-format loads enforce the oracle's `type:
    /// Literal[...]` row contract — a mismatched literal
    /// is rejected; absent or matching is accepted.
    #[test]
    fn row_type_literal_is_enforced_on_explicit_single_turn() {
        let err = SingleTurnRow::parse(
            serde_json::json!({"type": "multi_turn", "text": "x"}),
            &"row 0",
        )
        .expect_err("a multi_turn row must not parse as single_turn");
        assert!(err.to_string().contains("incompatible"), "{err}");
        SingleTurnRow::parse(
            serde_json::json!({"type": "single_turn", "text": "x"}),
            &"row 0",
        )
        .expect("matching literal");
        SingleTurnRow::parse(serde_json::json!({"text": "x"}), &"row 0").expect("absent type");
    }

    #[test]
    fn row_type_literal_is_enforced_on_explicit_multi_turn() {
        let err = MultiTurnRow::parse(
            serde_json::json!({"type": "single_turn", "session_id": "s", "turns": []}),
            &"row 0",
        )
        .expect_err("a single_turn row must not parse as multi_turn");
        assert!(err.to_string().contains("incompatible"), "{err}");
        // Nested: a mismatched turn literal inside an otherwise-valid
        // multi_turn row rejects too (derived deserialization bypasses the
        // top-level check).
        let err = MultiTurnRow::parse(
            serde_json::json!({
                "type": "multi_turn",
                "session_id": "s",
                "turns": [{"type": "random_pool", "text": "x"}]
            }),
            &"row 0",
        )
        .expect_err("a mismatched nested turn must reject");
        assert!(err.to_string().contains("incompatible"), "{err}");
        MultiTurnRow::parse(
            serde_json::json!({
                "type": "multi_turn",
                "session_id": "s",
                "turns": [{"type": "single_turn", "text": "x"}]
            }),
            &"row 0",
        )
        .expect("matching nested literal");
        MultiTurnRow::parse(
            serde_json::json!({"session_id": "s", "turns": [{"text": "x"}]}),
            &"row 0",
        )
        .expect("absent literals");
    }

    use aiperf_core::endpoints::models::ModelEndpoint;
    use aiperf_core::endpoints::{EndpointConfig, EndpointType};
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::rng::RngRoot;
    use serde_json::json;

    use super::*;
    use crate::dataset::loader::{DatasetSource, RowOrigin};
    use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
    use crate::dataset::request::RequestMaterializer;
    use crate::dataset::request::{
        BuiltinEndpointResolver, ConversationSession, EndpointRequestMaterializer, EndpointResolver,
    };
    use aiperf_core::model::exchange::endpoint::Overrides;
    use aiperf_core::segment_store::{ContentMetadata, SegmentStore};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    fn config() -> ComposeConfig {
        ComposeConfig::new("model", RngRoot::new(Some(1)))
    }

    /// Build one `single_turn` dataset through the registry, exactly as the
    /// product does, from `source`.
    async fn build_single_turn(source: DatasetSource) -> Result<crate::dataset::Dataset> {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        registry
            .build_dataset(
                Some("single_turn"),
                &LoadConfig::new(source),
                &config(),
                &TiktokenTokenizer::builtin(),
            )
            .await
    }

    /// Write `lines` to a temporary JSONL file and return the guard and path.
    fn single_turn_file(lines: &[&str]) -> (tempfile::TempDir, std::path::PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("single_turn.jsonl");
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        (directory, path)
    }

    /// Records both sides of the prefetch/resolve image-set contract.
    #[derive(Default)]
    struct RecordingMediaResolver {
        prefetched: std::sync::Mutex<Vec<String>>,
        resolved: std::sync::Mutex<Vec<String>>,
    }

    impl RecordingMediaResolver {
        fn assert_exact_image_sets(&self) {
            let prefetched: std::collections::BTreeSet<_> =
                self.prefetched.lock().unwrap().iter().cloned().collect();
            let resolved: std::collections::BTreeSet<_> =
                self.resolved.lock().unwrap().iter().cloned().collect();
            assert_eq!(
                prefetched, resolved,
                "prefetch and resolve image sets drifted"
            );
        }
    }

    impl MediaResolver for RecordingMediaResolver {
        fn needs_prefetch(&self) -> bool {
            true
        }

        fn resolve<'a>(
            &self,
            kind: MediaKind,
            authored: &'a str,
        ) -> Result<std::borrow::Cow<'a, [u8]>> {
            if kind == MediaKind::Image {
                assert!(
                    self.prefetched
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|url| url == authored),
                    "image resolved before its prefetch hook: {authored}"
                );
                self.resolved.lock().unwrap().push(authored.to_string());
            }
            Ok(std::borrow::Cow::Borrowed(authored.as_bytes()))
        }

        fn prefetch(&self, urls: &[&str]) {
            self.prefetched
                .lock()
                .unwrap()
                .extend(urls.iter().map(|url| (*url).to_string()));
        }
    }

    fn recording_config() -> (ComposeConfig, Arc<RecordingMediaResolver>) {
        let resolver = Arc::new(RecordingMediaResolver::default());
        let mut compose = config();
        compose.media_resolver = resolver.clone();
        (compose, resolver)
    }

    async fn build_single_turn_with(
        source: DatasetSource,
        compose: &ComposeConfig,
    ) -> Result<crate::dataset::Dataset> {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        registry
            .build_dataset(
                Some("single_turn"),
                &LoadConfig::new(source),
                compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
    }

    async fn build_multi_turn_with(
        source: DatasetSource,
        compose: &ComposeConfig,
    ) -> Result<crate::dataset::Dataset> {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MultiTurnDatasetLoader),
                Arc::new(MultiTurnComposer),
            ))
            .unwrap();
        registry
            .build_dataset(
                Some("multi_turn"),
                &LoadConfig::new(source),
                compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
    }

    /// The single-turn pre-pass visits every authored image reference — the
    /// singular field, a string batch, and grouped contents — before the serial
    /// resolve loop, so a caching resolver can fetch them concurrently.
    #[tokio::test]
    async fn single_turn_compose_prefetches_every_authored_image_reference() {
        let (compose, resolver) = recording_config();
        let source = DatasetSource::Inline(json!([
            {"session_id": "a", "images": ["http://x/1.png", "http://x/1.png"]},
            {"session_id": "b", "image": "http://x/2.png"},
            {"session_id": "c", "images": [{"name": "g", "contents": ["http://x/3.png"]}]},
            {"session_id": "d", "text": "no media"}
        ]));
        build_single_turn_with(source, &compose).await.unwrap();
        resolver.assert_exact_image_sets();
        let seen = resolver.prefetched.lock().unwrap().clone();
        assert_eq!(
            seen,
            vec![
                "http://x/1.png".to_string(),
                "http://x/1.png".to_string(),
                "http://x/2.png".to_string(),
                "http://x/3.png".to_string(),
            ]
        );
    }

    /// Under `--uuid-and-strip` the pre-pass hands over only the references the
    /// serial loop will actually resolve. A UUID this session already observed
    /// in an earlier row is cleared by [`dedup_repeated_images_inplace`], so its
    /// URL must receive zero requests — fetching it would pay a round-trip, or
    /// its whole timeout, for a payload no request consumes.
    #[tokio::test]
    async fn single_turn_prefetch_skips_references_session_uuid_stripping_removes() {
        let (mut compose, resolver) = recording_config();
        compose
            .format_options
            .insert("uuid_and_strip".into(), json!(true));
        let source = DatasetSource::Inline(json!([
            // Within one row a repeated UUID keeps both payloads.
            {"session_id": "s", "images": ["http://x/first.png", "http://x/repeat.png"], "image_uuids": ["u", "u"]},
            // `stripped.png` repeats `u` in a later row of the same session.
            {"session_id": "s", "images": ["http://x/stripped.png"], "image_uuids": ["u"]},
            // A UUID first seen in this row is kept.
            {"session_id": "s", "images": ["http://x/second.png"], "image_uuids": ["v"]},
            // Another session has not observed `u`, so its reference is kept.
            {"session_id": "t", "images": ["http://x/other-session.png"], "image_uuids": ["u"]},
            // No authored session id: a generated positional id per row. A generated
            // id can coincide with an authored one, and the reference merges the same way.
            {"images": ["http://x/generated.png"], "image_uuids": ["u"]},
            // Grouped contents strip by their own aligned UUIDs.
            {"session_id": "s", "images": [{"name": "g", "contents": ["http://x/group-stripped.png"], "image_uuids": ["u"]}]},
        ]));
        build_single_turn_with(source, &compose).await.unwrap();
        resolver.assert_exact_image_sets();
        let seen = resolver.prefetched.lock().unwrap().clone();
        assert_eq!(
            seen,
            vec![
                "http://x/first.png".to_string(),
                "http://x/repeat.png".to_string(),
                "http://x/second.png".to_string(),
                "http://x/other-session.png".to_string(),
                "http://x/generated.png".to_string(),
            ]
        );
        for stripped in ["http://x/stripped.png", "http://x/group-stripped.png"] {
            assert!(
                !seen.iter().any(|url| url == stripped),
                "{stripped} is cleared by session UUID stripping and must receive \
                 zero requests, saw {seen:?}"
            );
        }
    }

    /// The stripping rule also covers a row that carries raw JSON rather than a
    /// typed payload — the channel [`for_each_row_image`] falls back to.
    #[test]
    fn prefetch_strip_applies_to_raw_rows() {
        let rows: Vec<RawRow> = [
            json!({"session_id": "s", "images": ["http://x/a.png"], "image_uuids": ["u"]}),
            json!({"session_id": "s", "images": ["http://x/stripped.png"], "image_uuids": ["u"]}),
            json!({"session_id": "s", "images": [{"name": "g", "contents": ["http://x/group.png"], "image_uuids": ["v"]}]}),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, value)| RawRow {
            source_scope: None,
            value,
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index },
        })
        .collect();
        let (mut compose, resolver) = recording_config();
        compose
            .format_options
            .insert("uuid_and_strip".into(), json!(true));
        SingleTurnComposer
            .compose_inner_with_mode(
                rows,
                &compose,
                &TiktokenTokenizer::builtin(),
                &mut LayeredSegmentBuilder::new(),
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Serial,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .unwrap();
        resolver.assert_exact_image_sets();
        assert_eq!(
            *resolver.prefetched.lock().unwrap(),
            vec!["http://x/a.png", "http://x/group.png"]
        );
    }

    /// A falsy singular wins selection without hiding the batch's UUID
    /// bookkeeping; exact-set equality checks every retained UUID.
    #[test]
    fn prefetch_singular_image_still_records_hidden_group_uuids() {
        let values = vec![
            json!({"session_id": "s", "image": "", "images": [{"name": "g", "contents": ["http://x/hidden.png"], "image_uuids": ["u"]}]}),
            json!({"session_id": "s", "images": ["http://x/stripped.png"], "image_uuids": ["u"]}),
            json!({"session_id": "s", "images": ["http://x/kept.png"], "image_uuids": ["v"]}),
        ];
        for typed in [false, true] {
            let rows = if typed {
                load_single_turn_rows(&DatasetSource::Inline(json!(values))).unwrap()
            } else {
                untyped_rows(&values)
            };
            let (mut compose, resolver) = recording_config();
            compose
                .format_options
                .insert("uuid_and_strip".into(), json!(true));
            SingleTurnComposer
                .compose_inner_with_mode(
                    rows,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                    &mut LayeredSegmentBuilder::new(),
                    &mut SessionIdGenerator::new("session"),
                    None,
                    ComposeMode::Serial,
                    COMPOSE_FANOUT_MAX_THREADS,
                    None,
                )
                .unwrap();
            resolver.assert_exact_image_sets();
            assert_eq!(
                *resolver.prefetched.lock().unwrap(),
                vec!["http://x/kept.png"],
                "typed={typed}: hidden and UUID-cleared references must not warm"
            );
        }
    }

    /// Pin the hook before the automatic >=512-row fan-out, not only the
    /// serial loop, and expose its own phase in the serialized timing record.
    #[test]
    fn prefetch_precedes_auto_parallel_compose_and_has_a_timing_phase() {
        use crate::dataset::dataset_timing::DatasetLoadTimingRecorder;
        use std::sync::atomic::{AtomicI64, Ordering};

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for row_count in [4, COMPOSE_FANOUT_MIN_ROWS] {
            let values: Vec<_> = (0..row_count)
                .map(|index| json!({"image": format!("http://x/{index}.png")}))
                .collect();
            let (compose, resolver) = recording_config();
            let now = AtomicI64::new(0);
            let timing =
                DatasetLoadTimingRecorder::with_now(move || now.fetch_add(1, Ordering::SeqCst));
            let (_, parallel) = SingleTurnComposer
                .compose_inner_with_mode(
                    untyped_rows(&values),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                    &mut LayeredSegmentBuilder::new(),
                    &mut SessionIdGenerator::new("session"),
                    Some(&timing),
                    ComposeMode::Auto,
                    COMPOSE_FANOUT_MAX_THREADS,
                    Some(&pool),
                )
                .unwrap();
            assert_eq!(parallel, row_count >= COMPOSE_FANOUT_MIN_ROWS);
            resolver.assert_exact_image_sets();
            assert_eq!(resolver.resolved.lock().unwrap().len(), row_count);
            let record = serde_json::to_value(timing.finish()).unwrap();
            let phases = record["spans"].as_array().unwrap();
            assert_eq!(
                phases
                    .iter()
                    .filter(|span| span["phase"] == "prefetch_media")
                    .count(),
                1
            );
            let prefetch = phases
                .iter()
                .find(|span| span["phase"] == "prefetch_media")
                .unwrap();
            let rows = phases
                .iter()
                .find(|span| span["phase"] == "compose_rows_loop")
                .unwrap();
            assert!(prefetch["end_ns"].as_u64().unwrap() <= rows["start_ns"].as_u64().unwrap());
        }
    }

    /// The multi-turn pre-pass walks every authored turn's image references.
    #[tokio::test]
    async fn multi_turn_compose_prefetches_every_authored_turn_image() {
        let (compose, resolver) = recording_config();
        let source = DatasetSource::Inline(json!([
            {"session_id": "s", "turns": [
                {"role": "user", "images": ["http://x/1.png"]},
                {"role": "assistant", "image": "http://x/2.png"}
            ]},
            {"session_id": "t", "turns": [
                {"role": "user", "images": [{"name": "g", "contents": ["http://x/3.png"]}]}
            ]}
        ]));
        build_multi_turn_with(source, &compose).await.unwrap();
        resolver.assert_exact_image_sets();
        let seen = resolver.prefetched.lock().unwrap().clone();
        assert_eq!(
            seen,
            vec![
                "http://x/1.png".to_string(),
                "http://x/2.png".to_string(),
                "http://x/3.png".to_string(),
            ]
        );
    }

    #[test]
    fn multi_turn_prefetch_has_its_own_serialized_timing_phase() {
        use crate::dataset::dataset_timing::DatasetLoadTimingRecorder;
        use std::sync::atomic::{AtomicI64, Ordering};

        let (compose, resolver) = recording_config();
        let now = AtomicI64::new(0);
        let timing =
            DatasetLoadTimingRecorder::with_now(move || now.fetch_add(1, Ordering::SeqCst));
        MultiTurnComposer
            .compose_inner(
                untyped_rows(&[json!({"turns": [{"image": "http://x/a.png"}]})]),
                &compose,
                &TiktokenTokenizer::builtin(),
                &mut LayeredSegmentBuilder::new(),
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut SessionIdGenerator::new("session"),
                Some(&timing),
            )
            .unwrap();
        resolver.assert_exact_image_sets();
        let record = serde_json::to_value(timing.finish()).unwrap();
        assert_eq!(
            record["spans"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|span| span["phase"] == "prefetch_media")
                .count(),
            1
        );
    }

    /// Record speculative warm-up separately from the real ordered resolves.
    struct FailureProbeResolver {
        warm: bool,
        prefetched: std::sync::Mutex<Vec<String>>,
        resolved: std::sync::Mutex<Vec<String>>,
    }

    impl MediaResolver for FailureProbeResolver {
        fn needs_prefetch(&self) -> bool {
            self.warm
        }

        fn prefetch(&self, urls: &[&str]) {
            self.prefetched
                .lock()
                .unwrap()
                .extend(urls.iter().map(|url| url.to_string()));
        }

        fn resolve<'a>(
            &self,
            kind: MediaKind,
            authored: &'a str,
        ) -> Result<std::borrow::Cow<'a, [u8]>> {
            self.resolved.lock().unwrap().push(authored.to_string());
            if authored == "http://x/first-fails.png" {
                return Err(DatasetError::Validation("earlier remote failure".into()));
            }
            if authored.contains("://") {
                return Ok(std::borrow::Cow::Borrowed(authored.as_bytes()));
            }
            crate::dataset::media::InlineMediaResolver.resolve(kind, authored)
        }
    }

    /// Layout 0 is raw single-turn, 1 is loaded/typed single-turn, 2 is multi-turn.
    /// The cold leg is the existing ordinary-compose reference, not a second
    /// production composition or an early validation pass.
    fn compose_failure_probe(
        values: &[Value],
        layout: usize,
        warm: bool,
        tokenizer: &dyn TextTokenizer,
    ) -> (String, Vec<String>, Vec<String>) {
        let resolver = Arc::new(FailureProbeResolver {
            warm,
            prefetched: std::sync::Mutex::new(Vec::new()),
            resolved: std::sync::Mutex::new(Vec::new()),
        });
        let mut compose = config();
        compose.media_resolver = resolver.clone();
        let (composer, rows): (&dyn Composer, Vec<RawRow>) = match layout {
            0 => (&SingleTurnComposer, untyped_rows(values)),
            1 => (
                &SingleTurnComposer,
                load_single_turn_rows(&DatasetSource::Inline(json!(values))).unwrap(),
            ),
            2 => (
                &MultiTurnComposer,
                untyped_rows(&[json!({"turns": values})]),
            ),
            _ => panic!("unexpected test case"),
        };
        let error = composer
            .compose(
                rows,
                &compose,
                tokenizer,
                &mut LayeredSegmentBuilder::new(),
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut SessionIdGenerator::new("session"),
            )
            .unwrap_err()
            .to_string();
        let resolved = resolver.resolved.lock().unwrap().clone();
        let prefetched = resolver.prefetched.lock().unwrap().clone();
        (error, resolved, prefetched)
    }

    /// Prefetching local-media batches must preserve source error order.
    /// The gate neither opens a local file early nor replaces a preceding
    /// remote error. All local modalities and grouped/raw/typed forms are covered.
    #[test]
    fn prefetch_skips_local_media_batches_without_reordering_errors() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing-media.png");
        for layout in 0..3 {
            for field in ["image", "audio", "video", "images", "audios", "videos"] {
                for earlier_remote_failure in [false, true] {
                    let first = if earlier_remote_failure {
                        "http://x/first-fails.png"
                    } else {
                        "http://x/prefix.png"
                    };
                    let mut local = json!({});
                    local[field] = if field.ends_with('s') {
                        json!([{"name": "g", "contents": [missing.to_str().unwrap()]}])
                    } else {
                        json!(missing.to_str().unwrap())
                    };
                    let values = vec![
                        json!({"image": first}),
                        local,
                        json!({"image": "http://x/suffix.png"}),
                    ];
                    let baseline = compose_failure_probe(
                        &values,
                        layout,
                        false,
                        &TiktokenTokenizer::builtin(),
                    );
                    let warmed =
                        compose_failure_probe(&values, layout, true, &TiktokenTokenizer::builtin());
                    assert_eq!(warmed.0, baseline.0, "layout={layout}, field={field}");
                    assert_eq!(warmed.1, baseline.1, "ordinary resolve order changed");
                    assert!(
                        warmed.2.is_empty(),
                        "speculative suffix warm-up: {:?}",
                        warmed.2
                    );
                    assert!(!warmed.1.iter().any(|url| url == "http://x/suffix.png"));
                }
            }
        }
    }

    struct KnownFailureTokenizer;

    impl TextTokenizer for KnownFailureTokenizer {
        fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
            if text == "fail-token" {
                Err(aiperf_core::model::exchange::TokenizerError::Encode(
                    "injected token failure".into(),
                ))
            } else {
                Ok(vec![1])
            }
        }

        fn decode(&self, _tokens: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
            Ok(String::new())
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "known-failure"
        }
    }

    /// Inspect the already-produced batch errors without returning them early:
    /// an earlier media failure still wins, and neither case warms the suffix.
    #[test]
    fn prefetch_skips_known_token_failures_without_changing_error_precedence() {
        for layout in 0..3 {
            for earlier_remote_failure in [false, true] {
                let first = if earlier_remote_failure {
                    "http://x/first-fails.png"
                } else {
                    "http://x/prefix.png"
                };
                let values = vec![
                    json!({"image": first}),
                    json!({"text": "fail-token", "image": "http://x/same-row.png"}),
                    json!({"image": "http://x/suffix.png"}),
                ];
                let baseline =
                    compose_failure_probe(&values, layout, false, &KnownFailureTokenizer);
                let warmed = compose_failure_probe(&values, layout, true, &KnownFailureTokenizer);
                assert_eq!(warmed.0, baseline.0);
                assert_eq!(warmed.1, baseline.1);
                assert!(
                    warmed.2.is_empty(),
                    "known token error must suppress warm-up"
                );
                assert!(!warmed.1.iter().any(|url| url == "http://x/suffix.png"));
                assert!(warmed.0.contains(if earlier_remote_failure {
                    "earlier remote failure"
                } else {
                    "injected token failure"
                }));
            }
        }
    }

    #[test]
    fn composers_do_not_call_prefetch_for_a_resolver_with_nothing_to_warm() {
        struct ColdResolver;
        impl MediaResolver for ColdResolver {
            fn resolve<'a>(
                &self,
                _kind: MediaKind,
                authored: &'a str,
            ) -> Result<std::borrow::Cow<'a, [u8]>> {
                Ok(std::borrow::Cow::Borrowed(authored.as_bytes()))
            }

            fn prefetch(&self, _urls: &[&str]) {
                panic!("a cold resolver must skip the pre-pass");
            }
        }
        let mut compose = config();
        compose.media_resolver = Arc::new(ColdResolver);
        for (composer, values) in [
            (
                &SingleTurnComposer as &dyn Composer,
                vec![json!({"image": "http://x/a.png"})],
            ),
            (
                &MultiTurnComposer as &dyn Composer,
                vec![json!({"turns": [{"image": "http://x/a.png"}]})],
            ),
        ] {
            composer
                .compose(
                    untyped_rows(&values),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                    &mut LayeredSegmentBuilder::new(),
                    &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                    &mut SessionIdGenerator::new("session"),
                )
                .unwrap();
        }
    }

    /// A `.json` source holding one whole JSON document loads as that document.
    ///
    /// Format detection already accepts a pretty-printed array for a `.json`
    /// path and selects `single_turn` for it
    /// (`registry::edge_content_first_probe_preserves_whole_json_and_binary_controls`),
    /// so the loader must read the same shape instead of failing the file as
    /// invalid line-delimited JSON. A JSONL corpus named `.json` keeps the
    /// line-wise framing, so nothing that loads today changes.
    #[tokio::test]
    async fn single_turn_reads_a_whole_json_document_for_a_json_suffix() {
        let directory = tempfile::tempdir().unwrap();

        let array = directory.path().join("rows.json");
        std::fs::write(
            &array,
            "[\n  {\"text\":\"alpha\"},\n  {\"text\":\"beta\"}\n]\n",
        )
        .unwrap();
        let rows = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(array.clone())))
            .await
            .unwrap();
        assert_eq!(rows.len(), 2, "one row per array element");
        assert!(rows.iter().all(|row| row.value == Value::Null));
        assert_eq!(
            rows[0].origin,
            RowOrigin::JsonPointer {
                path: Some(std::sync::Arc::from(array.as_path())),
                pointer: "/0".into(),
            }
        );

        let object = directory.path().join("one.json");
        std::fs::write(&object, "{\n  \"text\": \"alpha\"\n}\n").unwrap();
        let rows = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(object.clone())))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1, "a single document is one row");
        // A singleton document is the root, so its RFC 6901 pointer is empty;
        // `/0` would name an array element that does not exist.
        assert_eq!(
            rows[0].origin,
            RowOrigin::JsonPointer {
                path: Some(std::sync::Arc::from(object.as_path())),
                pointer: String::new(),
            }
        );

        // A one-line array is a document too, not a positional row.
        let one_line = directory.path().join("one_line.json");
        std::fs::write(&one_line, "[{\"text\":\"alpha\"},{\"text\":\"beta\"}]\n").unwrap();
        let rows = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(one_line)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 2, "one row per array element");

        // A JSONL corpus keeps the line reader even with a `.json` suffix.
        let jsonl = directory.path().join("lines.json");
        std::fs::write(&jsonl, "{\"text\":\"alpha\"}\n{\"text\":\"beta\"}\n").unwrap();
        let rows = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(jsonl)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert!(matches!(
            rows[0].origin,
            RowOrigin::FileLine { line: 1, .. }
        ));
    }

    /// The multi-turn loader reads the same whole-document shape.
    #[tokio::test]
    async fn multi_turn_reads_a_whole_json_document_for_a_json_suffix() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("sessions.json");
        std::fs::write(
            &path,
            "[\n  {\"session_id\":\"s1\",\"turns\":[{\"text\":\"a\"}]},\n  \
             {\"session_id\":\"s2\",\"turns\":[{\"text\":\"b\"}]}\n]\n",
        )
        .unwrap();
        let rows = MultiTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0].value.get("session_id").and_then(Value::as_str),
            Some("s1")
        );
    }

    /// A plain JSONL file is decoded straight into the typed channel: the
    /// loader keeps no `Value` tree for a row it can reproduce.
    #[tokio::test]
    async fn single_turn_load_hands_the_composer_a_typed_row() {
        let (_directory, path) = single_turn_file(&[
            r#"{"session_id":"s","text":"alpha","output_length":8,"timestamp":1.5}"#,
            r#"{"session_id":"s","text":"beta","output_length":9}"#,
            r#"{"text":"gamma"}"#,
        ]);
        let rows = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 3);
        for row in &rows {
            assert_eq!(row.value, Value::Null, "the loader must not keep a Value");
            assert!(
                matches!(row.typed, Some(TypedRowPayload::SingleTurn(_))),
                "every row must carry its validated typed row"
            );
        }
    }

    /// The streaming decode and the `Value` decode compose to the same
    /// conversations.
    ///
    /// The two sources carry identical records, so the only difference is which
    /// decoder ran. This is the equivalence proof for the fast path: a field
    /// decoded differently, a dropped default, or a changed acceptance rule
    /// makes the two datasets differ.
    #[tokio::test]
    async fn single_turn_streamed_and_value_sources_compose_identically() {
        let lines = [
            r#"{"session_id":"s","text":"alpha","output_length":8,"timestamp":1.5}"#,
            r#"{"session_id":"s","text":"beta","output_length":9}"#,
            r#"{"session_id":"t","text":"gamma"}"#,
            r#"{"text":"delta","role":"system","delay":2.5}"#,
            r#"{"text":"epsilon","output_length":"16"}"#,
        ];
        let (_directory, path) = single_turn_file(&lines);
        let streamed = build_single_turn(DatasetSource::Path(path)).await.unwrap();
        let inline: Value = Value::Array(
            lines
                .iter()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect(),
        );
        let value = build_single_turn(DatasetSource::Inline(inline))
            .await
            .unwrap();
        assert_eq!(streamed.conversations(), value.conversations());
        assert_eq!(
            streamed.metadata().conversations,
            value.metadata().conversations
        );
    }

    /// A record the streaming decoder defers keeps the `Value` path's error.
    #[tokio::test]
    async fn single_turn_file_reports_the_value_path_errors() {
        let (_directory, path) = single_turn_file(&[r#"{"text":"ok"}"#, r#"{"texts":[[1]]}"#]);
        let error = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .expect_err("positional groups are refused");
        assert!(
            error
                .to_string()
                .contains("single_turn texts entries must be strings or JSON objects"),
            "{error}"
        );

        let (_directory, path) = single_turn_file(&[r#"{"text":"ok"}"#, r#"not json"#]);
        let error = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .expect_err("a malformed record is refused");
        assert!(error.to_string().contains("invalid JSON"), "{error}");
    }

    #[tokio::test]
    async fn single_turn_groups_sessions_and_interns_named_content() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s", "text":"first", "output_length":7},
            {"session_id":"s", "texts":[{"name":"query","contents":["second"]}]},
            {"text":"standalone"}
        ]));
        let load = LoadConfig::new(source);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("single-turn"),
                &load,
                &config(),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 2);
        assert_eq!(dataset.conversations()[0].turns.len(), 2);
        assert_eq!(
            dataset.conversations()[0].context_mode,
            Some(ConversationContextMode::MessageArrayWithResponses)
        );
        assert_eq!(dataset.conversations()[0].turns[0].max_tokens, Some(7));
        let handle = dataset.conversations()[0].turns[1].content[0].handles[0];
        assert!(matches!(
            dataset.segments().required_node(handle).unwrap().metadata,
            ContentMetadata::Text { .. }
        ));
    }

    /// The borrowed-id lookup must not change which conversation a row joins,
    /// the authored id it keeps, or the generated id sequence.
    ///
    /// A fast path that narrowed behaviour — for example by treating every
    /// authored row as a new session, or by advancing the generated counter on
    /// a repeated authored row — fails this test.
    #[tokio::test]
    async fn session_lookup_preserves_ids_grouping_and_order() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"alpha", "text":"a0", "output_length":1},
            {"text":"g0", "output_length":1},
            {"session_id":"alpha", "text":"a1", "output_length":1},
            {"session_id":"beta", "text":"b0", "output_length":1},
            {"text":"g1", "output_length":1},
            {"session_id":"alpha", "text":"a2", "output_length":1}
        ]));
        let load = LoadConfig::new(source);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("single-turn"),
                &load,
                &config(),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let conversations = dataset.conversations();
        // First-appearance order: alpha, the generated g0, beta, generated g1.
        let ids: Vec<&str> = conversations
            .iter()
            .map(|conversation| conversation.session_id.as_str())
            .collect();
        assert_eq!(ids, ["alpha", "session_000000", "beta", "session_000001"]);
        let turn_counts: Vec<usize> = conversations
            .iter()
            .map(|conversation| conversation.turns.len())
            .collect();
        assert_eq!(turn_counts, [3, 1, 1, 1]);
        let texts: Vec<String> = conversations[0]
            .turns
            .iter()
            .map(|turn| {
                let handle = turn.content[0].handles[0];
                std::str::from_utf8(
                    dataset
                        .segments()
                        .bytes(dataset.segments().view(handle).unwrap())
                        .unwrap(),
                )
                .unwrap()
                .to_string()
            })
            .collect();
        assert_eq!(texts, ["a0", "a1", "a2"]);
    }

    /// Python uses `single_turn_data.session_id or generator.next()`, so an
    /// empty authored ID follows the same fresh-ID path as an omitted ID.
    #[test]
    fn empty_session_ids_generate_distinct_sessions_on_every_compose_path() {
        let rows = vec![
            json!({"session_id": "", "text": "first"}),
            json!({"session_id": "authored", "text": "middle"}),
            json!({"session_id": "", "text": "last"}),
            json!({"session_id": " \t ", "text": "whitespace first"}),
            json!({"session_id": " \t ", "text": "whitespace second"}),
        ];
        for (mode, uuid_and_strip) in [
            (ComposeMode::Serial, false),
            (ComposeMode::Parallel, false),
            (ComposeMode::Serial, true),
        ] {
            let mut config = ComposeConfig::new("model", RngRoot::new(Some(1)));
            config
                .format_options
                .insert("uuid_and_strip".into(), json!(uuid_and_strip));
            let mut segments = LayeredSegmentBuilder::new();
            let (conversations, used_parallel) = SingleTurnComposer
                .compose_inner_with_mode(
                    untyped_rows(&rows),
                    &config,
                    &TiktokenTokenizer::builtin(),
                    &mut segments,
                    &mut SessionIdGenerator::new("session"),
                    None,
                    mode,
                    2,
                    None,
                )
                .unwrap();
            assert_eq!(used_parallel, mode == ComposeMode::Parallel);
            let ids: Vec<&str> = conversations
                .iter()
                .map(|conversation| conversation.session_id.as_str())
                .collect();
            assert_eq!(
                ids,
                ["session_000000", "authored", "session_000001", " \t "],
                "mode={mode:?} uuid_and_strip={uuid_and_strip}"
            );
            let turn_counts: Vec<_> = conversations
                .iter()
                .map(|conversation| conversation.turns.len())
                .collect();
            assert_eq!(
                turn_counts,
                [1, 1, 1, 2],
                "mode={mode:?} uuid_and_strip={uuid_and_strip}"
            );
        }
    }

    /// An empty authored ID takes the generated path, so a generated id can
    /// land on an authored positional spelling. The reference's `defaultdict`
    /// merges the two rows into one conversation, and so must this.
    #[test]
    fn an_empty_session_id_can_join_an_authored_positional_id_like_the_oracle() {
        let rows = vec![
            json!({"session_id": "session_000000", "text": "authored"}),
            json!({"session_id": "", "text": "empty"}),
        ];
        for mode in [ComposeMode::Serial, ComposeMode::Parallel] {
            let config = ComposeConfig::new("model", RngRoot::new(Some(1)));
            let mut segments = LayeredSegmentBuilder::new();
            let (conversations, _) = SingleTurnComposer
                .compose_inner_with_mode(
                    untyped_rows(&rows),
                    &config,
                    &TiktokenTokenizer::builtin(),
                    &mut segments,
                    &mut SessionIdGenerator::new("session"),
                    None,
                    mode,
                    2,
                    None,
                )
                .unwrap();
            let ids: Vec<&str> = conversations
                .iter()
                .map(|conversation| conversation.session_id.as_str())
                .collect();
            assert_eq!(
                ids,
                ["session_000000"],
                "mode={mode:?}: the generated id joins the authored one"
            );
            assert_eq!(conversations[0].turns.len(), 2, "mode={mode:?}");
        }
    }

    /// Both Python loaders use `session_id or generator.next()`. Exercise the
    /// registry boundary as well as the composers: an empty ID must not reach
    /// dataset validation or merge otherwise independent rows.
    #[tokio::test]
    async fn empty_session_ids_build_valid_datasets_through_registry() {
        let single = build_single_turn_with(
            DatasetSource::Inline(json!([
                {"session_id": "", "text": "first"},
                {"session_id": "authored", "text": "middle"},
                {"session_id": "", "text": "last"},
                {"session_id": " \t ", "text": "whitespace first"},
                {"session_id": " \t ", "text": "whitespace second"},
            ])),
            &config(),
        )
        .await
        .unwrap();
        let multi = build_multi_turn_with(
            DatasetSource::Inline(json!([
                {"session_id": "", "turns": [{"text": "first"}]},
                {"session_id": "authored", "turns": [{"text": "middle"}]},
                {"session_id": "", "turns": [{"text": "last"}]},
                {"session_id": " \t ", "turns": [{"text": "whitespace first"}]},
                {"session_id": " \t ", "turns": [{"text": "whitespace second"}]},
            ])),
            &config(),
        )
        .await
        .unwrap();
        for dataset in [&single, &multi] {
            let ids: Vec<&str> = dataset
                .conversations()
                .iter()
                .map(|conversation| conversation.session_id.as_str())
                .collect();
            assert_eq!(
                ids,
                ["session_000000", "authored", "session_000001", " \t "]
            );
            let turn_counts: Vec<_> = dataset
                .conversations()
                .iter()
                .map(|conversation| conversation.turns.len())
                .collect();
            assert_eq!(turn_counts, [1, 1, 1, 2]);
        }
    }

    /// Empty IDs must warm both URLs despite equal image UUIDs. Whitespace IDs
    /// remain authored sessions, so their second image must instead be stripped.
    #[tokio::test]
    async fn empty_session_ids_prefetch_independent_media_through_registry() {
        let (mut compose, resolver) = recording_config();
        compose
            .format_options
            .insert("uuid_and_strip".into(), json!(true));
        let source = DatasetSource::Inline(json!([
            {"session_id": "", "images": ["http://x/empty-first.png"], "image_uuids": ["same"]},
            {"session_id": "", "images": ["http://x/empty-second.png"], "image_uuids": ["same"]},
            {"session_id": " \t ", "images": ["http://x/space-first.png"], "image_uuids": ["same"]},
            {"session_id": " \t ", "images": ["http://x/space-stripped.png"], "image_uuids": ["same"]},
        ]));
        let dataset = build_single_turn_with(source, &compose).await.unwrap();
        let ids: Vec<_> = dataset
            .conversations()
            .iter()
            .map(|conversation| conversation.session_id.as_str())
            .collect();
        assert_eq!(ids, ["session_000000", "session_000001", " \t "]);
        resolver.assert_exact_image_sets();
        let expected = [
            "http://x/empty-first.png",
            "http://x/empty-second.png",
            "http://x/space-first.png",
        ];
        assert_eq!(*resolver.prefetched.lock().unwrap(), expected);
        assert_eq!(*resolver.resolved.lock().unwrap(), expected);
        let turn_counts: Vec<_> = dataset
            .conversations()
            .iter()
            .map(|conversation| conversation.turns.len())
            .collect();
        assert_eq!(turn_counts, [1, 1, 2]);
    }

    /// Prefetch previews the caller's current prefix/counter without consuming
    /// it; a fresh default generator would miss this window's authored collision.
    #[test]
    fn empty_session_ids_prefetch_preserves_generator_position() {
        let (mut compose, resolver) = recording_config();
        compose
            .format_options
            .insert("uuid_and_strip".into(), json!(true));
        let rows = [
            json!({"session_id": "", "images": ["http://x/window-first.png"], "image_uuids": ["same"]}),
            json!({"session_id": "window_000007", "images": ["http://x/window-stripped.png"], "image_uuids": ["same"]}),
        ];
        let mut session_ids = SessionIdGenerator::new("window");
        session_ids.set_counter(7);
        let (conversations, _) = SingleTurnComposer
            .compose_inner_with_mode(
                untyped_rows(&rows),
                &compose,
                &TiktokenTokenizer::builtin(),
                &mut LayeredSegmentBuilder::new(),
                &mut session_ids,
                None,
                ComposeMode::Serial,
                2,
                None,
            )
            .unwrap();
        assert_eq!(session_ids.counter(), 8);
        assert_eq!(conversations.len(), 1);
        assert_eq!(conversations[0].session_id.as_str(), "window_000007");
        assert_eq!(conversations[0].turns.len(), 2);
        resolver.assert_exact_image_sets();
        assert_eq!(
            *resolver.prefetched.lock().unwrap(),
            ["http://x/window-first.png"]
        );
    }

    /// Generated names share the authored namespace, as with the seeded oracle;
    /// an authored collision joins the conversation rather than reserving a name.
    #[tokio::test]
    async fn empty_session_ids_preserve_authored_generated_name_collisions() {
        for generated_id in [json!(""), Value::Null] {
            for authored_first in [false, true] {
                let mut single_rows = vec![
                    json!({"session_id": generated_id, "text": "generated", "images": ["http://x/generated.png"], "image_uuids": ["same"]}),
                    json!({"session_id": "session_000000", "text": "authored", "images": ["http://x/authored.png"], "image_uuids": ["same"]}),
                ];
                if authored_first {
                    single_rows.reverse();
                }
                let first_image = single_rows[0]["images"][0].as_str().unwrap().to_owned();
                let multi_rows: Vec<_> = single_rows
                    .iter()
                    .map(|row| json!({"session_id": row["session_id"], "turns": [{"text": row["text"]}]}))
                    .collect();
                let (mut compose, resolver) = recording_config();
                compose
                    .format_options
                    .insert("uuid_and_strip".into(), json!(true));
                let single =
                    build_single_turn_with(DatasetSource::Inline(json!(single_rows)), &compose)
                        .await
                        .unwrap();
                resolver.assert_exact_image_sets();
                assert_eq!(*resolver.prefetched.lock().unwrap(), [first_image.as_str()]);
                assert_eq!(*resolver.resolved.lock().unwrap(), [first_image]);
                let multi =
                    build_multi_turn_with(DatasetSource::Inline(json!(multi_rows)), &config())
                        .await
                        .unwrap();
                for dataset in [&single, &multi] {
                    let conversations = dataset.conversations();
                    assert_eq!(conversations.len(), 1);
                    assert_eq!(conversations[0].session_id.as_str(), "session_000000");
                    assert_eq!(conversations[0].turns.len(), 2);
                }
            }
        }
    }

    #[tokio::test]
    async fn image_uuids_normalize_and_thread_through_content_group() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s", "images":["http://a/img1.png", ""], "image_uuids":["uuid-1","uuid-2"]}
        ]));
        let load = LoadConfig::new(source);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("single-turn"),
                &load,
                &config(),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        let group = &turn.content[0];
        assert_eq!(group.kind, MediaKind::Image);
        assert_eq!(group.uuids.as_slice(), ["uuid-1", "uuid-2"]);
        // The uuid-only slot (empty content) interns as an empty, valid segment
        // rather than erroring as a bad local-file path.
        let empty_handle = group.handles[1];
        match (
            dataset
                .segments()
                .required_node(empty_handle)
                .unwrap()
                .metadata,
            dataset
                .segments()
                .bytes(dataset.segments().view(empty_handle).unwrap())
                .unwrap(),
        ) {
            (ContentMetadata::Media { .. }, bytes) => assert!(bytes.is_empty()),
            other => panic!("expected Media payload, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn single_turn_batch_encode_matches_serial_token_counts() {
        // Every authored text form the batch precompute must cover: singular
        // text, a string list, a named group list, and a mixed list whose empty
        // entry still interns a zero-token text segment. The composer now
        // encodes them as one parallel batch, so each interned text segment must
        // still carry exactly the count a serial `encode(text)` produces.
        let source = DatasetSource::Inline(json!([
            {"session_id":"a", "text":"alpha beta gamma"},
            {"session_id":"a", "texts":["delta","epsilon"]},
            {"session_id":"b", "texts":[{"name":"q","contents":["zeta","eta"]}]},
            {"session_id":"b", "texts":["theta",""]}
        ]));
        let load = LoadConfig::new(source);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        // The composer batches only on a repeated build (a cold build keeps the
        // serial loop so it never spawns the rayon pool). Mark the tokenizer as
        // reused and publish its fast path so this test exercises the batch.
        tokenizer.warm_encode_path();
        tokenizer.warm_encode_path();
        let dataset = registry
            .build_dataset(Some("single-turn"), &load, &config(), &tokenizer)
            .await
            .unwrap();

        let mut checked = 0;
        for conversation in dataset.conversations() {
            for turn in &conversation.turns {
                for group in &turn.content {
                    for &handle in &group.handles {
                        let node = dataset.segments().required_node(handle).unwrap();
                        let ContentMetadata::Text { token_count, .. } = node.metadata else {
                            continue;
                        };
                        let view = node.bytes.expect("text segment retains its bytes");
                        let text = std::str::from_utf8(dataset.segments().bytes(view).unwrap())
                            .expect("interned text is UTF-8");
                        assert_eq!(
                            token_count as usize,
                            tokenizer.encode(text).unwrap().len(),
                            "batch token count drifted from serial encode for {text:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 7, "every authored text was checked");
    }

    /// A tokenizer whose batch entry point is not its fast path. It counts
    /// `count_batch` calls so a test can prove the composer took the serial
    /// per-text loop instead.
    struct SerialOnlyTokenizer {
        inner: TiktokenTokenizer,
        count_batch_calls: std::sync::atomic::AtomicUsize,
    }

    impl TextTokenizer for SerialOnlyTokenizer {
        fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
            self.inner.encode(text)
        }

        fn count_batch(
            &self,
            texts: &[&str],
        ) -> Vec<aiperf_core::model::exchange::TokenizerResult<usize>> {
            self.count_batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.count_batch(texts)
        }

        fn prefers_batch_encode(&self) -> bool {
            false
        }

        fn decode(
            &self,
            token_ids: &[u32],
        ) -> aiperf_core::model::exchange::TokenizerResult<String> {
            self.inner.decode(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }

        fn name(&self) -> &str {
            "serial-only"
        }
    }

    #[tokio::test]
    async fn single_turn_uses_the_serial_loop_when_batch_is_not_the_fast_path() {
        // A backend that reports `prefers_batch_encode == false` must take the
        // serial per-text loop the composer used before batching, and the
        // interned token counts must still match a scalar encode.
        let source = DatasetSource::Inline(json!([
            {"session_id":"a", "text":"alpha beta gamma"},
            {"session_id":"a", "texts":["delta","epsilon"]}
        ]));
        let load = LoadConfig::new(source);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let tokenizer = SerialOnlyTokenizer {
            inner: TiktokenTokenizer::builtin(),
            count_batch_calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let dataset = registry
            .build_dataset(Some("single-turn"), &load, &config(), &tokenizer)
            .await
            .unwrap();

        assert_eq!(
            tokenizer
                .count_batch_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the composer must not count a batch for a serial-only backend"
        );
        let mut checked = 0;
        for conversation in dataset.conversations() {
            for turn in &conversation.turns {
                for group in &turn.content {
                    for &handle in &group.handles {
                        let node = dataset.segments().required_node(handle).unwrap();
                        let ContentMetadata::Text { token_count, .. } = node.metadata else {
                            continue;
                        };
                        let view = node.bytes.expect("text segment retains its bytes");
                        let text = std::str::from_utf8(dataset.segments().bytes(view).unwrap())
                            .expect("interned text is UTF-8");
                        assert_eq!(
                            token_count as usize,
                            tokenizer.encode(text).unwrap().len(),
                            "serial token count drifted for {text:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 3, "every authored text was checked");
    }

    /// Every interned text and its token count, in conversation and turn order.
    ///
    /// The conversation-level system text the leading-`system` hoist interns is
    /// included: a batch count assigned to the wrong turn shows up here as a
    /// different count on a different text, which is exactly the corruption a
    /// flat in-traversal-order pre-pass produces.
    fn multi_turn_text_signature(dataset: &crate::dataset::Dataset) -> Vec<String> {
        let segments = dataset.segments();
        let mut signature = Vec::new();
        for conversation in dataset.conversations() {
            if let Some(handle) = conversation.system {
                push_text_signature(&mut signature, segments.as_ref(), handle);
            }
            for turn in &conversation.turns {
                signature.push(format!(
                    "turn {:?} input={:?}",
                    turn.role.as_deref().unwrap_or(""),
                    turn.input_tokens
                ));
                for group in &turn.content {
                    for &handle in &group.handles {
                        push_text_signature(&mut signature, segments.as_ref(), handle);
                    }
                }
            }
        }
        signature
    }

    /// Append one interned text segment's count and bytes to the signature.
    fn push_text_signature(
        signature: &mut Vec<String>,
        segments: &dyn aiperf_core::segment_store::SegmentStore,
        handle: Handle,
    ) {
        let node = segments.required_node(handle).unwrap();
        let ContentMetadata::Text { token_count, .. } = node.metadata else {
            return;
        };
        let view = node.bytes.expect("text segment retains its bytes");
        let text =
            std::str::from_utf8(segments.bytes(view).unwrap()).expect("interned text is UTF-8");
        signature.push(format!("text {token_count}:{text}"));
    }

    /// Compose a multi-turn corpus with the leading-`system` hoist enabled.
    async fn compose_multi_turn_with(
        rows: Value,
        tokenizer: &dyn TextTokenizer,
    ) -> crate::dataset::Dataset {
        let load = LoadConfig::new(DatasetSource::Inline(rows));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MultiTurnDatasetLoader),
                Arc::new(MultiTurnComposer),
            ))
            .unwrap();
        let mut compose = config();
        compose.hoist_leading_system_message = true;
        registry
            .build_dataset(Some("multi_turn"), &load, &compose, tokenizer)
            .await
            .unwrap()
    }

    /// The batch count is keyed by `(row, turn)`, so a hoisted or flushed turn
    /// keeps its own count even though it is composed out of traversal order.
    ///
    /// The leading-`system` hoist defers a turn and resolves it on the session's
    /// next turn — or flushes it after every other row. A pre-pass that assigned
    /// counts in traversal order would hand one turn's count to a different
    /// turn, which changes every affected request's input length without
    /// failing anything. This asserts the batch path and the serial path
    /// produce the same text and count for every interned segment.
    #[tokio::test]
    async fn multi_turn_batch_encode_matches_serial_token_counts() {
        // Every authored text carries a distinct word count, so a count handed
        // to the wrong turn cannot coincide with the right one.
        let rows = json!([
            // A session that ends on a deferred system turn: the flush composes
            // it after every other row, so its count is consumed last.
            {"session_id": "flush", "turns": [{"role": "system", "text": "flush"}]},
            // A leading system turn resolved by the next turn: committed as the
            // conversation-level system message.
            {"session_id": "hoist", "turns": [
                {"role": "system", "text": "hoisted system"},
                {"role": "user", "text": "hello there friend"}
            ]},
            // Two consecutive leading system turns: the deferred one is
            // un-hoisted and both dispatch as normal turns.
            {"session_id": "double", "turns": [
                {"role": "system", "text": "first system turn here"},
                {"role": "system", "text": "second system turn here now"},
                {"role": "user", "text": "after both of those long turns"}
            ]},
            // A multi-part system turn: the hoisted text is the parts joined
            // with newlines, whose count is not the sum of the parts' counts.
            {"session_id": "joined", "turns": [
                {"role": "system", "texts": [{"name": "g", "contents": [
                    "sys alpha one two three", "sys beta four five six seven"
                ]}]},
                {"role": "user", "texts": ["u1 alpha", "u2 beta gamma"]}
            ]},
            // A session split across rows: the deferral spans two rows.
            {"session_id": "split", "turns": [{"role": "system", "text": "split system text"}]},
            {"session_id": "split", "turns": [{"role": "user", "text": "split user text here"}]}
        ]);

        // The serial leg runs first, before any warm call can flip the shared
        // tiktoken batch preference.
        let serial_tokenizer = SerialOnlyTokenizer {
            inner: TiktokenTokenizer::builtin(),
            count_batch_calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let serial = compose_multi_turn_with(rows.clone(), &serial_tokenizer).await;
        assert_eq!(
            serial_tokenizer
                .count_batch_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            0,
            "a serial-only backend must not count a batch"
        );

        // A repeated build takes the parallel batch; the counts must not move.
        let batch_tokenizer = RecordingTokenizer::new();
        batch_tokenizer.inner.warm_encode_path();
        batch_tokenizer.inner.warm_encode_path();
        let batch = compose_multi_turn_with(rows, &batch_tokenizer).await;
        assert_eq!(
            batch_tokenizer
                .count_batch_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the warm build must take the parallel batch"
        );
        assert_eq!(
            batch_tokenizer
                .prepare_totals
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            1,
            "the composer must state the corpus total once, before the batch"
        );

        let serial_signature = multi_turn_text_signature(&serial);
        let batch_signature = multi_turn_text_signature(&batch);
        assert_eq!(
            serial_signature, batch_signature,
            "the batch path must intern the same texts with the same counts as the serial path"
        );

        // Guard the corpus shape: the four hoist outcomes above must all be
        // present, or the comparison above proves nothing about deferral.
        let conversations = batch.conversations();
        assert_eq!(conversations.len(), 5, "one conversation per session");
        assert!(
            conversations[0].system.is_none() && conversations[0].turns.len() == 1,
            "the flushed session keeps its system turn as a dispatched turn"
        );
        assert!(
            conversations[1].system.is_some() && conversations[1].turns.len() == 1,
            "the hoisted session interns its system text at conversation level"
        );
        assert!(
            conversations[2].system.is_none() && conversations[2].turns.len() == 3,
            "two consecutive system turns both dispatch"
        );
        assert!(
            conversations[3].system.is_some() && conversations[3].turns.len() == 1,
            "a multi-part system turn still hoists"
        );
        assert!(
            conversations[4].system.is_some() && conversations[4].turns.len() == 1,
            "a deferral spanning two rows still hoists"
        );
        assert_eq!(
            serial_signature
                .iter()
                .filter(|line| line.starts_with("text "))
                .count(),
            11,
            "every interned text was compared"
        );
    }

    /// The pool width the batch-seam tests pin.
    ///
    /// The publication bound scales with the width, so an unpinned width would
    /// make the corpus these tests must build depend on the machine running
    /// them.
    const PINNED_WIDTH: usize = 4;

    /// A tiktoken tokenizer that records the composer's batch seam calls.
    ///
    /// It delegates every call to the real tokenizer, so the rank table is
    /// actually published, and records the total the composer stated and
    /// whether it took the batch.
    struct RecordingTokenizer {
        inner: TiktokenTokenizer,
        prepare_totals: std::sync::Mutex<Vec<usize>>,
        widths: std::sync::Mutex<Vec<usize>>,
        count_batch_calls: std::sync::atomic::AtomicUsize,
    }

    impl RecordingTokenizer {
        fn new() -> Self {
            Self {
                inner: TiktokenTokenizer::builtin(),
                prepare_totals: std::sync::Mutex::new(Vec::new()),
                widths: std::sync::Mutex::new(Vec::new()),
                count_batch_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    impl TextTokenizer for RecordingTokenizer {
        fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
            self.inner.encode(text)
        }

        fn count(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<usize> {
            self.inner.count(text)
        }

        fn count_batch(
            &self,
            texts: &[&str],
        ) -> Vec<aiperf_core::model::exchange::TokenizerResult<usize>> {
            self.count_batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.count_batch(texts)
        }

        fn prepare_encode_path(&self, total_bytes: usize) {
            self.prepare_totals
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(total_bytes);
            self.inner.prepare_encode_path(total_bytes);
        }

        /// Record the width alongside the total and delegate to the real
        /// tokenizer, so the publication bound the test observes is the
        /// scaled one production uses.
        ///
        /// `prepare_batch_for` publishes through `publish_fast_path` directly
        /// rather than through `prepare_encode_path`, so the total is recorded
        /// here too; a recorder that only watched the serial seam would see
        /// nothing once a composer states a width.
        fn prepare_batch_for(&self, total_bytes: usize, parallelism: usize) -> bool {
            self.prepare_totals
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(total_bytes);
            self.widths
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(parallelism);
            self.inner.prepare_batch_for(total_bytes, parallelism)
        }

        /// Pin the width so the corpus this test sizes is deterministic.
        ///
        /// The real width is the test host's pool, which would make the
        /// publication bound — and therefore the corpus the test must build —
        /// depend on the machine running it. The scaled-bound semantics are
        /// what this test proves; the real width is asserted separately.
        fn count_batch_parallelism(&self) -> usize {
            PINNED_WIDTH
        }

        fn prefers_batch_encode_for(&self, total_bytes: usize) -> bool {
            self.inner.prefers_batch_encode_for(total_bytes)
        }

        fn decode(
            &self,
            token_ids: &[u32],
        ) -> aiperf_core::model::exchange::TokenizerResult<String> {
            self.inner.decode(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }

        fn name(&self) -> &str {
            "recording"
        }
    }

    /// A cold build whose corpus crosses the amortize bound publishes the rank
    /// table, takes the parallel batch, and still interns the serial counts.
    ///
    /// The regression this guards: dropping the batch preparation before the
    /// batch leaves the ids and counts identical but runs the whole corpus on
    /// the slow encoder. Both the recorded `prepare_encode_path` total and the
    /// publication state fail if that preparation is removed.
    #[tokio::test]
    async fn a_cold_large_single_turn_build_publishes_the_fast_path_and_takes_the_batch() {
        // The rank table is process-global, so the cold state is only
        // observable in a fresh process.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_cold_large_single_turn_build_publishes_the_fast_path_and_takes_the_batch"
            ),
            &[],
        ) {
            return;
        }
        let tokenizer = RecordingTokenizer::new();
        assert!(
            !tokenizer.inner.fast_path_published(),
            "a fresh process must start with the fast path deferred"
        );

        // Many small rows whose combined authored text crosses the *scaled*
        // bound, with no single row near it: the shape the batch path exists
        // for. The bound is the encoding's serial break-even times the caller's
        // pool width (up to the width at which the speedup saturates), because
        // the preparation is paid once on the calling thread while the
        // unprepared path it replaces is divided across the pool. It is read
        // from the tokenizer under test, so retuning the break-even resizes
        // the corpus instead of leaving it below the bound.
        let bound = tokenizer.inner.publication_bound(PINNED_WIDTH);
        let text = "the quick brown fox jumps over the lazy dog ".repeat(24);
        let row_count = bound.div_ceil(text.len());
        let expected_total = text.len() * row_count;
        assert!(
            expected_total >= bound && text.len() < tokenizer.inner.publication_bound(1),
            "the corpus must cross the width-scaled publication bound ({bound} bytes) with \
             no single row crossing the serial one, got {expected_total} bytes"
        );
        let rows: Vec<Value> = (0..row_count)
            .map(|index| json!({"session_id": format!("s{index}"), "text": text}))
            .collect();

        let load = LoadConfig::new(DatasetSource::Inline(Value::Array(rows)));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(Some("single-turn"), &load, &config(), &tokenizer)
            .await
            .unwrap();

        let totals = tokenizer
            .prepare_totals
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            totals,
            vec![expected_total],
            "the composer must state the corpus total exactly once, before the batch"
        );
        assert_eq!(
            tokenizer
                .widths
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
            vec![PINNED_WIDTH],
            "the composer must state the width of the pool `count_batch` fans out \
             over, not the serial bound"
        );
        assert_eq!(
            tokenizer
                .count_batch_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "a cold build at the bound must take the parallel batch"
        );
        assert!(
            tokenizer.inner.fast_path_published(),
            "the composer must publish the rank table before the batch"
        );

        let mut checked = 0;
        for conversation in dataset.conversations() {
            for turn in &conversation.turns {
                for group in &turn.content {
                    for &handle in &group.handles {
                        let node = dataset.segments().required_node(handle).unwrap();
                        let ContentMetadata::Text { token_count, .. } = node.metadata else {
                            continue;
                        };
                        let view = node.bytes.expect("text segment retains its bytes");
                        let interned = std::str::from_utf8(dataset.segments().bytes(view).unwrap())
                            .expect("interned text is UTF-8");
                        assert_eq!(
                            token_count as usize,
                            tokenizer.encode(interned).unwrap().len(),
                            "batch token count drifted from serial encode"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, row_count, "every authored text was checked");
    }

    #[tokio::test]
    async fn image_uuids_reject_singular_image_field() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s", "image":"http://a/img.png", "image_uuids":["uuid-1"]}
        ]));
        let load = LoadConfig::new(source);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let error = registry
            .build_dataset(
                Some("single-turn"),
                &load,
                &config(),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("singular image field"));
    }

    #[tokio::test]
    async fn uuid_and_strip_dedups_repeated_uuid_within_a_session_but_not_within_one_row() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s", "images":["http://a/img.png","http://a/img.png"], "image_uuids":["dup","dup"]},
            {"session_id":"s", "images":["http://a/img.png"], "image_uuids":["dup"]},
        ]));
        let load = LoadConfig::new(source);
        let mut compose = config();
        compose
            .format_options
            .insert("uuid_and_strip".into(), json!(true));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("single-turn"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turns = &dataset.conversations()[0].turns;
        // Both repeats within the first row keep their payload -- the server
        // resolves that request's cache misses before populating its cache.
        for handle in &turns[0].content[0].handles {
            match (
                dataset.segments().required_node(*handle).unwrap().metadata,
                dataset
                    .segments()
                    .bytes(dataset.segments().view(*handle).unwrap())
                    .unwrap(),
            ) {
                (ContentMetadata::Media { .. }, bytes) => assert!(!bytes.is_empty()),
                other => panic!("expected Media payload, got {other:?}"),
            }
        }
        // The second row's repeat of a uuid observed in an earlier row is stripped.
        let handle = turns[1].content[0].handles[0];
        match (
            dataset.segments().required_node(handle).unwrap().metadata,
            dataset
                .segments()
                .bytes(dataset.segments().view(handle).unwrap())
                .unwrap(),
        ) {
            (ContentMetadata::Media { .. }, bytes) => assert!(bytes.is_empty()),
            other => panic!("expected Media payload, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn uuid_and_strip_preserves_empty_references_isolates_sessions_and_handles_named_groups()
    {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s1", "images":[{"name":"vision","contents":[""],"image_uuids":["u"]}]},
            {"session_id":"s2", "images":[{"name":"vision","contents":["http://a/img.png"],"image_uuids":["u"]}]},
            {"session_id":"s1", "images":[{"name":"vision","contents":["http://a/img.png","http://a/img.png"],"image_uuids":["u","u"]}]},
            {"session_id":"s1", "images":[{"name":"vision","contents":["http://a/img.png"],"image_uuids":["u"]}]}
        ]));
        let load = LoadConfig::new(source);
        let mut compose = config();
        compose
            .format_options
            .insert("uuid_and_strip".into(), json!(true));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("single-turn"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();

        let s1 = dataset
            .conversations()
            .iter()
            .find(|c| c.session_id.as_str() == "s1")
            .unwrap();
        let s2 = dataset
            .conversations()
            .iter()
            .find(|c| c.session_id.as_str() == "s2")
            .unwrap();
        let media_is_empty = |turn: usize, handle: usize| match (
            dataset
                .segments()
                .required_node(s1.turns[turn].content[0].handles[handle])
                .unwrap()
                .metadata,
            dataset
                .segments()
                .bytes(
                    dataset
                        .segments()
                        .view(s1.turns[turn].content[0].handles[handle])
                        .unwrap(),
                )
                .unwrap(),
        ) {
            (ContentMetadata::Media { .. }, bytes) => bytes.is_empty(),
            other => panic!("expected Media payload, got {other:?}"),
        };
        assert!(
            media_is_empty(0, 0),
            "authored UUID-only reference remains empty"
        );
        assert!(
            !media_is_empty(1, 0) && !media_is_empty(1, 1),
            "same-row duplicates survive and empty reference did not seed history"
        );
        assert!(
            media_is_empty(2, 0),
            "later same-session repeat is stripped"
        );
        match (
            dataset
                .segments()
                .required_node(s2.turns[0].content[0].handles[0])
                .unwrap()
                .metadata,
            dataset
                .segments()
                .bytes(
                    dataset
                        .segments()
                        .view(s2.turns[0].content[0].handles[0])
                        .unwrap(),
                )
                .unwrap(),
        ) {
            (ContentMetadata::Media { .. }, bytes) => {
                assert!(!bytes.is_empty(), "sessions are isolated")
            }
            other => panic!("expected Media payload, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn uuid_and_strip_rejects_malformed_named_group_uuid_alignment() {
        for (source, expected) in [
            (
                json!([{"images":[{"name":"vision","contents":["a","b"],"image_uuids":["u"]}]}]),
                "must match contents length",
            ),
            (
                json!([{"images":[{"name":"vision","contents":["a"],"image_uuids":[""]}]}]),
                "must not contain empty strings",
            ),
        ] {
            let load = LoadConfig::new(DatasetSource::Inline(source));
            let mut compose = config();
            compose
                .format_options
                .insert("uuid_and_strip".into(), json!(true));
            let mut registry = LoaderRegistry::new();
            registry
                .register(DatasetFormatRegistration::new(
                    Arc::new(SingleTurnDatasetLoader),
                    Arc::new(SingleTurnComposer),
                ))
                .unwrap();
            let error = registry
                .build_dataset(
                    Some("single-turn"),
                    &load,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "expected {expected:?} in {error:#}"
            );
        }
    }

    #[tokio::test]
    async fn uuid_and_strip_is_rejected_for_multi_turn_loader() {
        let source = DatasetSource::Inline(json!([{"session_id":"s","turns":[{"text":"hi"}]}]));
        let mut load = LoadConfig::new(source);
        load.options.insert("uuid_and_strip".into(), json!(true));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MultiTurnDatasetLoader),
                Arc::new(MultiTurnComposer),
            ))
            .unwrap();
        let error = registry
            .build_dataset(None, &load, &config(), &TiktokenTokenizer::builtin())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("uuid-and-strip"));
    }

    #[tokio::test]
    async fn multi_turn_concatenates_duplicate_session_rows_and_applies_context() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s", "turns":[{"text":"one"}]},
            {"session_id":"s", "turns":[{"text":"two","delay":5}]}
        ]));
        let mut compose = config();
        compose.shared_system_prompt = Some("system".into());
        compose.user_context_prompts = vec!["context".into()];
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MultiTurnDatasetLoader),
                Arc::new(MultiTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                None,
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let conversation = &dataset.conversations()[0];
        assert_eq!(conversation.turns.len(), 2);
        assert_eq!(conversation.turns[1].delay_ms, Some(5.0));
        assert!(conversation.system.is_some());
        assert!(conversation.user_context.is_some());
    }

    #[tokio::test]
    async fn custom_turn_dispatch_fields_reach_the_resolved_endpoint_request() {
        let source = DatasetSource::Inline(json!([{
            "session_id":"dispatch",
            "text":"hello",
            "model":"turn-model",
            "endpoint":"responses",
            "streaming":false,
            "output_length":7,
            "extra_headers":{"x-custom":"yes"},
            "request_parameters":{"api-version":"2026-07"}
        }]));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = Arc::new(
            registry
                .build_dataset(
                    Some("single_turn"),
                    &LoadConfig::new(source),
                    &config(),
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap(),
        );
        let mut session = ConversationSession::new(dataset, SessionId::from("dispatch")).unwrap();
        session.advance_to(0).unwrap();
        let resolver = BuiltinEndpointResolver::default();
        let endpoint = resolver
            .resolve(session.endpoint_override().unwrap())
            .unwrap();
        let mut endpoint_config = EndpointConfig {
            streaming: true,
            use_server_token_count: true,
            ..EndpointConfig::default()
        };
        endpoint_config.endpoint_type = EndpointType::Responses;
        let request = EndpointRequestMaterializer
            .materialize(
                &session,
                endpoint.as_ref(),
                &ModelEndpoint {
                    primary_model_name: "default-model".into(),
                    endpoint: endpoint_config,
                },
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(body["model"], "turn-model");
        assert_eq!(body["stream"], false);
        assert_eq!(body["max_output_tokens"], 7);
        assert_eq!(request.endpoint_path.as_deref(), Some("/v1/responses"));
        assert_eq!(request.headers["x-custom"], "yes");
        assert_eq!(request.parameters["api-version"], "2026-07");
    }

    #[tokio::test]
    async fn streaming_path_survives_a_formatter_without_a_stream_body_field() {
        let source = DatasetSource::Inline(json!([{
            "session_id":"tgi",
            "endpoint":"huggingface_generate",
            "text":"hello",
            "streaming":true,
            "output_length":2
        }]));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = Arc::new(
            registry
                .build_dataset(
                    Some("single_turn"),
                    &LoadConfig::new(source),
                    &config(),
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap(),
        );
        let mut session = ConversationSession::new(dataset, SessionId::from("tgi")).unwrap();
        session.advance_to(0).unwrap();
        let endpoint = BuiltinEndpointResolver::default()
            .resolve(session.endpoint_override().unwrap())
            .unwrap();
        let request = EndpointRequestMaterializer
            .materialize(
                &session,
                endpoint.as_ref(),
                &ModelEndpoint {
                    primary_model_name: "model".into(),
                    endpoint: EndpointConfig {
                        streaming: true,
                        ..EndpointConfig::default()
                    },
                },
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert!(body.get("stream").is_none());
        assert!(request.streaming);
        assert_eq!(request.endpoint_path.as_deref(), Some("/generate_stream"));
    }

    #[tokio::test]
    async fn token_native_composition_promotes_and_validates_extra_token_ids() {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let mut compose = config();
        compose.requires_raw_token_ids = true;
        let dataset = registry
            .build_dataset(
                Some("single_turn"),
                &LoadConfig::new(DatasetSource::Inline(json!([{
                    "extra": {
                        "token_ids": [1, 2, 3],
                        "sampling_params": {"temperature": 0, "max_tokens": 9}
                    },
                    "output_length": 7
                }]))),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();

        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(3));
        assert_eq!(turn.max_tokens, Some(9));
        let token_handle = *turn.body.first().expect("token handle");
        let ContentMetadata::TokenIds { token_ids, .. } = &dataset
            .segments()
            .required_node(token_handle)
            .unwrap()
            .metadata
        else {
            panic!("promoted token IDs must use the token segment domain")
        };

        assert_eq!(&**token_ids, &[1, 2, 3]);
        let extra = turn.extra_body.expect("remaining extra body");
        let ContentMetadata::Raw = &dataset.segments().required_node(extra).unwrap().metadata
        else {
            panic!("remaining sampling parameters must be raw JSON")
        };
        let wire = dataset
            .segments()
            .bytes(dataset.segments().view(extra).unwrap())
            .unwrap();
        let extra: Value = serde_json::from_slice(wire).unwrap();
        assert!(extra.get("token_ids").is_none());
        assert_eq!(extra["sampling_params"]["temperature"], 0);
        assert_eq!(extra["sampling_params"]["max_tokens"], 9);

        for invalid in [
            json!([]),
            json!([true]),
            json!([-1]),
            json!([4_294_967_296_u64]),
        ] {
            let result = registry
                .build_dataset(
                    Some("single_turn"),
                    &LoadConfig::new(DatasetSource::Inline(json!([{
                        "extra": {"token_ids": invalid}
                    }]))),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await;
            assert!(result.is_err());
        }
        for invalid in [
            json!({"extra": {"token_ids": [1], "sampling_params": []}}),
            json!({
                "extra": {
                    "token_ids": [1],
                    "sampling_params": {"max_tokens": 0}
                }
            }),
        ] {
            let result = registry
                .build_dataset(
                    Some("single_turn"),
                    &LoadConfig::new(DatasetSource::Inline(json!([invalid]))),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await;
            assert!(result.is_err());
        }
    }

    #[test]
    fn validation_rejects_mutual_exclusion_and_empty_modalities() {
        for value in [
            json!({"text":"a", "texts":["b"]}),
            json!({"timestamp":1, "delay":1, "text":"a"}),
            json!({"texts":[]}),
            json!({"text":"a", "output_length":0}),
        ] {
            assert!(SingleTurnRow::parse(value, &"fixture").is_err());
        }
    }

    /// Oracle mutual exclusion tests TRUTHINESS, not presence
    /// (`validate_mutually_exclusive_fields`: `if self.text and
    /// self.texts`, `if self.timestamp and self.delay`): falsy operands
    /// (`""`, `0`, `[]`) suppress the error. The accepted empty singular
    /// then wins content selection (the singular field is checked first on
    /// presence).
    #[test]
    fn validation_mutual_exclusion_follows_oracle_truthiness() {
        // Falsy singular + truthy plural: accepted.
        SingleTurnRow::parse(json!({"text":"", "texts":["hello"]}), &"fixture")
            .expect("empty singular suppresses the text/texts exclusion");
        SingleTurnRow::parse(
            json!({"text":"a", "image":"", "images":["i.png"]}),
            &"fixture",
        )
        .expect("empty singular suppresses the image/images exclusion");
        // Empty plural + truthy singular: accepted.
        SingleTurnRow::parse(json!({"text":"a", "texts":[]}), &"fixture")
            .expect("an empty plural list is falsy");
        // Zero timestamp + delay: accepted, both values kept.
        let row = SingleTurnRow::parse(
            json!({"timestamp":0, "delay":1000, "text":"hi"}),
            &"fixture",
        )
        .expect("zero timestamp suppresses the timestamp/delay exclusion");
        assert_eq!(row.timestamp, Some(0.0));
        assert_eq!(row.delay, Some(1000.0));
        // Truthy pairs still reject — plural truthiness is list length, not
        // item content (`[""]` is truthy upstream).
        for value in [
            json!({"text":"a", "texts":["b"]}),
            json!({"text":"a", "texts":[""]}),
            json!({"image":"i.png", "images":["j.png"], "text":"a"}),
            json!({"timestamp":1, "delay":1000, "text":"a"}),
        ] {
            assert!(
                SingleTurnRow::parse(value.clone(), &"fixture").is_err(),
                "truthy pair rejects: {value}"
            );
        }
        // The same truthiness governs nested multi_turn turns.
        MultiTurnRow::parse(
            json!({"session_id":"s", "turns":[{"text":"", "texts":["hello"]}]}),
            &"fixture",
        )
        .expect("nested turn: empty singular suppresses the exclusion");
    }

    /// `output_length` is an oracle pydantic-lax `int | None`: string,
    /// integral-float, and boolean spellings
    /// coerce like its sibling timing fields; the `gt=0` bound still
    /// applies after coercion.
    #[test]
    fn output_length_accepts_oracle_lax_scalars() {
        for (value, want) in [
            (json!("3"), 3),
            (json!(3), 3),
            (json!(3.0), 3),
            (json!(true), 1),
        ] {
            let row = SingleTurnRow::parse(json!({"text":"a", "output_length":value}), &"fixture")
                .unwrap_or_else(|e| panic!("oracle accepts output_length={value}: {e}"));
            assert_eq!(row.output_length, Some(want));
        }
        for value in [json!(false), json!("0"), json!(0), json!(3.5), json!("3.5")] {
            assert!(
                SingleTurnRow::parse(json!({"text":"a", "output_length":value}), &"fixture")
                    .is_err(),
                "oracle rejects output_length={value}"
            );
        }
    }

    #[tokio::test]
    async fn authored_audio_duration_reaches_single_and_multi_turns() {
        let (compose, _resolver) = recording_config();
        let single = build_single_turn_with(
            DatasetSource::Inline(json!([{
                "audio": "first.wav",
                "audio_duration_seconds": "10.0"
            }])),
            &compose,
        )
        .await
        .expect("single_turn accepts one self-reported audio duration");
        assert_eq!(
            single.conversations()[0].turns[0].audio_duration_seconds,
            Some(10.0)
        );

        let multi = build_multi_turn_with(
            DatasetSource::Inline(json!([{
                "session_id": "audio-session",
                "turns": [
                    {"audio": "first.wav", "audio_duration_seconds": 10.0},
                    {"audio": "second.wav", "audio_duration_seconds": 25.0}
                ]
            }])),
            &compose,
        )
        .await
        .expect("multi_turn accepts a distinct duration on each turn");
        let turns = &multi.conversations()[0].turns;
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].audio_duration_seconds, Some(10.0));
        assert_eq!(turns[1].audio_duration_seconds, Some(25.0));
    }

    /// `--inter-turn-delay-cap-seconds` clamps every multi_turn turn's
    /// recorded delay (the loader builds a `DelayCapTracker` and clamps in
    /// `_build_turn`).
    #[tokio::test]
    async fn multi_turn_applies_inter_turn_delay_cap() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s", "turns":[{"text":"one"},{"text":"two","delay":5000},{"text":"three","delay":500}]}
        ]));
        let mut compose = config();
        compose
            .format_options
            .insert("inter_turn_delay_cap_seconds".into(), json!(1.0));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MultiTurnDatasetLoader),
                Arc::new(MultiTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                None,
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns[0].delay_ms, None);
        assert_eq!(turns[1].delay_ms, Some(1000.0), "5000 ms clamps to the cap");
        assert_eq!(
            turns[2].delay_ms,
            Some(500.0),
            "below the cap passes through"
        );
    }

    /// The single_turn path passes authored delays through uncapped
    /// (no `DelayCapTracker` there).
    #[tokio::test]
    async fn single_turn_does_not_cap_authored_delays() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s", "text":"one"},
            {"session_id":"s", "text":"two", "delay":5000}
        ]));
        let mut compose = config();
        compose
            .format_options
            .insert("inter_turn_delay_cap_seconds".into(), json!(1.0));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                None,
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns[1].delay_ms, Some(5000.0), "single_turn never clamps");
    }

    /// With a falsy singular and a truthy plural both present (accepted per
    /// the oracle's truthiness guard), the singular wins content selection:
    /// the turn carries the empty singular text, not the plural batch.
    #[tokio::test]
    async fn multi_turn_falsy_singular_wins_over_plural() {
        let source = DatasetSource::Inline(json!([
            {"session_id":"s", "turns":[{"text":"", "texts":["hello"]},{"text":"two"}]}
        ]));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MultiTurnDatasetLoader),
                Arc::new(MultiTurnComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                None,
                &LoadConfig::new(source),
                &config(),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns.len(), 2);
        assert_eq!(
            turns[0].input_tokens,
            Some(0),
            "the empty singular text wins over the plural batch"
        );
        assert!(
            turns[1].input_tokens.unwrap_or(0) > 0,
            "the second turn carries its text"
        );
    }

    /// Streaming general composition: two batches through `Composer` plus
    /// `new_layer()` after each yields identical content as single-pass,
    /// with cross-window dedup and stable session ids.
    #[test]
    fn windowed_two_batch_matches_single_pass() {
        let batch_0: Vec<Value> = (0..5)
            .map(|i| {
                json!({"text": format!("alpha prompt {i}"),
                       "output_length": 32})
            })
            .collect();
        // batch_1 has the exact same prompt texts — every `intern_text` call
        // should hit the builder's frozen candidate index and return the layer-0
        // handle, so layer 1 stays empty.
        let batch_1: Vec<Value> = (0..5)
            .map(|i| {
                json!({"text": format!("alpha prompt {i}"),
                       "output_length": 32})
            })
            .collect();

        let tokenizer = TiktokenTokenizer::builtin();
        let config = ComposeConfig::new("model", RngRoot::new(Some(42)));

        // ── single-pass reference ──
        let all_rows: Vec<RawRow> = batch_0
            .iter()
            .chain(batch_1.iter())
            .enumerate()
            .map(|(index, value)| RawRow {
                source_scope: None,
                value: value.clone(),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline { index },
            })
            .collect();
        let mut ref_builder = LayeredSegmentBuilder::new();
        let ref_convs = SingleTurnComposer
            .compose(
                all_rows,
                &config,
                &tokenizer,
                &mut ref_builder,
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut SessionIdGenerator::new("session"),
            )
            .unwrap();
        let ref_store = ref_builder.freeze().unwrap();

        // ── two-window composition ──
        let mut builder = LayeredSegmentBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");

        // Window 1
        let w0_rows: Vec<RawRow> = batch_0
            .iter()
            .enumerate()
            .map(|(index, value)| RawRow {
                source_scope: None,
                value: value.clone(),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline { index },
            })
            .collect();
        let w0_convs = SingleTurnComposer
            .compose(
                w0_rows,
                &config,
                &tokenizer,
                &mut builder,
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut session_ids,
            )
            .unwrap();
        builder.new_layer().unwrap();

        // Window 2 — exact same prompt texts → all dedup via the frozen candidate index
        // from layer 0. The builder's current pool stays empty.
        let w1_rows: Vec<RawRow> = batch_1
            .iter()
            .enumerate()
            .map(|(index, value)| RawRow {
                source_scope: None,
                value: value.clone(),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline {
                    index: index + batch_0.len(),
                },
            })
            .collect();
        let w1_convs = SingleTurnComposer
            .compose(
                w1_rows,
                &config,
                &tokenizer,
                &mut builder,
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut session_ids,
            )
            .unwrap();
        // freeze() calls new_layer() internally, but current_pool is empty
        // so it's a no-op — the final store has one layer only.
        let windowed_store = builder.freeze().unwrap();

        // ── assertions ──

        // same total segment count
        assert_eq!(
            windowed_store.len(),
            ref_store.len(),
            "windowed segment count matches single-pass"
        );

        // one layer in windowed store (explicit new_layer after w0 froze
        // its 5 segments, freeze() no-op because batch_1 deduped to zero)
        let mut layers = std::collections::BTreeMap::<u32, usize>::new();
        for handle in windowed_store.handles() {
            *layers.entry(handle.layer()).or_default() += 1;
        }
        assert_eq!(
            layers.len(),
            1,
            "one layer — freeze() no-op after full dedup"
        );
        assert_eq!(layers[&0], 5, "layer 0 has 5 segments");

        // same number of conversations
        assert_eq!(
            w0_convs.len() + w1_convs.len(),
            ref_convs.len(),
            "windowed conversation count matches single-pass"
        );

        // session ids are durable across windows: the generator counter
        // persisted, so w0 gets session_000000–session_000004 and w1 gets
        // session_000005–session_000009 — no duplicates.
        let mut all_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
        for conv in w0_convs.iter().chain(w1_convs.iter()) {
            let id = conv.session_id.as_str().to_string();
            assert!(
                all_ids.insert(id),
                "duplicate session id {} across windows",
                conv.session_id
            );
        }

        // every segment in the reference store has the same content ID as
        // its layer-0 counterpart in the windowed store (Handle::from_parts(0, i)
        // in both — dedup preserved the same local indices).
        for i in 0..ref_store.len() {
            let h = Handle::from_parts(0, i as u32);
            assert_eq!(
                ref_store.canonical_id(h).unwrap(),
                windowed_store.canonical_id(h).unwrap(),
                "segment {i} content ids match between single-pass and windowed"
            );
        }

        // windowed conversations carry the same turn handles as reference
        // (the intern_text calls returned the same layer-0 handles despite
        // running after new_layer(), because exact content dedup matched).
        for (ref_conv, win_conv) in ref_convs.iter().zip(w0_convs.iter().chain(w1_convs.iter())) {
            for (ref_turn, win_turn) in ref_conv.turns.iter().zip(win_conv.turns.iter()) {
                for (ref_cg, win_cg) in ref_turn.content.iter().zip(win_turn.content.iter()) {
                    assert_eq!(
                        ref_cg.handles, win_cg.handles,
                        "turn content handles match for session {}",
                        ref_conv.session_id
                    );
                }
            }
        }
    }

    /// Streaming composition with genuinely new content per window: each
    /// batch contributes distinct text, so both layers are non-empty.
    /// The test verifies cross-layer segment id consistency and durable
    /// session ids continuing from window 0's counter position.
    #[test]
    fn windowed_two_batch_distinct_content_multi_layer() {
        let batch_0: Vec<Value> = (0..5)
            .map(|i| json!({"text": format!("first window {i}"), "output_length": 32}))
            .collect();
        let batch_1: Vec<Value> = (0..5)
            .map(|i| json!({"text": format!("second window {i}"), "output_length": 32}))
            .collect();

        let tokenizer = TiktokenTokenizer::builtin();
        let config = ComposeConfig::new("model", RngRoot::new(Some(42)));

        // ── single-pass reference ──
        let all_rows: Vec<RawRow> = batch_0
            .iter()
            .chain(batch_1.iter())
            .enumerate()
            .map(|(index, value)| RawRow {
                source_scope: None,
                value: value.clone(),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline { index },
            })
            .collect();
        let mut ref_builder = LayeredSegmentBuilder::new();
        let ref_convs = SingleTurnComposer
            .compose(
                all_rows,
                &config,
                &tokenizer,
                &mut ref_builder,
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut SessionIdGenerator::new("session"),
            )
            .unwrap();
        let ref_store = ref_builder.freeze().unwrap();

        // ── two-window composition ──
        let mut builder = LayeredSegmentBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");

        let w0_rows: Vec<RawRow> = batch_0
            .iter()
            .enumerate()
            .map(|(index, value)| RawRow {
                source_scope: None,
                value: value.clone(),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline { index },
            })
            .collect();
        let w0_convs = SingleTurnComposer
            .compose(
                w0_rows,
                &config,
                &tokenizer,
                &mut builder,
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut session_ids,
            )
            .unwrap();
        builder.new_layer().unwrap();

        let w1_rows: Vec<RawRow> = batch_1
            .iter()
            .enumerate()
            .map(|(index, value)| RawRow {
                source_scope: None,
                value: value.clone(),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline {
                    index: index + batch_0.len(),
                },
            })
            .collect();
        let w1_convs = SingleTurnComposer
            .compose(
                w1_rows,
                &config,
                &tokenizer,
                &mut builder,
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut session_ids,
            )
            .unwrap();
        let windowed_store = builder.freeze().unwrap();

        // ── assertions ──

        assert_eq!(
            windowed_store.len(),
            ref_store.len(),
            "total segment count matches single-pass"
        );

        let mut layers = std::collections::BTreeMap::<u32, usize>::new();
        for handle in windowed_store.handles() {
            *layers.entry(handle.layer()).or_default() += 1;
        }
        assert_eq!(layers.len(), 2, "two distinct layers");
        assert_eq!(layers[&0], 5, "layer 0: first window's 5 segments");
        assert_eq!(layers[&1], 5, "layer 1: second window's 5 segments");

        // Segment ids in layer 0 match single-pass's first 5
        for i in 0..5 {
            let h = Handle::from_parts(0, i as u32);
            assert_eq!(
                ref_store.canonical_id(h).unwrap(),
                windowed_store.canonical_id(h).unwrap(),
                "layer 0 segment {i}"
            );
        }
        // Layer 1's segment ids correspond to ref store's handles
        // 5–9 (single-pass interned them at local indices 5–9).
        // In the windowed store they're at layer-1 local 0–4.
        for i in 0..5 {
            let ref_h = Handle::from_parts(0, (5 + i) as u32);
            let win_h = Handle::from_parts(1, i as u32);
            assert_eq!(
                ref_store.canonical_id(ref_h).unwrap(),
                windowed_store.canonical_id(win_h).unwrap(),
                "layer 1 segment {i}"
            );
        }

        // Conversation turn handles may differ between single-pass and
        // windowed because the same content lives at different
        // layer:local positions. content IDs must match instead.
        for (win_conv, ref_conv) in w0_convs.iter().chain(w1_convs.iter()).zip(ref_convs.iter()) {
            for (win_turn, ref_turn) in win_conv.turns.iter().zip(ref_conv.turns.iter()) {
                for (win_cg, ref_cg) in win_turn.content.iter().zip(ref_turn.content.iter()) {
                    assert_eq!(
                        win_cg.handles.len(),
                        ref_cg.handles.len(),
                        "handle count match for session {}",
                        win_conv.session_id
                    );
                    for (&wh, &rh) in win_cg.handles.iter().zip(ref_cg.handles.iter()) {
                        assert_eq!(
                            windowed_store.canonical_id(wh).unwrap(),
                            ref_store.canonical_id(rh).unwrap(),
                            "segment content matches for session {}",
                            win_conv.session_id
                        );
                    }
                }
            }
        }

        // session ids are unique across windows — the durable counter
        // continues from w0's index 5 for w1
        assert_eq!(w0_convs[0].session_id.as_str(), "session_000000");
        assert_eq!(w1_convs[0].session_id.as_str(), "session_000005");
    }

    #[tokio::test]
    async fn all_empty_string_record_is_rejected() {
        // Escalated divergence: the oracle's truthiness-based
        // `_has_any_modality` accepts a record whose every content string is
        // empty; native requires one non-empty string and rejects the dataset.
        // The boundaries converge: `texts: []` rejects on both engines, and a
        // mixed `["", "real"]` record is accepted identically.
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(SingleTurnDatasetLoader),
                Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let build = |rows: serde_json::Value| {
            let registry = &registry;
            async move {
                registry
                    .build_dataset(
                        Some("single-turn"),
                        &LoadConfig::new(DatasetSource::Inline(rows)),
                        &config(),
                        &TiktokenTokenizer::builtin(),
                    )
                    .await
            }
        };
        // `Dataset` has no `Debug` impl, so `expect_err` is unavailable; the
        // let-else form keeps the same assertion without that bound.
        let Err(error) = build(json!([{"texts": [""]}])).await else {
            panic!("all-empty record must reject");
        };
        assert!(
            matches!(&error, DatasetError::Validation(message) if message.contains("at least one modality must be provided")),
            "all-empty record must reject naming the modality rule, got: {error}"
        );
        assert!(
            build(json!([{"texts": []}])).await.is_err(),
            "`texts: []` rejects on both engines"
        );
        assert!(
            build(json!([{"texts": ["", "real"]}])).await.is_ok(),
            "a mixed empty/non-empty record is accepted identically to the oracle"
        );
    }

    /// Positional JSON-array rows and named groups require objects,
    /// matching the random_pool guard and the pydantic dictionary
    /// contract. Serde positional struct decoding must not admit arrays.
    #[test]
    fn positional_single_turn_rows_and_groups_require_objects() {
        for row in [
            json!([null, null, null, "hello"]),
            json!(["hello"]),
            json!([]),
        ] {
            let error = SingleTurnRow::parse(row, &"case")
                .expect_err("positional row must refuse")
                .to_string();
            assert!(
                error.contains("case: single_turn row must be a JSON object"),
                "{error}"
            );
        }

        // Positional named groups in all four plural fields refuse; object
        // groups keep their admission.
        for field in ["texts", "images", "audios", "videos"] {
            let control = if field == "texts" {
                json!({"image": "control"})
            } else {
                json!({"text": "control"})
            };
            let mut row = control.clone();
            row[field] = json!([["gname", ["a", "b"]]]);
            let error = SingleTurnRow::parse(row, &"case")
                .expect_err("positional group must refuse")
                .to_string();
            assert!(
                error.contains(&format!(
                    "case: single_turn {field} entries must be strings or JSON objects"
                )),
                "{error}"
            );

            let mut object_row = control;
            object_row[field] = json!([{"name": "gname", "contents": ["a", "b"]}]);
            SingleTurnRow::parse(object_row, &"case")
                .unwrap_or_else(|e| panic!("{field} object group keeps admission: {e}"));
        }

        // An ordinary object row is unaffected.
        SingleTurnRow::parse(json!({"text": "hello"}), &"case").expect("object row parses");
    }

    /// `multi_turn` positional rows and positional turns nested in
    /// `turns` are refused on the same boundary.
    #[test]
    fn positional_multi_turn_rows_and_turns_require_objects() {
        let error = MultiTurnRow::parse(json!(["sess", [{"text": "hi"}]]), &"case")
            .expect_err("positional row must refuse")
            .to_string();
        assert!(
            error.contains("case: multi_turn row must be a JSON object"),
            "{error}"
        );

        let error = MultiTurnRow::parse(json!({"turns": [[null, null, null, "hi"]]}), &"case")
            .expect_err("positional turn must refuse")
            .to_string();
        assert!(
            error.contains("case: multi_turn turns entries must be JSON objects"),
            "{error}"
        );

        let error = MultiTurnRow::parse(json!({"turns": [{"texts": [["g", ["a"]]]}]}), &"case")
            .expect_err("positional group inside a turn must refuse")
            .to_string();
        assert!(
            error.contains("case: multi_turn turn texts entries must be strings or JSON objects"),
            "{error}"
        );

        // An ordinary object row with an object group turn is unaffected.
        MultiTurnRow::parse(
            json!({"session_id": "s", "turns": [{"texts": [{"name": "g", "contents": ["a"]}]}]}),
            &"case",
        )
        .expect("object row with object group turn parses");
    }

    /// The positional refusal boundary holds at every source mode.
    /// Flat-inline and file rows reach the guard; named-inline maps and
    /// directories are not single_turn/multi_turn source modes on either
    /// engine — the oracle's FileDataset reserves dict-of-lists records for
    /// random_pool (`_validate_source_xor`) and both engines refuse
    /// directory paths for these loaders — so those modes are asserted as
    /// refusals here (admission parity; the diagnostics differ by design).
    #[tokio::test]
    async fn positional_single_turn_refused_at_every_source_mode() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        let positional_row = json!([null, null, null, "hello"]);
        let positional_group = json!({"texts": [["g", ["a"]]]});
        let object_row = json!({"text": "hello"});

        // Flat-inline: the guard fires with the inline origin.
        let error = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(json!([
                positional_row.clone()
            ]))))
            .await
            .expect_err("flat-inline positional row must refuse")
            .to_string();
        assert!(
            error.contains("inline record 0: single_turn row must be a JSON object"),
            "{error}"
        );
        let error = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(json!([
                positional_group.clone()
            ]))))
            .await
            .expect_err("flat-inline positional group must refuse")
            .to_string();
        assert!(
            error.contains(
                "inline record 0: single_turn texts entries must be strings or JSON objects"
            ),
            "{error}"
        );
        SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(json!([
                object_row.clone()
            ]))))
            .await
            .expect("flat-inline object control accepted");

        // File: the guard fires with the file:line origin.
        std::fs::write(&path, format!("{positional_row}\n")).unwrap();
        let error = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
            .await
            .expect_err("file positional row must refuse")
            .to_string();
        assert!(
            error.contains("rows.jsonl:1: single_turn row must be a JSON object"),
            "{error}"
        );
        std::fs::write(&path, format!("{object_row}\n")).unwrap();
        SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
            .await
            .expect("file object control accepted");

        // Named-inline: not a single_turn source mode (reserved for
        // random_pool on both engines) — the whole map is one content-less
        // row and refuses on content validation.
        let error = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(json!({
                "queries": [object_row.clone()]
            }))))
            .await
            .expect_err("named-inline map must refuse for single_turn")
            .to_string();
        assert!(
            error.contains("at least one modality must be provided"),
            "{error}"
        );

        // Directory: unsupported for this loader (random_pool walks
        // directories; the oracle dies with IsADirectoryError).
        SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(
                directory.path().to_path_buf(),
            )))
            .await
            .expect_err("directory source must refuse for single_turn");
    }

    /// `multi_turn` refuses positional rows/turns at every source
    /// mode, with the same named-inline and directory dispositions.
    #[tokio::test]
    async fn positional_multi_turn_refused_at_every_source_mode() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        let positional_row = json!(["sess", [{"text": "hi"}]]);
        let positional_turn = json!({"turns": [[null, null, null, "hi"]]});
        let nested_group = json!({"turns": [{"texts": [["g", ["a"]]]}]});
        let object_row = json!({"session_id": "s", "turns": [{"text": "hi"}]});

        // Flat-inline: row-level, turn-level, and nested-group refusals.
        for (row, message) in [
            (
                positional_row.clone(),
                "inline record 0: multi_turn row must be a JSON object",
            ),
            (
                positional_turn.clone(),
                "inline record 0: multi_turn turns entries must be JSON objects",
            ),
            (
                nested_group.clone(),
                "inline record 0: multi_turn turn texts entries must be strings or JSON objects",
            ),
        ] {
            let error = MultiTurnDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Inline(json!([row]))))
                .await
                .expect_err("flat-inline positional shape must refuse")
                .to_string();
            assert!(error.contains(message), "{error}");
        }
        MultiTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(json!([
                object_row.clone()
            ]))))
            .await
            .expect("flat-inline object control accepted");

        // File.
        std::fs::write(&path, format!("{positional_row}\n")).unwrap();
        let error = MultiTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
            .await
            .expect_err("file positional row must refuse")
            .to_string();
        assert!(
            error.contains("rows.jsonl:1: multi_turn row must be a JSON object"),
            "{error}"
        );
        std::fs::write(&path, format!("{object_row}\n")).unwrap();
        MultiTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
            .await
            .expect("file object control accepted");

        // Named-inline: reserved for random_pool on both engines.
        MultiTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(json!({
                "queries": [object_row.clone()]
            }))))
            .await
            .expect_err("named-inline map must refuse for multi_turn");

        // Directory.
        MultiTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(
                directory.path().to_path_buf(),
            )))
            .await
            .expect_err("directory source must refuse for multi_turn");
    }

    // ── single_turn compose fan-out ─────────────────────────────────────────
    //
    // The fan-out stages rows into private writers and merges them, so the only
    // claim that matters is that the composed corpus is unchanged. These tests
    // compose the same rows through the serial loop and the forced fan-out and
    // compare a canonical rendering in which every handle is resolved to its
    // metadata and exact bytes.

    /// Resolve one handle into a stable, exact rendering.
    fn render_handle(segments: &LayeredSegmentBuilder, handle: Handle) -> String {
        let node = segments
            .required_node(handle)
            .expect("a composed handle resolves in its store");
        let bytes = node
            .bytes
            .map(|view| segments.bytes(view).expect("a node's byte view resolves"))
            .unwrap_or_default();
        format!("{:?}|{:?}", node.metadata, bytes)
    }

    /// A canonical rendering of everything a conversation holds, with every
    /// handle resolved to its metadata and bytes.
    fn compose_identity_dump(
        conversations: &[Conversation],
        segments: &LayeredSegmentBuilder,
    ) -> String {
        let mut out = String::new();
        for conversation in conversations {
            out.push_str(&format!(
                "conv {:?} ctx={:?}\n",
                conversation.session_id.as_str(),
                conversation.context_mode
            ));
            for (label, handle) in [
                ("system", conversation.system),
                ("user_context", conversation.user_context),
            ] {
                if let Some(handle) = handle {
                    out.push_str(&format!("  {label} {}\n", render_handle(segments, handle)));
                }
            }
            for (index, turn) in conversation.turns.iter().enumerate() {
                out.push_str(&format!(
                    "  turn {index} role={:?} model={:?} endpoint={:?} max_tokens={:?} \
                     streaming={:?} input_tokens={:?} tool_tokens={} ts={:?} delay={:?}\n",
                    turn.role,
                    turn.model,
                    turn.endpoint,
                    turn.max_tokens,
                    turn.streaming,
                    turn.input_tokens,
                    turn.tool_tokens,
                    turn.timestamp_ms,
                    turn.delay_ms,
                ));
                for group in &turn.content {
                    out.push_str(&format!(
                        "    group {:?} {:?} uuids={:?}\n",
                        group.kind, group.name, group.uuids
                    ));
                    for handle in &group.handles {
                        out.push_str(&format!("      {}\n", render_handle(segments, *handle)));
                    }
                }
                for (label, handle) in [
                    ("raw_messages", turn.raw_messages),
                    ("tools", turn.tools),
                    ("raw_system", turn.raw_system),
                    ("extra_body", turn.extra_body),
                    ("extra_headers", turn.extra_headers),
                    ("request_parameters", turn.request_parameters),
                ] {
                    if let Some(handle) = handle {
                        out.push_str(&format!(
                            "    {label} {}\n",
                            render_handle(segments, handle)
                        ));
                    }
                }
                for handle in &turn.body {
                    out.push_str(&format!("    body {}\n", render_handle(segments, *handle)));
                }
                // `Turn::relocate_handles` treats the patch edges specially, so
                // the dump must render them or a relocation bug in them would
                // pass unnoticed.
                if let Some(patch) = &turn.message_patch {
                    for (label, handle) in
                        [("patch.before", patch.before), ("patch.after", patch.after)]
                    {
                        if let Some(handle) = handle {
                            out.push_str(&format!(
                                "    {label} {}\n",
                                render_handle(segments, handle)
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    /// Wrap raw JSON rows in the untyped channel so the composer parses them.
    fn untyped_rows(rows: &[Value]) -> Vec<RawRow> {
        rows.iter()
            .cloned()
            .enumerate()
            .map(|(index, value)| RawRow {
                source_scope: None,
                value,
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline { index },
            })
            .collect()
    }

    /// Compose `rows` through both legs and return
    /// `(serial dump, serial node count, parallel dump, parallel node count)`.
    fn compose_both_legs(rows: &[Value], config: &ComposeConfig) -> (String, usize, String, usize) {
        let tokenizer = TiktokenTokenizer::builtin();
        let raw = untyped_rows(rows);

        let mut serial_segments = LayeredSegmentBuilder::new();
        let (serial, serial_parallel) = SingleTurnComposer
            .compose_inner_with_mode(
                raw.clone(),
                config,
                &tokenizer,
                &mut serial_segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Serial,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect("the serial leg composes");
        assert!(!serial_parallel, "the serial leg must not fan out");

        let mut parallel_segments = LayeredSegmentBuilder::new();
        let (parallel, parallel_parallel) = SingleTurnComposer
            .compose_inner_with_mode(
                raw,
                config,
                &tokenizer,
                &mut parallel_segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Parallel,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect("the parallel leg composes");
        assert!(parallel_parallel, "the forced parallel leg must fan out");

        (
            compose_identity_dump(&serial, &serial_segments),
            serial_segments.len(),
            compose_identity_dump(&parallel, &parallel_segments),
            parallel_segments.len(),
        )
    }

    #[test]
    fn parallel_compose_propagates_rng_policy_to_worker_construction() {
        use aiperf_core::rng::{
            ConfiguredRandomGenerator, RuntimeRngBackend, configured_runtime_rng_backend,
            with_runtime_rng_backend,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::parallel_compose_propagates_rng_policy_to_worker_construction"
            ),
            &[("AIPERF_RNG_BACKEND", Some("rust"))],
        ) {
            return;
        }
        struct PolicyTokenizer {
            expected: RuntimeRngBackend,
            caller: std::thread::ThreadId,
            calls: AtomicUsize,
            inner: TiktokenTokenizer,
        }
        impl TextTokenizer for PolicyTokenizer {
            fn encode(
                &self,
                text: &str,
            ) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
                assert_ne!(
                    std::thread::current().id(),
                    self.caller,
                    "must observe a worker, not the caller"
                );
                assert_eq!(
                    configured_runtime_rng_backend(),
                    self.expected,
                    "worker lost the captured RNG policy"
                );
                let generator = ConfiguredRandomGenerator::from_seed_or_entropy(Some(7));
                assert!(matches!(
                    (self.expected, generator),
                    (
                        RuntimeRngBackend::Python,
                        ConfiguredRandomGenerator::Python(_)
                    ) | (RuntimeRngBackend::Rust, ConfiguredRandomGenerator::Rust(_))
                ));
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.encode(text)
            }
            fn prepare_batch_for(&self, _: usize, _: usize) -> bool {
                false
            }
            fn decode(&self, ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
                self.inner.decode(ids)
            }
            fn bos_token_id(&self) -> Option<u32> {
                self.inner.bos_token_id()
            }
            fn eos_token_id(&self) -> Option<u32> {
                self.inner.eos_token_id()
            }
            fn name(&self) -> &str {
                "worker-rng-policy"
            }
        }
        assert_eq!(configured_runtime_rng_backend(), RuntimeRngBackend::Rust);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let config = ComposeConfig::new("model", RngRoot::new(Some(7)));
        let rows: Vec<_> = (0..32).map(|index| json!({"session_id": format!("session-{index}"), "text": format!("worker prompt {index}"), "output_length": 2})).collect();
        for expected in [RuntimeRngBackend::Python, RuntimeRngBackend::Rust] {
            let tokenizer = PolicyTokenizer {
                expected,
                caller: std::thread::current().id(),
                calls: AtomicUsize::new(0),
                inner: TiktokenTokenizer::builtin(),
            };
            let mut segments = LayeredSegmentBuilder::new();
            let (conversations, parallel) = with_runtime_rng_backend(expected, || {
                SingleTurnComposer
                    .compose_inner_with_mode(
                        untyped_rows(&rows),
                        &config,
                        &tokenizer,
                        &mut segments,
                        &mut SessionIdGenerator::new("session"),
                        None,
                        ComposeMode::Parallel,
                        4,
                        Some(&pool),
                    )
                    .unwrap()
            });
            assert!(parallel, "must exercise the actual parallel composer");
            assert_eq!(conversations.len(), 32);
            assert_eq!(tokenizer.calls.load(Ordering::Relaxed), 32);
            assert_eq!(configured_runtime_rng_backend(), RuntimeRngBackend::Rust);
            assert_eq!(
                pool.install(configured_runtime_rng_backend),
                RuntimeRngBackend::Rust,
                "worker scope must restore native policy"
            );
        }
    }

    /// The fan-out must reproduce the serial corpus exactly on every shape the
    /// single_turn loader admits.
    #[test]
    fn parallel_compose_matches_serial_on_every_corpus_shape() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let config = ComposeConfig::new("model", RngRoot::new(Some(1)));

        // A text larger than the staging writer's chunk target. A `ByteView` is
        // single-chunk by construction, so an oversized node gets its own
        // dedicated chunk rather than spanning several; this exercises that
        // dedicated-chunk path through `adopt_one`, including its
        // unreferenced-oversized-chunk handling.
        let oversized_text = "chunk-spanning-payload ".repeat(16 * 1024);

        let corpora: Vec<(&str, Vec<Value>)> = vec![
            (
                "single-turn",
                vec![
                    json!({"session_id": "s0", "text": "alpha", "output_length": 8, "timestamp": 1.5}),
                    json!({"session_id": "s1", "text": "beta", "delay": 2.0, "role": "user"}),
                    json!({"text": "generated session"}),
                    json!({"texts": ["one", "two", "three"]}),
                    json!({"texts": [{"name": "named", "contents": ["a", "b"]}]}),
                    json!({"session_id": "s5", "text": "gamma"}),
                ],
            ),
            (
                // Each session's rows are non-contiguous in file order, so the
                // fan-out has to group before it can give one worker a whole
                // conversation.
                "multi-turn interleaved",
                vec![
                    json!({"session_id": "a", "text": "a1"}),
                    json!({"session_id": "b", "text": "b1"}),
                    json!({"session_id": "a", "text": "a2"}),
                    json!({"session_id": "c", "text": "c1"}),
                    json!({"session_id": "b", "text": "b2"}),
                    json!({"session_id": "a", "text": "a3"}),
                    json!({"session_id": "c", "text": "c2"}),
                ],
            ),
            (
                // Repeated content must collapse to one node, whether the repeat
                // is inside one session or across two.
                "duplicate rows",
                vec![
                    json!({"session_id": "d0", "text": "identical payload"}),
                    json!({"session_id": "d1", "text": "identical payload"}),
                    json!({"session_id": "d0", "text": "identical payload"}),
                    json!({"text": "identical payload"}),
                ],
            ),
            (
                "oversized node",
                vec![
                    json!({"session_id": "big", "text": oversized_text}),
                    json!({"session_id": "small", "text": "tail"}),
                ],
            ),
        ];

        for (label, rows) in corpora {
            let (serial, serial_nodes, parallel, parallel_nodes) =
                compose_both_legs(&rows, &config);
            assert_eq!(
                serial, parallel,
                "{label}: the fan-out changed the composed corpus"
            );
            assert_eq!(
                serial_nodes, parallel_nodes,
                "{label}: the fan-out changed the deduplicated node set"
            );
        }
    }

    /// A non-identity corpus whose texts have distinct lengths, with a batch
    /// total above the tokenizer's spawn break-even so the precomputed-count
    /// path is taken deterministically.
    ///
    /// The counts are gathered in file order and the rows are composed in
    /// conversation order. If the two are not reordered together, a repeated
    /// session's second turn silently receives another session's count — which
    /// feeds both `Turn::input_tokens` and the interned node's token-count
    /// metadata. The other corpora cannot catch it: their only non-identity
    /// shapes use uniform-length texts, so a swapped count is an equal count.
    #[test]
    fn parallel_compose_keeps_batch_token_counts_aligned_with_reordered_rows() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        // Distinct lengths, and a total above `BATCH_SPAWN_AMORTIZE_BYTES`
        // (512 KiB), so `prepare_batch_for` takes the batch regardless of
        // whether another test in this binary already warmed the encoder.
        //
        // The last row carries two authored texts, so it contributes TWO counts.
        // A row's counts are addressed by a per-row offset table, and that table
        // only matters for a row contributing more than one — a naive
        // `counts[row_index]` would pass a corpus of one-text rows.
        let first_a = "x".repeat(100_000);
        let first_b = "x".repeat(150_000);
        let second_a = "x".repeat(200_000);
        let second_b = "x".repeat(250_000);
        let grouped_a = ("x".repeat(50_000), "x".repeat(60_000));
        let rows = vec![
            json!({"session_id": "a", "text": first_a.clone()}),
            json!({"session_id": "b", "text": first_b.clone()}),
            json!({"session_id": "a", "text": second_a.clone()}),
            json!({"session_id": "b", "text": second_b.clone()}),
            json!({"session_id": "a", "texts": [grouped_a.0.clone(), grouped_a.1.clone()]}),
        ];

        let (serial, serial_nodes, parallel, parallel_nodes) = compose_both_legs(&rows, &config);
        assert_eq!(serial, parallel, "the fan-out changed the composed corpus");
        assert_eq!(serial_nodes, parallel_nodes);

        let tokenizer = TiktokenTokenizer::builtin();
        let mut segments = LayeredSegmentBuilder::new();
        let (conversations, used_parallel) = SingleTurnComposer
            .compose_inner_with_mode(
                untyped_rows(&rows),
                &config,
                &tokenizer,
                &mut segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Parallel,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect("the parallel leg composes");
        assert!(used_parallel, "the forced parallel leg must fan out");

        let session_a = conversations
            .iter()
            .find(|conversation| conversation.session_id.as_str() == "a")
            .expect("session a composes");
        let counts: Vec<u64> = session_a
            .turns
            .iter()
            .map(|turn| turn.input_tokens.expect("a text turn records its count"))
            .collect();
        assert_eq!(counts.len(), 3);
        assert_eq!(
            counts[0],
            tokenizer.count(&first_a).expect("the first text counts") as u64,
            "the first turn of session a must carry its own count"
        );
        assert_eq!(
            counts[1],
            tokenizer.count(&second_a).expect("the second text counts") as u64,
            "the second turn of session a must carry its own count, not another row's"
        );
        assert_eq!(
            counts[2],
            tokenizer
                .count(&grouped_a.0)
                .expect("the first grouped text counts") as u64
                + tokenizer
                    .count(&grouped_a.1)
                    .expect("the second grouped text counts") as u64,
            "a two-text row must receive both of its own counts, not one and not another row's"
        );
    }

    /// The segment-store layout must not depend on the host's CPU count.
    ///
    /// `adopt_layers` publishes one layer per range and `SegmentStoreArchive`
    /// encodes the layer partition and chunk numbering, so a range count derived
    /// from `available_parallelism` would make the same dataset produce
    /// different artifact bytes on different machines. The identity dump cannot
    /// see that: a different partition renders identically and has the same node
    /// count, which is why this asserts on the serialized archive.
    #[test]
    fn parallel_compose_archive_is_independent_of_the_pool_width() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        // Repeated sessions, so the rows are reordered, and a row count above
        // the fan-out threshold.
        let rows: Vec<Value> = (0..600)
            .map(|index| {
                json!({
                    "session_id": format!("s{}", index % 7),
                    "text": format!("row {index} {}", "y".repeat(index % 13)),
                })
            })
            .collect();
        let tokenizer = TiktokenTokenizer::builtin();

        // The same corpus through pools of different widths. The range count is
        // a constant, so the pool only decides how many ranges run at once and
        // the published layout must be identical.
        let pools = [
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("a one-thread pool"),
            rayon::ThreadPoolBuilder::new()
                .num_threads(COMPOSE_FANOUT_MAX_THREADS)
                .build()
                .expect("a wide pool"),
        ];
        let mut archives = Vec::new();
        for pool in &pools {
            let mut segments = LayeredSegmentBuilder::new();
            let (_, used_parallel) = SingleTurnComposer
                .compose_inner_with_mode(
                    untyped_rows(&rows),
                    &config,
                    &tokenizer,
                    &mut segments,
                    &mut SessionIdGenerator::new("session"),
                    None,
                    ComposeMode::Parallel,
                    COMPOSE_FANOUT_MAX_THREADS,
                    Some(pool),
                )
                .expect("the parallel leg composes");
            // Without this the comparison is vacuous: if the fan-out ever stops
            // running for this configuration, both legs are the serial loop and
            // the archives agree for the wrong reason.
            assert!(used_parallel, "the fan-out must run on both pool widths");
            let store = segments.freeze().expect("the composed store freezes");
            archives.push(
                aiperf_core::segment_store::SegmentStoreArchive::encode(&store)
                    .expect("the composed store encodes"),
            );
        }
        assert_eq!(
            archives[0], archives[1],
            "the archive layout must not depend on the pool width"
        );
        assert!(!archives[0].is_empty());
    }

    /// Parse and compose failures are ordered against each other, not just
    /// within their own stage.
    ///
    /// The serial loop interleaves the two, so an earlier row's compose failure
    /// outranks a later row's parse failure. A fan-out that parsed the whole
    /// batch first would report the parse failure instead.
    #[test]
    fn parallel_compose_orders_parse_and_compose_failures_by_row() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let tokenizer = TiktokenTokenizer::builtin();
        let mut config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        // One context for two conversations: starting the second conversation
        // fails during composition, on the row that first sees that session.
        config.user_context_prompts = vec!["only one".to_string()];

        let corpora = [
            (
                "compose failure before a parse failure",
                vec![
                    json!({"session_id": "a", "text": "ok"}),
                    json!({"session_id": "b", "text": "ok"}),
                    json!({"type": "multi_turn", "text": "bad"}),
                ],
            ),
            (
                "parse failure before a compose failure",
                vec![
                    json!({"type": "multi_turn", "text": "bad"}),
                    json!({"session_id": "b", "text": "ok"}),
                ],
            ),
        ];

        for (label, rows) in corpora {
            let mut serial_segments = LayeredSegmentBuilder::new();
            let serial_error = SingleTurnComposer
                .compose_inner_with_mode(
                    untyped_rows(&rows),
                    &config,
                    &tokenizer,
                    &mut serial_segments,
                    &mut SessionIdGenerator::new("session"),
                    None,
                    ComposeMode::Serial,
                    COMPOSE_FANOUT_MAX_THREADS,
                    None,
                )
                .expect_err("the serial leg must fail")
                .to_string();

            let mut parallel_segments = LayeredSegmentBuilder::new();
            let parallel_error = SingleTurnComposer
                .compose_inner_with_mode(
                    untyped_rows(&rows),
                    &config,
                    &tokenizer,
                    &mut parallel_segments,
                    &mut SessionIdGenerator::new("session"),
                    None,
                    ComposeMode::Parallel,
                    COMPOSE_FANOUT_MAX_THREADS,
                    None,
                )
                .expect_err("the parallel leg must fail")
                .to_string();

            assert_eq!(serial_error, parallel_error, "{label}");
        }
    }

    /// A parse failure after a repeated session must not trip the count
    /// alignment check.
    ///
    /// Parsing stops at the failing row, so the parsed rows are a prefix of the
    /// file-order rows while the batch counts cover every row. Bounding the
    /// reordered counts against the whole batch instead of the parsed prefix
    /// panics here, masking the real parse error. Reachable only when the batch
    /// path is taken, a session repeats before the failing row, and the failure
    /// is not at row 0 — all three hold below.
    #[test]
    fn parallel_compose_handles_a_parse_failure_after_a_repeated_session() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        // Two 300 KB rows put the batch above the 512 KiB spawn break-even;
        // session "a" repeats before the failing row.
        let rows = vec![
            json!({"session_id": "a", "text": "x".repeat(300_000)}),
            json!({"session_id": "b", "text": "x".repeat(300_000)}),
            json!({"session_id": "a", "text": "z"}),
            json!({"type": "multi_turn", "text": "bad"}),
        ];
        let tokenizer = TiktokenTokenizer::builtin();

        let mut serial_segments = LayeredSegmentBuilder::new();
        let serial_error = SingleTurnComposer
            .compose_inner_with_mode(
                untyped_rows(&rows),
                &config,
                &tokenizer,
                &mut serial_segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Serial,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect_err("the serial leg must fail")
            .to_string();

        let mut parallel_segments = LayeredSegmentBuilder::new();
        let parallel_error = SingleTurnComposer
            .compose_inner_with_mode(
                untyped_rows(&rows),
                &config,
                &tokenizer,
                &mut parallel_segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Parallel,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect_err("the parallel leg must fail")
            .to_string();

        assert_eq!(serial_error, parallel_error);
        assert!(
            serial_error.contains("multi_turn row must not parse as single_turn")
                || serial_error.contains("incompatible"),
            "the parse error must surface, not a count-alignment panic: {serial_error}"
        );
    }

    /// An empty batch has no conversations and no nodes on either leg.
    #[test]
    fn parallel_compose_matches_serial_on_an_empty_corpus() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        let (serial, serial_nodes, parallel, parallel_nodes) = compose_both_legs(&[], &config);
        assert_eq!(serial, parallel);
        assert_eq!(serial_nodes, parallel_nodes);
        assert!(serial.is_empty(), "an empty corpus has no conversations");
        assert_eq!(serial_nodes, 0, "an empty corpus interns no content");
    }

    /// The automatic path fans out above the batch threshold and stays serial
    /// below it, and both produce the same corpus.
    #[test]
    fn automatic_compose_fans_out_above_the_threshold_only() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        let tokenizer = TiktokenTokenizer::builtin();

        let rows: Vec<Value> = (0..COMPOSE_FANOUT_MIN_ROWS + 1)
            .map(|index| json!({"session_id": format!("s{index}"), "text": format!("row {index}")}))
            .collect();

        let mut small_segments = LayeredSegmentBuilder::new();
        let (_, small_parallel) = SingleTurnComposer
            .compose_inner_with_mode(
                untyped_rows(&rows[..COMPOSE_FANOUT_MIN_ROWS - 1]),
                &config,
                &tokenizer,
                &mut small_segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Auto,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect("the small batch composes");
        assert!(
            !small_parallel,
            "a batch below the threshold must stay on the serial loop"
        );

        let mut large_segments = LayeredSegmentBuilder::new();
        let (_, large_parallel) = SingleTurnComposer
            .compose_inner_with_mode(
                untyped_rows(&rows),
                &config,
                &tokenizer,
                &mut large_segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Auto,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect("the large batch composes");
        assert!(
            large_parallel,
            "a batch above the threshold must take the fan-out"
        );
    }

    /// Shared and per-position prompts are interned while a conversation is
    /// created, so the fan-out must create each conversation at the same
    /// position the serial loop would: `user_context_prompts` is indexed by
    /// conversation position.
    #[test]
    fn parallel_compose_assigns_the_same_prompts_per_position() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let mut config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        config.shared_system_prompt = Some("shared system prompt".to_string());
        config.user_context_prompts = vec![
            "context for position zero".to_string(),
            "context for position one".to_string(),
            "context for position two".to_string(),
        ];
        // Four rows, three sessions, with the repeated session's rows separated
        // so position assignment is not simply the row index.
        let rows = vec![
            json!({"session_id": "x", "text": "1"}),
            json!({"session_id": "y", "text": "2"}),
            json!({"session_id": "x", "text": "3"}),
            json!({"session_id": "z", "text": "4"}),
        ];
        let (serial, serial_nodes, parallel, parallel_nodes) = compose_both_legs(&rows, &config);
        assert_eq!(
            serial, parallel,
            "the fan-out changed the conversation prompts"
        );
        assert_eq!(serial_nodes, parallel_nodes);
        assert_eq!(
            serial.matches("user_context").count(),
            3,
            "every conversation must carry its position's context: {serial}"
        );
    }

    /// A failing row reports the same error on both legs: the first failure in
    /// file order, not whichever worker finished first.
    #[test]
    fn parallel_compose_reports_the_first_failing_row_in_file_order() {
        if compose_fanout_pool().is_none() {
            eprintln!("skipping: this host cannot start the compose fan-out pool");
            return;
        }
        let config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        let tokenizer = TiktokenTokenizer::builtin();
        // The untyped channel makes the composer parse these rows, and a
        // `multi_turn` literal is refused by `SingleTurnRow::parse`.
        let rows = vec![
            json!({"text": "ok"}),
            json!({"text": "ok"}),
            json!({"type": "multi_turn", "text": "first failure"}),
            json!({"text": "ok"}),
            json!({"type": "multi_turn", "text": "second failure"}),
        ];

        let mut serial_segments = LayeredSegmentBuilder::new();
        let serial_error = SingleTurnComposer
            .compose_inner_with_mode(
                untyped_rows(&rows),
                &config,
                &tokenizer,
                &mut serial_segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Serial,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect_err("the serial leg must fail")
            .to_string();

        let mut parallel_segments = LayeredSegmentBuilder::new();
        let parallel_error = SingleTurnComposer
            .compose_inner_with_mode(
                untyped_rows(&rows),
                &config,
                &tokenizer,
                &mut parallel_segments,
                &mut SessionIdGenerator::new("session"),
                None,
                ComposeMode::Parallel,
                COMPOSE_FANOUT_MAX_THREADS,
                None,
            )
            .expect_err("the parallel leg must fail")
            .to_string();

        assert_eq!(serial_error, parallel_error);
        assert!(
            serial_error.contains("row 2") || serial_error.contains("inline record 2"),
            "the first failing row must be reported: {serial_error}"
        );
    }

    /// Interleaved sessions in one fan-out range still report the first
    /// failing row in file order.
    ///
    /// A range composes its rows in conversation order, so session `a`'s row 2
    /// is composed before session `b`'s row 1. The serial loop walks file
    /// order and stops at row 1. Each failing row names its own URL (or, for a
    /// conversation that cannot start, its conversation index), so the
    /// assertion pins the exact row rather than any failure. One worker forces
    /// both conversations into the same range; wider counts cover the
    /// cross-range arbitration as well.
    #[test]
    fn parallel_compose_reports_the_first_failing_row_across_interleaved_sessions() {
        struct FailingUrlResolver;

        impl MediaResolver for FailingUrlResolver {
            fn resolve<'a>(
                &self,
                _kind: MediaKind,
                authored: &'a str,
            ) -> Result<std::borrow::Cow<'a, [u8]>> {
                if authored.contains("/fail-") {
                    return Err(DatasetError::Validation(format!(
                        "cannot resolve {authored}"
                    )));
                }
                Ok(std::borrow::Cow::Borrowed(authored.as_bytes()))
            }
        }

        let tokenizer = TiktokenTokenizer::builtin();
        let mut config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        config.media_resolver = Arc::new(FailingUrlResolver);
        // With a caller-supplied pool, `ComposeMode::Parallel` takes the
        // fan-out whenever this gate passes (and no `uuid_and_strip` is set),
        // so the comparison below cannot silently be serial against serial.
        assert!(config.compose_is_order_independent());
        // One context prompt for two conversations: starting session `b`,
        // on row 1, fails before session `a`'s row 2 fails in range order.
        let mut one_context = ComposeConfig::new("model", RngRoot::new(Some(1)));
        one_context.media_resolver = Arc::new(FailingUrlResolver);
        one_context.user_context_prompts = vec!["only one".to_string()];
        assert!(one_context.compose_is_order_independent());
        let corpora = [
            (
                "a later row of the first conversation fails first in range order",
                &config,
                vec![
                    json!({"session_id": "a", "text": "ok"}),
                    json!({"session_id": "b", "text": "ok", "image": "http://x/fail-row-1.png"}),
                    json!({"session_id": "a", "text": "ok", "image": "http://x/fail-row-2.png"}),
                ],
                "fail-row-1.png",
            ),
            (
                "non-regression: the first conversation already holds the first failure",
                &config,
                vec![
                    json!({"session_id": "a", "text": "ok"}),
                    json!({"session_id": "b", "text": "ok"}),
                    json!({"session_id": "a", "text": "ok", "image": "http://x/fail-row-2.png"}),
                    json!({"session_id": "b", "text": "ok", "image": "http://x/fail-row-3.png"}),
                    json!({"session_id": "c", "text": "ok", "image": "http://x/fail-row-4.png"}),
                    json!({"session_id": "b", "text": "ok", "image": "http://x/fail-row-5.png"}),
                ],
                "fail-row-2.png",
            ),
            (
                "three interleaved sessions, the earliest failure in the last conversation",
                &config,
                vec![
                    json!({"session_id": "a", "text": "ok"}),
                    json!({"session_id": "b", "text": "ok"}),
                    json!({"session_id": "c", "text": "ok", "image": "http://x/fail-row-2.png"}),
                    json!({"session_id": "b", "text": "ok", "image": "http://x/fail-row-3.png"}),
                    json!({"session_id": "a", "text": "ok", "image": "http://x/fail-row-4.png"}),
                ],
                "fail-row-2.png",
            ),
            (
                "a later conversation fails to start on an earlier row",
                &one_context,
                vec![
                    json!({"session_id": "a", "text": "ok"}),
                    json!({"session_id": "b", "text": "ok"}),
                    json!({"session_id": "a", "text": "ok", "image": "http://x/fail-row-2.png"}),
                ],
                "missing user context prompt for conversation index 1",
            ),
        ];

        for (label, config, rows, expected) in corpora {
            let serial_error = SingleTurnComposer
                .compose_inner_with_mode(
                    untyped_rows(&rows),
                    config,
                    &tokenizer,
                    &mut LayeredSegmentBuilder::new(),
                    &mut SessionIdGenerator::new("session"),
                    None,
                    ComposeMode::Serial,
                    1,
                    None,
                )
                .expect_err("the serial leg must fail")
                .to_string();
            assert!(
                serial_error.contains(expected),
                "{label}: the serial leg must stop at {expected}: {serial_error}"
            );

            for workers in [1, 2, COMPOSE_FANOUT_MAX_THREADS] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .expect("a test pool starts");
                let parallel_error = SingleTurnComposer
                    .compose_inner_with_mode(
                        untyped_rows(&rows),
                        config,
                        &tokenizer,
                        &mut LayeredSegmentBuilder::new(),
                        &mut SessionIdGenerator::new("session"),
                        None,
                        ComposeMode::Parallel,
                        workers,
                        Some(&pool),
                    )
                    .expect_err("the parallel leg must fail")
                    .to_string();
                assert_eq!(parallel_error, serial_error, "{label}: workers={workers}");
            }
        }
    }

    /// A corpus that spans several read batches keeps file order, keeps the
    /// one-based line number of every record across blank lines, and reaches
    /// the parallel decode branch.
    #[tokio::test]
    async fn single_turn_batched_read_preserves_order_and_line_numbers() {
        // More than one batch, so the batch loop runs twice, and more than the
        // parallel threshold, so the rayon branch is the one under test.
        let record_count = SINGLE_TURN_READ_BATCH + 37;
        assert!(record_count > SINGLE_TURN_PARALLEL_MIN_ROWS);
        let mut body = String::new();
        let mut expected = Vec::new();
        // Blank records are skipped but still consume a line number.
        for index in 0..record_count {
            if index % 1000 == 0 {
                body.push('\n');
            }
            body.push_str(&format!(
                "{{\"session_id\":\"s{index}\",\"text\":\"row-{index}\"}}\n"
            ));
            expected.push(index);
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("single_turn.jsonl");
        std::fs::write(&path, body).unwrap();

        let rows = SingleTurnDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
            .await
            .expect("a valid corpus loads");
        assert_eq!(rows.len(), expected.len());
        for (position, (row, index)) in rows.iter().zip(&expected).enumerate() {
            let typed = match row.typed.as_ref() {
                Some(TypedRowPayload::SingleTurn(typed)) => typed,
                other => panic!("row {position} is not typed: {other:?}"),
            };
            assert_eq!(typed.text.as_deref(), Some(format!("row-{index}").as_str()));
            // One-based line number: the record's own position plus the blank
            // records that precede it (one before every thousandth row), plus
            // one because line numbers are one-based.
            let blanks = position / 1000 + 1;
            assert_eq!(
                row.origin,
                RowOrigin::FileLine {
                    path: std::sync::Arc::from(path.as_path()),
                    line: position + blanks + 1,
                },
                "row {position}"
            );
        }
    }

    /// Independent serial reference for the batched reader: frame a record,
    /// decode it, append it and return the first error.
    fn serial_reference(path: &std::path::Path) -> Result<Vec<RawRow>> {
        let mut lines = crate::dataset::loader::file::JsonlLines::open(path)?;
        let mut buffer = Vec::new();
        let mut rows = Vec::new();
        let shared_path = std::sync::Arc::<std::path::Path>::from(path);
        while let Some(line_number) = lines.next_line(&mut buffer)? {
            let line = crate::dataset::loader::trim_jsonl_line(&buffer);
            let origin = RowOrigin::FileLine {
                path: std::sync::Arc::clone(&shared_path),
                line: line_number,
            };
            rows.push(single_turn_row_from_line(line, &origin)?);
        }
        Ok(rows)
    }

    /// Load `body` through the product loader and through [`serial_reference`],
    /// and assert the two agree on the rows *and* on the error.
    ///
    /// The row comparison is `Debug` over the whole `RawRow`: it pins every
    /// field — the typed payload's content, the `Value`/wire slots, and the
    /// origin's path and one-based line — and it pins order, because a `Vec`
    /// compares element by element. The error comparison is `Display`, so a
    /// different malformed line or a different message fails the test.
    fn assert_batched_matches_serial(body: &[u8]) -> Result<Vec<RawRow>> {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("single_turn.jsonl");
        std::fs::write(&path, body).unwrap();
        let batched = load_single_turn_rows(&DatasetSource::Path(path.clone()));
        let serial = serial_reference(&path);
        match (&batched, &serial) {
            (Ok(batched_rows), Ok(serial_rows)) => assert_eq!(
                format!("{batched_rows:?}"),
                format!("{serial_rows:?}"),
                "batched rows must be identical to the serial rows"
            ),
            (Err(batched_error), Err(serial_error)) => assert_eq!(
                batched_error.to_string(),
                serial_error.to_string(),
                "the first error must be the same error"
            ),
            (Ok(_), Err(serial_error)) => {
                panic!("batched accepted what serial refused: {serial_error}")
            }
            (Err(batched_error), Ok(_)) => {
                panic!("batched refused what serial accepted: {batched_error}")
            }
        }
        batched
    }

    /// Frame a whole file into one batch, the way the loader's inner loop does.
    fn frame_whole_file(path: &std::path::Path) -> (Vec<u8>, Vec<FramedRecord>) {
        let mut lines = crate::dataset::loader::file::JsonlLines::open(path).unwrap();
        let mut framed = Vec::new();
        let mut batch = Vec::new();
        while let Some(entry) = lines.next_line_append(&mut framed).unwrap() {
            batch.push(entry);
        }
        (framed, batch)
    }

    /// A clean corpus that crosses several batches and the parallel threshold
    /// loads identically through both legs.
    #[test]
    fn single_turn_batched_read_matches_serial_on_a_clean_corpus() {
        let record_count = SINGLE_TURN_READ_BATCH + 37;
        let mut body = String::new();
        for index in 0..record_count {
            body.push_str(&format!(
                "{{\"session_id\":\"s{index}\",\"text\":\"row-{index}\"}}\n"
            ));
        }
        let rows = assert_batched_matches_serial(body.as_bytes()).expect("a valid corpus loads");
        assert_eq!(rows.len(), record_count);
    }

    /// One malformed record in the middle of a later batch reports the same
    /// line and message the serial loop reported.
    #[test]
    fn single_turn_batched_read_reports_a_middle_malformed_line() {
        let mut body = String::new();
        for index in 0..SINGLE_TURN_READ_BATCH + 5 {
            body.push_str(&format!("{{\"text\":\"row-{index}\"}}\n"));
        }
        // A record the streaming decoder defers and the `Value` path rejects.
        body.push_str("this-is-not-json\n");
        for index in 0..10 {
            body.push_str(&format!("{{\"text\":\"tail-{index}\"}}\n"));
        }
        let error =
            assert_batched_matches_serial(body.as_bytes()).expect_err("the bad record rejects");
        let expected_line = SINGLE_TURN_READ_BATCH + 6;
        assert!(
            error.to_string().contains(&format!(":{expected_line}:")),
            "expected line {expected_line} in {error}"
        );
    }

    /// Malformed records at both ends: the first one wins in both legs, even
    /// though the fan-out may finish the later record first.
    #[test]
    fn single_turn_batched_read_reports_the_first_of_two_malformed_ends() {
        let mut body = String::from("not-json-at-the-start\n");
        for index in 0..SINGLE_TURN_READ_BATCH + 5 {
            body.push_str(&format!("{{\"text\":\"row-{index}\"}}\n"));
        }
        body.push_str("not-json-at-the-end\n");
        let error =
            assert_batched_matches_serial(body.as_bytes()).expect_err("the bad record rejects");
        assert!(
            error.to_string().contains(":1:"),
            "the first line's error must win, got {error}"
        );
    }

    /// An empty corpus loads zero rows through both legs.
    #[test]
    fn single_turn_batched_read_matches_serial_on_an_empty_corpus() {
        let rows = assert_batched_matches_serial(b"").expect("an empty corpus loads");
        assert!(rows.is_empty());
    }

    /// A trailing newline and its absence frame the same records.
    #[test]
    fn single_turn_batched_read_matches_serial_with_and_without_a_trailing_newline() {
        let mut body = String::new();
        for index in 0..SINGLE_TURN_READ_BATCH + 3 {
            body.push_str(&format!("{{\"text\":\"row-{index}\"}}\n"));
        }
        let with_newline = assert_batched_matches_serial(body.as_bytes()).expect("terminated");
        let without = assert_batched_matches_serial(body.trim_end_matches('\n').as_bytes())
            .expect("unterminated");
        // The two fixtures live in different temp directories, so compare the
        // content and the one-based line numbers rather than the origin path.
        let shape = |rows: &[RawRow]| {
            rows.iter()
                .map(|row| {
                    let text = match row.typed.as_ref() {
                        Some(TypedRowPayload::SingleTurn(typed)) => {
                            typed.text.clone().unwrap_or_default()
                        }
                        other => panic!("row is not typed: {other:?}"),
                    };
                    let RowOrigin::FileLine { line, .. } = &row.origin else {
                        panic!("unexpected origin {}", row.origin);
                    };
                    (text, *line)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            shape(&with_newline),
            shape(&without),
            "the final record must not depend on its terminator"
        );
    }

    /// The fan-out and the serial leg fill the batch output identically,
    /// including which record's error is first. This exercises the pool branch
    /// directly, so a corpus that never crosses the threshold cannot hide a
    /// divergence between the two legs.
    ///
    /// `decode_pool` returns `None` by design on a host with one available
    /// CPU: a one-worker pool is strictly more work than the serial leg, so
    /// real parallelism is the gate. The pool branch therefore does not exist
    /// there and both legs below run serially — a legitimate single-CPU
    /// container (`taskset -c 0`, a one-CPU cgroup quota) is not a failure.
    /// Every host that *can* build the pool must build it, so a `None` on a
    /// multi-CPU host is still the regression this guards.
    #[test]
    fn single_turn_parallel_and_serial_decode_legs_agree() {
        let mut body = String::new();
        for index in 0..SINGLE_TURN_PARALLEL_MIN_ROWS + 64 {
            body.push_str(&format!("{{\"text\":\"row-{index}\"}}\n"));
        }
        body.push_str("not-json\n");
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("single_turn.jsonl");
        std::fs::write(&path, body).unwrap();
        let (framed, batch) = frame_whole_file(&path);
        assert!(batch.len() > SINGLE_TURN_PARALLEL_MIN_ROWS);
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        assert!(
            decode_pool().is_some() || cpus <= 1,
            "the decode pool must build on a {cpus}-CPU host"
        );

        let shared_path = std::sync::Arc::<std::path::Path>::from(path.as_path());
        let mut parallel = Vec::new();
        decode_single_turn_batch(&framed, &batch, &shared_path, true, &mut parallel);
        let mut serial = Vec::new();
        decode_single_turn_batch(&framed, &batch, &shared_path, false, &mut serial);
        assert_eq!(
            format!("{parallel:?}"),
            format!("{serial:?}"),
            "the pool leg must match the serial leg"
        );
    }

    /// Write `bytes` to `path` as one gzip member.
    fn write_gzip(path: &std::path::Path, bytes: &[u8]) {
        use std::io::Write;
        let file = std::fs::File::create(path).unwrap();
        let mut encoder = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap();
    }

    /// A framing failure raised after a batch was framed must not preempt a row
    /// error inside that batch.
    ///
    /// The serial loop reported the row error first because it never reached the
    /// later read; a version that propagates the read error immediately reports
    /// the wrong failure. The only framing failure a local file can raise
    /// mid-stream is the gzip decoded-byte ceiling, so the corpus is gzip with
    /// the ceiling set below its decoded size, and the malformed record is the
    /// first line so it is always inside the batch framed before the ceiling
    /// fires.
    #[test]
    fn single_turn_read_error_does_not_preempt_a_row_error_in_the_framed_batch() {
        // The ceiling is read from the process environment, so the test only
        // means anything in a fresh process.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::single_turn_read_error_does_not_preempt_a_row_error_in_the_framed_batch"
            ),
            &[("AIPERF_DATASET_MAX_DECODED_BYTES", Some("65536"))],
        ) {
            return;
        }
        let filler = "x".repeat(150);
        let mut body = String::from("not-json-at-line-1\n");
        for index in 0..4000 {
            body.push_str(&format!("{{\"text\":\"row-{index}-{filler}\"}}\n"));
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl.gz");
        write_gzip(&path, body.as_bytes());

        let error = load_single_turn_rows(&DatasetSource::Path(path))
            .expect_err("the malformed first record must reject")
            .to_string();
        assert!(
            error.contains(":1:") && error.contains("invalid JSON"),
            "the row error at line 1 must win over the later framing failure, got {error}"
        );

        // Control: the same corpus without the malformed record does surface the
        // ceiling, so the assertion above is not passing because no read error
        // ever fired.
        let mut clean = String::new();
        for index in 0..4000 {
            clean.push_str(&format!("{{\"text\":\"row-{index}-{filler}\"}}\n"));
        }
        let clean_path = directory.path().join("clean.jsonl.gz");
        write_gzip(&clean_path, clean.as_bytes());
        let error = load_single_turn_rows(&DatasetSource::Path(clean_path))
            .expect_err("the ceiling must reject")
            .to_string();
        assert!(
            error.contains("AIPERF_DATASET_MAX_DECODED_BYTES"),
            "the control corpus must hit the decoded-byte ceiling, got {error}"
        );
    }
}
