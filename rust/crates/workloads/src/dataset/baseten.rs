// SPDX-FileCopyrightText: Copyright (c) 2026 Baseten.co, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Baseten Parquet trace replay loader.
//!
//! Loads literal-prompt Parquet traces with
//! session grouping by the strongest repeated-session-id column, open-loop
//! (absolute timestamp) or closed-loop (back-pressure delay) replay, an
//! idle-gap reflow so a sparse trace does not idle, and per-turn
//! `min_tokens`/`hash_ids`/`block_size` KV-cache routing hints injected into
//! the outgoing request body.
//!
//! Synthesis follows the Python loader's own scope: `output_len_multiplier`
//! and the `max_isl`/`max_osl` filter/cap are honored, while timestamp speedup
//! and the prefix/prompt reshaping multipliers are rejected before composition
//! (the workloads dataset-builders module), matching Python's
//! conservative rejection: prompt reshaping would desync the forwarded
//! `hash_ids` KV hints from the verbatim-replayed prompt.
//! `--trace-session-sample-ratio` selects whole-session subsampling.

/// Package handle applying this crate's Baseten trace dataset-format bundle.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinBasetenDatasetFormats;

/// Private marker selecting this bundle's dataset-format registrations.
struct BuiltinBasetenDatasetFormatsMarker;

/// The bundle selector a built-in Baseten dataset-format declaration names.
pub(crate) fn builtin_baseten_dataset_formats_bundle_type_id() -> std::any::TypeId {
    std::any::TypeId::of::<BuiltinBasetenDatasetFormatsMarker>()
}

impl BuiltinBasetenDatasetFormats {
    /// Apply this bundle's dataset-format registrations to `registry`.
    pub fn apply(
        registry: &mut crate::dataset::loaders::LoaderRegistry,
    ) -> crate::dataset::Result<()> {
        crate::dataset::loaders::apply_dataset_format_bundle::<BuiltinBasetenDatasetFormatsMarker>(
            registry,
        )
    }
}

/// Link anchor for this crate's dataset-format registrations.
///
/// A crate that composes the dataset-format registry calls this so the linker
/// keeps this crate, and with it every format it registers, in the binary.
#[inline(never)]
pub fn link() {
    std::hint::black_box(BuiltinBasetenDatasetFormats);
}

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::path::PathBuf;

use async_trait::async_trait;
use bytes::Bytes;
use serde_json::{Map, Value};
use smallvec::smallvec;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::load_raw_rows;
use crate::dataset::loader::RowOrigin;
use crate::dataset::loader::{
    BasetenRow, DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow, TypedRowPayload,
};
use crate::dataset::loaders::compose::{ComposeConfig, Composer, SessionIdGenerator};
use crate::dataset::loaders::trace::TraceRowAccounting;
use crate::dataset::model::{
    ContentGroup, Conversation, ConversationContextMode, RecordedOutcome, SessionId, Turn,
};
use crate::dataset::synthesis::trace::{
    PrefixTraceSynthesizer, TraceSynthesisRecord, TraceSynthesizer,
};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::{LayeredSegmentBuilder, MediaKind};

/// Baseten Parquet trace loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct BasetenTraceDatasetLoader;
/// Baseten trace composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct BasetenTraceComposer;

const COL_TIME: &str = "timestamp_start_unix_ms";
const COL_POOR_MAN_SESSION: &str = "poor_man_session_id";
const PARQUET_BATCH_SIZE: usize = 128;
/// Ceiling on the decode buffer's pre-size. The Parquet footer's row count is
/// untrusted input, so it may only hint the buffer size: past this many rows
/// the vector grows as rows actually decode.
const MAX_PREALLOCATED_ROWS: usize = 1 << 16;

fn required_columns() -> [&'static str; 4] {
    [COL_TIME, "prompt", "input_tokens", "output_tokens"]
}

/// One parsed Baseten trace row, mutated in place as replay timing is derived.
///
/// The shape lives in `crate::dataset::loader` beside the other typed rows
/// because it rides [`RawRow::typed`] to the paired composer.
fn stringify_session_value(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        other => Some(other.to_string()),
    }
}

fn parse_row(value: &Value, origin: &impl std::fmt::Display) -> Result<BasetenRow> {
    let object = value.as_object().ok_or_else(|| {
        DatasetError::Validation(format!("{origin}: Baseten trace row must be an object"))
    })?;
    let field = |name: &str| object.get(name);
    let timestamp_start_unix_ms = field(COL_TIME).and_then(Value::as_u64).ok_or_else(|| {
        DatasetError::Validation(format!("{origin}: missing or invalid {COL_TIME}"))
    })?;
    let prompt = field("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| DatasetError::Validation(format!("{origin}: missing or invalid prompt")))?
        .to_string();
    let input_tokens = field("input_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            DatasetError::Validation(format!("{origin}: missing or invalid input_tokens"))
        })?;
    let output_tokens = field("output_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            DatasetError::Validation(format!("{origin}: missing or invalid output_tokens"))
        })?;
    let output_length = u32::try_from(output_tokens)
        .map_err(|_| {
            DatasetError::Validation(format!("{origin}: output_tokens does not fit in u32"))
        })?
        .max(1);
    let total_hashes = field("total_hashes")
        .and_then(Value::as_array)
        .map(|values| values.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default();
    let duration_e2e_ms = field("duration_e2e_ms").and_then(Value::as_f64);
    let duration_ttft_ms = field("duration_ttft_ms").and_then(Value::as_f64);
    let cached_tokens_reference = field("cached_tokens_reference").and_then(Value::as_u64);
    let block_size = field("block_size")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok());

    Ok(BasetenRow {
        prompt,
        input_tokens,
        output_tokens,
        total_hashes,
        provided_session_id: stringify_session_value(field(DEFAULT_BASETEN_SESSION_COLUMN)),
        poor_man_session_id: stringify_session_value(field(COL_POOR_MAN_SESSION)),
        duration_e2e_ms,
        duration_ttft_ms,
        cached_tokens_reference,
        block_size,
        timestamp: Some(timestamp_start_unix_ms as f64),
        delay: None,
        output_length,
    })
}

/// Which session-id column groups these rows into sessions most strongly:
/// the sum and count of repeated (session_id -> count>1) groups, matching
/// Python's `_score_session_groups`.
fn score_session_groups<'a>(ids: impl Iterator<Item = Option<&'a str>>) -> (usize, usize) {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for id in ids.flatten() {
        *counts.entry(id).or_insert(0) += 1;
    }
    counts
        .values()
        .filter(|&&count| count > 1)
        .fold((0, 0), |(sum, groups), &count| (sum + count, groups + 1))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionKey {
    Provided,
    PoorMan,
}

/// Port of Python's `choose_baseten_session_key`.
fn choose_session_key(rows: &[BasetenRow]) -> Option<SessionKey> {
    // Score the borrowed session ids directly: copying both columns into
    // throwaway `Vec<Option<String>>`s allocates two strings per trace row
    // just to count them.
    let provided_score =
        score_session_groups(rows.iter().map(|row| row.provided_session_id.as_deref()));
    let poor_score =
        score_session_groups(rows.iter().map(|row| row.poor_man_session_id.as_deref()));
    if provided_score > poor_score && provided_score.0 > 0 {
        return Some(SessionKey::Provided);
    }
    if poor_score > provided_score && poor_score.0 > 0 {
        return Some(SessionKey::PoorMan);
    }
    if provided_score == poor_score && provided_score.0 > 0 {
        return Some(SessionKey::Provided);
    }
    None
}

/// Port of Python baseten `_sample_session_ids`: keep whole sessions (and null-session
/// rows) at `ratio`, always retaining at least one session when any existed.
fn sample_trace_sessions(
    rows: &mut Vec<BasetenRow>,
    session_key: Option<SessionKey>,
    ratio: f64,
    rng_root: aiperf_core::rng::RngRoot,
) -> Result<()> {
    use aiperf_core::rng::compat::python_random::PythonRandomGenerator;
    use aiperf_core::rng::derive::DerivedRandomGenerator;
    use aiperf_core::rng::random_generator::RandomGenerator;

    let Some(session_key) = session_key else {
        tracing::warn!(
            "trace_session_sample_ratio requested, but neither provided_session_id \
             nor poor_man_session_id forms multi-row sessions; skipping sampling"
        );
        return Ok(());
    };

    let mut session_first_ts: HashMap<String, f64> = HashMap::new();
    let mut null_row_count = 0_usize;
    for row in rows.iter() {
        let session_id = match session_key {
            SessionKey::Provided => row.provided_session_id.as_deref(),
            SessionKey::PoorMan => row.poor_man_session_id.as_deref(),
        };
        let Some(session_id) = session_id else {
            null_row_count += 1;
            continue;
        };
        let ts = row.timestamp.unwrap_or(0.0);
        // Look up by the borrowed id first: `entry(id.to_string())` allocates a
        // fresh `String` for every row of a trace, including the repeats that
        // only need the running minimum updated.
        if let Some(existing) = session_first_ts.get_mut(session_id) {
            *existing = existing.min(ts);
        } else {
            session_first_ts.insert(session_id.to_string(), ts);
        }
    }

    let mut session_entries: Vec<(f64, String)> = session_first_ts
        .into_iter()
        .map(|(sid, ts)| (ts, sid))
        .collect();
    session_entries.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let original_count = session_entries.len();
    let mut rng = PythonRandomGenerator::from_rng_root(
        rng_root,
        aiperf_core::rng::namespace::DATASET_LOADER_BASETEN_TRACE_SESSION_SAMPLING,
    );
    let mut sampled_entries: Vec<(f64, String)> = session_entries
        .iter()
        .filter(|_| rng.uniform(0.0, 1.0) < ratio)
        .cloned()
        .collect();
    if sampled_entries.is_empty() && original_count > 0 {
        let chosen = rng
            .choice(&session_entries)
            .map_err(|error| DatasetError::Validation(error.to_string()))?
            .clone();
        sampled_entries.push(chosen);
    }
    let kept_sessions: std::collections::HashSet<String> =
        sampled_entries.into_iter().map(|(_, sid)| sid).collect();
    let sampled_null_rows: std::collections::HashSet<usize> = (0..null_row_count)
        .filter(|_| rng.uniform(0.0, 1.0) < ratio)
        .collect();

    tracing::info!(
        kept_sessions = kept_sessions.len(),
        original_sessions = original_count,
        kept_null_rows = sampled_null_rows.len(),
        null_row_count,
        ratio,
        ?session_key,
        "sampled baseten_trace sessions"
    );

    let mut null_ordinal = 0_usize;
    rows.retain(|row| {
        let session_id = match session_key {
            SessionKey::Provided => row.provided_session_id.as_deref(),
            SessionKey::PoorMan => row.poor_man_session_id.as_deref(),
        };
        match session_id {
            Some(session_id) => kept_sessions.contains(session_id),
            None => {
                let keep = sampled_null_rows.contains(&null_ordinal);
                null_ordinal += 1;
                keep
            }
        }
    });
    Ok(())
}

/// Port of `_baseten_replay_timemodel.reflow_idle_gaps`: collapse global idle
/// gaps larger than `cap_ms` so fixed-schedule replay of a sparse trace does
/// not idle through dead-air stretches. Ordering and relative spacing up to
/// the cap are preserved; the earliest event keeps its original value.
fn reflow_idle_gaps(timestamps_ms: &[f64], cap_ms: Option<f64>) -> Vec<f64> {
    let n = timestamps_ms.len();
    let values: Vec<i64> = timestamps_ms.iter().map(|&t| t as i64).collect();
    let Some(cap_ms) = cap_ms else {
        return values.iter().map(|&v| v as f64).collect();
    };
    if n <= 1 {
        return values.iter().map(|&v| v as f64).collect();
    }
    let cap = cap_ms.ceil() as i64;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (values[i], i));
    let mut out = vec![0_i64; n];
    let first = order[0];
    out[first] = values[first];
    let mut prev_old = values[first];
    let mut prev_new = values[first];
    for &i in &order[1..] {
        let gap = values[i] - prev_old;
        prev_new += gap.min(cap);
        out[i] = prev_new;
        prev_old = values[i];
    }
    out.iter().map(|&v| v as f64).collect()
}

/// Replay-timing knobs threaded from the dataset `options` bag
/// (`--replay-speedup`, `--max-idle-gap-cap-seconds`, `--open-loop-replay`,
/// `--open-loop-strict`, `--omit-kv-hints`, `--force-min-tokens`,
/// `--inter-turn-delay-cap-seconds`, `--trace-session-sample-ratio`), matching
/// `--uuid-and-strip`'s wiring.
struct ReplayOptions {
    speedup: f64,
    max_idle_gap_cap_ms: Option<f64>,
    open_loop: bool,
    open_loop_strict: bool,
    omit_kv_hints: bool,
    force_min_tokens: bool,
    inter_turn_delay_cap_ms: Option<f64>,
    /// Whole-session keep fraction in `(0, 1]`; `None` keeps every session.
    session_sample_ratio: Option<f64>,
}

impl ReplayOptions {
    fn from_options(options: &Map<String, Value>) -> Result<Self> {
        let speedup = options
            .get("replay_speedup")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        if !speedup.is_finite() || speedup <= 0.0 {
            return Err(DatasetError::Validation(
                "replay_speedup must be finite and positive".into(),
            ));
        }
        let max_idle_gap_cap_ms = options
            .get("max_idle_gap_cap_seconds")
            .and_then(Value::as_f64)
            .map(|seconds| seconds * 1000.0);
        if max_idle_gap_cap_ms.is_some_and(|cap| cap <= 0.0) {
            return Err(DatasetError::Validation(
                "max_idle_gap_cap_seconds must be positive".into(),
            ));
        }
        let open_loop = options
            .get("open_loop_replay")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let open_loop_strict = options
            .get("open_loop_strict")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if open_loop_strict && !open_loop {
            return Err(DatasetError::Validation(
                "open_loop_strict requires open_loop_replay".into(),
            ));
        }
        Ok(Self {
            speedup,
            max_idle_gap_cap_ms,
            open_loop,
            open_loop_strict,
            omit_kv_hints: options
                .get("omit_kv_hints")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            force_min_tokens: options
                .get("force_min_tokens")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            inter_turn_delay_cap_ms: options
                .get("inter_turn_delay_cap_seconds")
                .and_then(Value::as_f64)
                .map(|seconds| seconds * 1000.0),
            session_sample_ratio: {
                let ratio = options
                    .get("trace_session_sample_ratio")
                    .and_then(Value::as_f64);
                if let Some(ratio) = ratio {
                    if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
                        return Err(DatasetError::Validation(
                            "trace_session_sample_ratio must be in (0.0, 1.0]".into(),
                        ));
                    }
                    if ratio >= 1.0 { None } else { Some(ratio) }
                } else {
                    None
                }
            },
        })
    }

    /// Oracle `BasetenTraceDatasetLoader._reject_extra_input_collisions`
    /// (`baseten_trace.py`).
    ///
    /// Per-turn `min_tokens` (unless `force_min_tokens` is off) and
    /// `hash_ids`/`block_size` (unless `omit_kv_hints` is on) overwrite an
    /// endpoint-level extra of the same name, so the user's value would be
    /// silently clobbered. Each collision names the opt-out flag that stops the
    /// injection. `max_tokens` is not guarded: user extras win for that key.
    /// This runs at load, so it also covers a content-auto-detected trace.
    fn reject_extra_input_collisions(&self, extra: &HashSet<String>) -> Result<()> {
        if let Some(message) = aiperf_core::config::validate::baseten_extra_input_collision_message(
            |key| extra.contains(key),
            self.force_min_tokens,
            self.omit_kv_hints,
        ) {
            return Err(DatasetError::Validation(message));
        }
        Ok(())
    }

    fn clamp_delay(&self, delay_ms: f64) -> f64 {
        match self.inter_turn_delay_cap_ms {
            Some(cap) if delay_ms > cap => cap,
            _ => delay_ms,
        }
    }
}

/// Row count of a Parquet or Arrow IPC trace, as the oracle's
/// `count_baseten_records` reports it (Parquet footer `num_rows`; the sum of
/// the IPC file's record-batch row counts). `None` for any other extension or
/// an unreadable file, which the oracle reports as `0`.
#[cfg(any(test, feature = "test-util"))]
pub fn count_columnar_records(path: &Path) -> Option<u64> {
    ColumnarKind::from_path(path)?.row_count(std::fs::File::open(path).ok()?)
}

/// Whether a Baseten columnar trace's first `timestamp_start_unix_ms` value is
/// present and non-null.
///
/// Mirrors the oracle's `_parquet_has_timestamp` schema + first-value check:
/// the column must exist and its first value must be valid (a null first value
/// is not a timestamp). `None` when the file is not a readable columnar trace
/// or lacks the time column, so the caller can fall back to its generic
/// first-record probe.
pub fn columnar_first_timestamp_present(path: &Path) -> Option<bool> {
    use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};

    let source = ColumnarSource::open(path).ok()?;
    let index = source.schema.index_of(COL_TIME).ok()?;
    let file = source.file.try_clone().ok()?;
    let first = match source.kind {
        ColumnarKind::Parquet => {
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).ok()?;
            let projection = ProjectionMask::roots(builder.parquet_schema(), [index]);
            let mut reader = builder
                .with_batch_size(1)
                .with_projection(projection)
                .build()
                .ok()?;
            reader.next()?.ok()?
        }
        ColumnarKind::ArrowIpc => {
            let mut reader =
                arrow::ipc::reader::FileReader::try_new_buffered(file, Some(vec![index])).ok()?;
            reader.next()?.ok()?
        }
    };
    if first.num_rows() == 0 {
        return Some(false);
    }
    Some(!first.column(0).is_null(0))
}

#[derive(Debug, Clone, Copy)]
enum ColumnarKind {
    Parquet,
    ArrowIpc,
}

impl ColumnarKind {
    /// The columnar format a trace path names by its (case-insensitive)
    /// suffix, like the oracle's `path.suffix.lower()` checks.
    fn from_path(path: &Path) -> Option<Self> {
        let suffix = path.extension()?.to_str()?.to_ascii_lowercase();
        match suffix.as_str() {
            "parquet" => Some(Self::Parquet),
            "arrow" | "ipc" => Some(Self::ArrowIpc),
            _ => None,
        }
    }

    /// Total rows in `file`: the Parquet footer's `num_rows`, or the sum of an
    /// Arrow IPC file's record-batch row counts. `None` when unreadable.
    #[cfg(any(test, feature = "test-util"))]
    fn row_count(self, file: std::fs::File) -> Option<u64> {
        match self {
            Self::Parquet => {
                let builder =
                    parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                        .ok()?;
                u64::try_from(builder.metadata().file_metadata().num_rows()).ok()
            }
            Self::ArrowIpc => arrow::ipc::reader::FileReader::try_new_buffered(file, None)
                .ok()?
                .try_fold(0u64, |total, batch| {
                    Some(total + u64::try_from(batch.ok()?.num_rows()).ok()?)
                }),
        }
    }
}

#[derive(Debug)]
struct ColumnarSource {
    path: PathBuf,
    file: std::fs::File,
    kind: ColumnarKind,
    schema: arrow::datatypes::SchemaRef,
    /// Validated footer row count for Parquet, so a single-pass decode can
    /// pre-size its output; `None` for Arrow IPC, which has no footer count.
    row_count: Option<usize>,
}

/// The footer's row count, checked against the row groups it describes.
///
/// The footer is untrusted input: a corrupt or crafted file can claim any
/// `num_rows`, and that number reaches the decode pass's pre-size. A
/// well-formed footer is internally consistent -- its file-level count equals
/// the sum of its row-group counts -- so a disagreement is rejected here as a
/// validation error instead of being allowed to size an allocation.
fn footer_row_count(
    metadata: &parquet::file::metadata::ParquetMetaData,
    path: &Path,
) -> Result<usize> {
    let footer_rows = metadata.file_metadata().num_rows();
    let row_group_rows = metadata
        .row_groups()
        .iter()
        .try_fold(0_i64, |total, group| total.checked_add(group.num_rows()));
    match (
        footer_rows >= 0 && row_group_rows == Some(footer_rows),
        usize::try_from(footer_rows),
    ) {
        (true, Ok(rows)) => Ok(rows),
        _ => Err(DatasetError::Validation(format!(
            "{}: Parquet footer claims {footer_rows} rows, but its row groups hold {}",
            path.display(),
            row_group_rows.map_or_else(
                || "an unrepresentable count".to_string(),
                |rows| rows.to_string()
            ),
        ))),
    }
}

impl ColumnarSource {
    fn open(path: &Path) -> Result<Self> {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let kind = ColumnarKind::from_path(path).ok_or_else(|| {
            DatasetError::Validation(format!(
                "unsupported Baseten columnar file {}",
                path.display()
            ))
        })?;
        let file = std::fs::File::open(path).map_err(|error| {
            DatasetError::Validation(format!("failed to open {}: {error}", path.display()))
        })?;
        let metadata_file = file.try_clone().map_err(|error| {
            DatasetError::Validation(format!("failed to inspect {}: {error}", path.display()))
        })?;
        let (schema, row_count) = match kind {
            ColumnarKind::Parquet => {
                let builder =
                    ParquetRecordBatchReaderBuilder::try_new(metadata_file).map_err(|error| {
                        DatasetError::Validation(format!(
                            "failed to open {} as Parquet: {error}",
                            path.display()
                        ))
                    })?;
                let schema = builder.schema().clone();
                let row_count = footer_row_count(builder.metadata(), path)?;
                (schema, Some(row_count))
            }
            ColumnarKind::ArrowIpc => {
                let schema = arrow::ipc::reader::FileReader::try_new_buffered(metadata_file, None)
                    .map_err(|error| {
                        DatasetError::Validation(format!(
                            "failed to open {} as Arrow IPC: {error}",
                            path.display()
                        ))
                    })?
                    .schema();
                (schema, None)
            }
        };
        Ok(Self {
            path: path.to_path_buf(),
            file,
            kind,
            schema,
            row_count,
        })
    }

    fn has_columns(&self, columns: &[&str]) -> bool {
        columns
            .iter()
            .all(|column| self.schema.index_of(column).is_ok())
    }

    /// Stream projected batches to `visit`.
    ///
    /// `visit` returns `false` to stop the scan: the reader then stops pulling
    /// batches instead of decoding the rest of the file. A capped load uses
    /// this to keep its decoded row count bounded by the rows it retains,
    /// rather than by the source's total size.
    fn for_each_batch(
        &self,
        columns: &[&str],
        mut visit: impl FnMut(arrow::record_batch::RecordBatch) -> Result<bool>,
    ) -> Result<()> {
        use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};

        let indices = columns
            .iter()
            .map(|column| {
                self.schema.index_of(column).map_err(|_| {
                    DatasetError::Validation(format!(
                        "{} is missing required column {column}",
                        self.path.display()
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let file = self.file.try_clone().map_err(|error| {
            DatasetError::Validation(format!("failed to read {}: {error}", self.path.display()))
        })?;
        match self.kind {
            ColumnarKind::Parquet => {
                let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|error| {
                    DatasetError::Validation(format!(
                        "failed to read Parquet metadata from {}: {error}",
                        self.path.display()
                    ))
                })?;
                let projection = ProjectionMask::roots(builder.parquet_schema(), indices);
                let reader = builder
                    .with_batch_size(PARQUET_BATCH_SIZE)
                    .with_projection(projection)
                    .build()
                    .map_err(|error| {
                        DatasetError::Validation(format!(
                            "failed to build Parquet reader for {}: {error}",
                            self.path.display()
                        ))
                    })?;
                for batch in reader {
                    let batch = batch.map_err(|error| {
                        DatasetError::Validation(format!(
                            "failed to decode Parquet batch from {}: {error}",
                            self.path.display()
                        ))
                    })?;
                    if !visit_bounded_batches(batch, &mut visit)? {
                        return Ok(());
                    }
                }
            }
            ColumnarKind::ArrowIpc => {
                let reader = arrow::ipc::reader::FileReader::try_new_buffered(file, Some(indices))
                    .map_err(|error| {
                        DatasetError::Validation(format!(
                            "failed to build Arrow IPC reader for {}: {error}",
                            self.path.display()
                        ))
                    })?;
                for batch in reader {
                    let batch = batch.map_err(|error| {
                        DatasetError::Validation(format!(
                            "failed to decode Arrow IPC batch from {}: {error}",
                            self.path.display()
                        ))
                    })?;
                    if !visit_bounded_batches(batch, &mut visit)? {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }
}

fn visit_bounded_batches(
    batch: arrow::record_batch::RecordBatch,
    visit: &mut impl FnMut(arrow::record_batch::RecordBatch) -> Result<bool>,
) -> Result<bool> {
    for offset in (0..batch.num_rows()).step_by(PARQUET_BATCH_SIZE) {
        let batch = batch.slice(offset, (batch.num_rows() - offset).min(PARQUET_BATCH_SIZE));
        #[cfg(test)]
        record_columnar_scan(&batch);
        if !visit(batch)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
thread_local! {
    static COLUMNAR_SCANS: std::cell::RefCell<Vec<(Vec<String>, usize)>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

#[cfg(test)]
fn record_columnar_scan(batch: &arrow::record_batch::RecordBatch) {
    COLUMNAR_SCANS.with(|scans| {
        scans.borrow_mut().push((
            batch
                .schema()
                .fields()
                .iter()
                .map(|field| field.name().clone())
                .collect(),
            batch.num_rows(),
        ));
    });
}

#[cfg(test)]
fn take_columnar_scans() -> Vec<(Vec<String>, usize)> {
    COLUMNAR_SCANS.with(|scans| std::mem::take(&mut *scans.borrow_mut()))
}

/// Whether an already-open columnar schema has Baseten's required capture columns.
/// Detection owners use this predicate without reopening a no-follow source path.
pub(crate) fn can_load_columnar_schema(schema: &arrow::datatypes::Schema) -> bool {
    required_columns()
        .iter()
        .all(|column| schema.index_of(column).is_ok())
}

fn column_value_error(path: &Path, column: &str, ordinal: usize, detail: &str) -> DatasetError {
    DatasetError::Validation(format!(
        "{}: row {ordinal}: column {column}: {detail}",
        path.display()
    ))
}

fn downcast_array<'a, T: 'static>(
    array: &'a dyn arrow::array::Array,
    path: &Path,
    column: &str,
    ordinal: usize,
) -> Result<&'a T> {
    array
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| column_value_error(path, column, ordinal, "internal Arrow type mismatch"))
}

fn unsigned_value(
    array: &dyn arrow::array::Array,
    row: usize,
    path: &Path,
    column: &str,
    ordinal: usize,
) -> Result<Option<u64>> {
    use arrow::array::{Int32Array, Int64Array, UInt32Array, UInt64Array};
    use arrow::datatypes::DataType;

    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Int32 => {
            i64::from(downcast_array::<Int32Array>(array, path, column, ordinal)?.value(row))
        }
        DataType::Int64 => downcast_array::<Int64Array>(array, path, column, ordinal)?.value(row),
        DataType::UInt32 => {
            return Ok(Some(u64::from(
                downcast_array::<UInt32Array>(array, path, column, ordinal)?.value(row),
            )));
        }
        DataType::UInt64 => {
            return Ok(Some(
                downcast_array::<UInt64Array>(array, path, column, ordinal)?.value(row),
            ));
        }
        data_type => {
            return Err(column_value_error(
                path,
                column,
                ordinal,
                &format!("expected an integer, got {data_type}"),
            ));
        }
    };
    u64::try_from(value)
        .map(Some)
        .map_err(|_| column_value_error(path, column, ordinal, "must be non-negative"))
}

fn float_value(
    array: &dyn arrow::array::Array,
    row: usize,
    path: &Path,
    column: &str,
    ordinal: usize,
) -> Result<Option<f64>> {
    use arrow::array::{Float32Array, Float64Array};
    use arrow::datatypes::DataType;

    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Float32 => {
            f64::from(downcast_array::<Float32Array>(array, path, column, ordinal)?.value(row))
        }
        DataType::Float64 => {
            downcast_array::<Float64Array>(array, path, column, ordinal)?.value(row)
        }
        _ => {
            return unsigned_value(array, row, path, column, ordinal)
                .map(|value| value.map(|v| v as f64));
        }
    };
    if !value.is_finite() {
        return Err(column_value_error(path, column, ordinal, "must be finite"));
    }
    Ok(Some(value))
}

fn string_value(
    array: &dyn arrow::array::Array,
    row: usize,
    path: &Path,
    column: &str,
    ordinal: usize,
) -> Result<Option<String>> {
    use arrow::array::{LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::DataType;

    if array.is_null(row) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Utf8 => Ok(Some(
            downcast_array::<StringArray>(array, path, column, ordinal)?
                .value(row)
                .to_owned(),
        )),
        DataType::LargeUtf8 => Ok(Some(
            downcast_array::<LargeStringArray>(array, path, column, ordinal)?
                .value(row)
                .to_owned(),
        )),
        DataType::Utf8View => Ok(Some(
            downcast_array::<StringViewArray>(array, path, column, ordinal)?
                .value(row)
                .to_owned(),
        )),
        DataType::Int32 | DataType::Int64 | DataType::UInt32 | DataType::UInt64 => {
            Ok(unsigned_value(array, row, path, column, ordinal)?.map(|value| value.to_string()))
        }
        data_type => Err(column_value_error(
            path,
            column,
            ordinal,
            &format!("expected a string or integer, got {data_type}"),
        )),
    }
}

fn hash_values(
    array: &dyn arrow::array::Array,
    row: usize,
    path: &Path,
    ordinal: usize,
) -> Result<Vec<i64>> {
    use arrow::array::{Array, Int32Array, Int64Array, LargeListArray, ListArray};
    use arrow::datatypes::DataType;

    if array.is_null(row) {
        return Ok(Vec::new());
    }
    let values = match array.data_type() {
        DataType::List(_) => {
            downcast_array::<ListArray>(array, path, "total_hashes", ordinal)?.value(row)
        }
        DataType::LargeList(_) => {
            downcast_array::<LargeListArray>(array, path, "total_hashes", ordinal)?.value(row)
        }
        data_type => {
            return Err(column_value_error(
                path,
                "total_hashes",
                ordinal,
                &format!("expected an integer list, got {data_type}"),
            ));
        }
    };
    match values.data_type() {
        DataType::Int32 => {
            let values =
                downcast_array::<Int32Array>(values.as_ref(), path, "total_hashes", ordinal)?;
            let mut hashes = Vec::with_capacity(values.len());
            for index in 0..values.len() {
                // `total_hashes` is `list[NonNegativeInt]`: null is not a valid member.
                // Reject null instead of dropping it and rewriting the KV-cache hint.
                if values.is_null(index) {
                    return Err(column_value_error(
                        path,
                        "total_hashes",
                        ordinal,
                        "list element is null",
                    ));
                }
                hashes.push(i64::from(values.value(index)));
            }
            Ok(hashes)
        }
        DataType::Int64 => {
            let values =
                downcast_array::<Int64Array>(values.as_ref(), path, "total_hashes", ordinal)?;
            let mut hashes = Vec::with_capacity(values.len());
            for index in 0..values.len() {
                if values.is_null(index) {
                    return Err(column_value_error(
                        path,
                        "total_hashes",
                        ordinal,
                        "list element is null",
                    ));
                }
                hashes.push(values.value(index));
            }
            Ok(hashes)
        }
        data_type => Err(column_value_error(
            path,
            "total_hashes",
            ordinal,
            &format!("expected integer list elements, got {data_type}"),
        )),
    }
}

fn resolve_session_column(
    has_provided: bool,
    has_poor_man: bool,
    configured: Option<&str>,
) -> Result<Option<&'static str>> {
    let requested = match configured.unwrap_or(DEFAULT_BASETEN_SESSION_COLUMN) {
        DEFAULT_BASETEN_SESSION_COLUMN => DEFAULT_BASETEN_SESSION_COLUMN,
        COL_POOR_MAN_SESSION => COL_POOR_MAN_SESSION,
        other => {
            return Err(DatasetError::Validation(format!(
                "AIPERF_DATASET_BASETEN_SESSION_COLUMN must be {DEFAULT_BASETEN_SESSION_COLUMN} or \
                 {COL_POOR_MAN_SESSION}, got {other}"
            )));
        }
    };
    let has_requested = if requested == DEFAULT_BASETEN_SESSION_COLUMN {
        has_provided
    } else {
        has_poor_man
    };
    if has_requested {
        return Ok(Some(requested));
    }
    let (fallback, has_fallback) = if requested == DEFAULT_BASETEN_SESSION_COLUMN {
        (COL_POOR_MAN_SESSION, has_poor_man)
    } else {
        (DEFAULT_BASETEN_SESSION_COLUMN, has_provided)
    };
    Ok(has_fallback.then_some(fallback))
}

/// Name of the environment variable backing [`selected_session_column`].
///
/// @env type: string (\"provided_session_id\" | \"poor_man_session_id\")
/// @env default: const
/// @env description: Session column preferred by the Baseten trace loader when both `provided_session_id` and `poor_man_session_id` columns exist in the source. Unset defaults to `provided_session_id`, matching Python AIPerf's default. Any other configured value is rejected as a validation error (no fallback). If the preferred column is absent from the source but the other supported column is present, the loader falls back to that other column.
const BASETEN_SESSION_COLUMN_ENV: &str = "AIPERF_DATASET_BASETEN_SESSION_COLUMN";
const DEFAULT_BASETEN_SESSION_COLUMN: &str = "provided_session_id";

fn configured_session_column_from_environment() -> Result<Option<String>> {
    configured_session_column(aiperf_core::env::read_raw(BASETEN_SESSION_COLUMN_ENV))
}

/// Maps the raw environment read to the configured column, verbatim. Tests
/// feed it directly so they never mutate the process environment that the
/// loader tests read concurrently.
fn configured_session_column(
    raw: std::result::Result<Option<String>, aiperf_core::env::EnvError>,
) -> Result<Option<String>> {
    raw.map_err(|error| {
        DatasetError::Validation(format!(
            "failed to read {BASETEN_SESSION_COLUMN_ENV}: {error}"
        ))
    })
}

fn selected_session_column(source: &ColumnarSource) -> Result<Option<&'static str>> {
    let configured = configured_session_column_from_environment()?;
    resolve_session_column(
        source.has_columns(&[DEFAULT_BASETEN_SESSION_COLUMN]),
        source.has_columns(&[COL_POOR_MAN_SESSION]),
        configured.as_deref(),
    )
}

struct ColumnarRows {
    rows: Vec<(BasetenRow, Option<String>, usize)>,
    min_timestamp: f64,
}

#[derive(Debug)]
struct TraceMetadata {
    timestamp: f64,
    session_id: Option<String>,
}

struct BasetenBatchIndices {
    timestamp: usize,
    prompt: usize,
    input_tokens: usize,
    output_tokens: usize,
    duration_e2e_ms: Option<usize>,
    duration_ttft_ms: Option<usize>,
    cached_tokens_reference: Option<usize>,
    total_hashes: Option<usize>,
    block_size: Option<usize>,
}

impl BasetenBatchIndices {
    fn new(batch: &arrow::record_batch::RecordBatch, path: &Path) -> Result<Self> {
        let schema = batch.schema();
        let required = |column: &str| {
            schema.index_of(column).map_err(|_| {
                DatasetError::Validation(format!(
                    "{}: projected batch is missing column {column}",
                    path.display()
                ))
            })
        };
        Ok(Self {
            timestamp: required(COL_TIME)?,
            prompt: required("prompt")?,
            input_tokens: required("input_tokens")?,
            output_tokens: required("output_tokens")?,
            duration_e2e_ms: schema.index_of("duration_e2e_ms").ok(),
            duration_ttft_ms: schema.index_of("duration_ttft_ms").ok(),
            cached_tokens_reference: schema.index_of("cached_tokens_reference").ok(),
            total_hashes: schema.index_of("total_hashes").ok(),
            block_size: schema.index_of("block_size").ok(),
        })
    }

    fn decode(
        &self,
        batch: &arrow::record_batch::RecordBatch,
        row: usize,
        path: &Path,
        ordinal: usize,
    ) -> Result<BasetenRow> {
        let required_unsigned = |index: usize, column: &str| {
            unsigned_value(batch.column(index).as_ref(), row, path, column, ordinal)?
                .ok_or_else(|| column_value_error(path, column, ordinal, "must not be null"))
        };
        let timestamp = required_unsigned(self.timestamp, COL_TIME)?;
        let prompt = string_value(
            batch.column(self.prompt).as_ref(),
            row,
            path,
            "prompt",
            ordinal,
        )?
        .ok_or_else(|| column_value_error(path, "prompt", ordinal, "must not be null"))?;
        let input_tokens = required_unsigned(self.input_tokens, "input_tokens")?;
        let output_tokens = required_unsigned(self.output_tokens, "output_tokens")?;
        let output_length = u32::try_from(output_tokens)
            .map_err(|_| column_value_error(path, "output_tokens", ordinal, "does not fit in u32"))?
            .max(1);
        let duration_e2e_ms = self
            .duration_e2e_ms
            .map(|index| {
                float_value(
                    batch.column(index).as_ref(),
                    row,
                    path,
                    "duration_e2e_ms",
                    ordinal,
                )
            })
            .transpose()?
            .flatten();
        let duration_ttft_ms = self
            .duration_ttft_ms
            .map(|index| {
                float_value(
                    batch.column(index).as_ref(),
                    row,
                    path,
                    "duration_ttft_ms",
                    ordinal,
                )
            })
            .transpose()?
            .flatten();
        let cached_tokens_reference = self
            .cached_tokens_reference
            .map(|index| {
                unsigned_value(
                    batch.column(index).as_ref(),
                    row,
                    path,
                    "cached_tokens_reference",
                    ordinal,
                )
            })
            .transpose()?
            .flatten();
        let total_hashes = self
            .total_hashes
            .map(|index| hash_values(batch.column(index).as_ref(), row, path, ordinal))
            .transpose()?
            .unwrap_or_default();
        let block_size = self
            .block_size
            .map(|index| {
                unsigned_value(
                    batch.column(index).as_ref(),
                    row,
                    path,
                    "block_size",
                    ordinal,
                )?
                .map(|value| {
                    usize::try_from(value).map_err(|_| {
                        column_value_error(path, "block_size", ordinal, "does not fit in usize")
                    })
                })
                .transpose()
            })
            .transpose()?
            .flatten();
        Ok(BasetenRow {
            prompt,
            input_tokens,
            output_tokens,
            total_hashes,
            provided_session_id: None,
            poor_man_session_id: None,
            duration_e2e_ms,
            duration_ttft_ms,
            cached_tokens_reference,
            block_size,
            timestamp: Some(timestamp as f64),
            delay: None,
            output_length,
        })
    }
}

fn sampled_metadata_mask(
    metadata: &[TraceMetadata],
    ratio: Option<f64>,
    has_session_column: bool,
    rng_root: aiperf_core::rng::RngRoot,
) -> Result<Vec<bool>> {
    use aiperf_core::rng::compat::python_random::PythonRandomGenerator;
    use aiperf_core::rng::derive::DerivedRandomGenerator;
    use aiperf_core::rng::random_generator::RandomGenerator;

    let Some(ratio) = ratio.filter(|_| has_session_column) else {
        return Ok(vec![true; metadata.len()]);
    };
    let mut first_timestamps = HashMap::<&str, f64>::new();
    for row in metadata {
        if let Some(session_id) = row.session_id.as_deref() {
            first_timestamps
                .entry(session_id)
                .and_modify(|timestamp| *timestamp = timestamp.min(row.timestamp))
                .or_insert(row.timestamp);
        }
    }
    let mut sessions = first_timestamps
        .into_iter()
        .map(|(session_id, timestamp)| (timestamp, session_id))
        .collect::<Vec<_>>();
    sessions.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.1.cmp(right.1))
    });
    let mut rng = PythonRandomGenerator::from_rng_root(
        rng_root,
        aiperf_core::rng::namespace::DATASET_LOADER_BASETEN_TRACE_SESSION_SAMPLING,
    );
    let mut kept_sessions = sessions
        .iter()
        .filter(|_| rng.uniform(0.0, 1.0) < ratio)
        .map(|(_, session_id)| *session_id)
        .collect::<std::collections::HashSet<_>>();
    if kept_sessions.is_empty() && !sessions.is_empty() {
        let (_, session_id) = rng
            .choice(&sessions)
            .map_err(|error| DatasetError::Validation(error.to_string()))?;
        kept_sessions.insert(*session_id);
    }
    Ok(metadata
        .iter()
        .map(|row| match row.session_id.as_deref() {
            Some(session_id) => kept_sessions.contains(session_id),
            None => rng.uniform(0.0, 1.0) < ratio,
        })
        .collect())
}

/// Rows to reserve before the first batch decodes.
///
/// Both inputs are hints: `row_count` comes from the Parquet footer, which is
/// untrusted, and `max_rows` from configuration. The result is therefore
/// bounded by [`MAX_PREALLOCATED_ROWS`]; the buffer grows as rows decode.
fn presized_row_capacity(row_count: Option<usize>, max_rows: Option<usize>) -> usize {
    let requested = max_rows.map_or_else(
        || row_count.unwrap_or(0),
        |limit| row_count.map_or(limit, |rows| rows.min(limit)),
    );
    requested.min(MAX_PREALLOCATED_ROWS)
}

/// Apply the pre-cap trace filters to one decoded row.
///
/// The offset window is relative to the earliest row in the source and the
/// timestamp is normalized by it, so `min_timestamp` must be the whole-source
/// minimum, not the minimum of whatever prefix has been read. Returns whether
/// the row is retained; a retained row's timestamp is already normalized and
/// speedup-scaled.
fn filter_and_normalize(
    row: &mut BasetenRow,
    min_timestamp: f64,
    config: &LoadConfig,
    replay: &ReplayOptions,
) -> bool {
    if let Some(timestamp) = row.timestamp {
        let mut normalized = timestamp - min_timestamp;
        if !in_window_ms(normalized, config) {
            return false;
        }
        if config
            .max_input_tokens
            .is_some_and(|cap| row.input_tokens > cap)
        {
            return false;
        }
        if replay.speedup != 1.0 {
            normalized /= replay.speedup;
        }
        row.timestamp = Some(normalized);
    }
    true
}

/// Read a columnar trace, retaining at most `retained_cap` rows after the
/// pre-cap filters.
///
/// `sample_cap` bounds the prefix seeded whole-session sampling chooses from;
/// it is `None` when sampling is off. `retained_cap` bounds the rows the caller
/// keeps, and is `None` when sampling owns the cap (the sampled set is already
/// bounded by `sample_cap`).
fn read_columnar_rows(
    path: &Path,
    replay: &ReplayOptions,
    rng_root: aiperf_core::rng::RngRoot,
    sample_cap: Option<usize>,
    retained_cap: Option<usize>,
    config: &LoadConfig,
) -> Result<ColumnarRows> {
    let source = ColumnarSource::open(path)?;
    let session_column = selected_session_column(&source)?;
    let projection = columnar_projection(&source, replay);
    // Whole-session sampling has to see every row's (timestamp, session) pair
    // before it can decide which rows to decode, so that path scans twice.
    // Every other load -- the default -- decodes in one projected pass, which
    // drops a whole extra file scan and a `String` per row that only existed to
    // carry the session id between scans.
    if replay.session_sample_ratio.is_some() {
        return read_sampled_columnar_rows(
            &source,
            path,
            replay,
            rng_root,
            sample_cap,
            session_column,
            projection,
        );
    }
    if let Some(limit) = retained_cap {
        return read_capped_columnar_rows(
            &source,
            path,
            replay,
            config,
            limit,
            session_column,
            projection,
        );
    }
    let mut columns = projection;
    if let Some(session_column) = session_column {
        columns.push(session_column);
    }
    let mut rows = Vec::new();
    // The pre-size is a hint, never a commitment: the footer count is capped
    // and the reservation is fallible, so a corrupt or crafted footer can
    // neither abort the process nor force an unbounded allocation. A failed
    // reservation simply leaves the vector to grow on demand.
    let _ = rows.try_reserve(presized_row_capacity(source.row_count, None));
    let mut min_timestamp = f64::INFINITY;
    let mut ordinal = 0_usize;
    source.for_each_batch(&columns, |batch| {
        let indices = BasetenBatchIndices::new(&batch, path)?;
        let session_index = session_column
            .map(|column| batch.schema().index_of(column))
            .transpose()
            .map_err(|_| {
                DatasetError::Validation(format!("{} is missing session column", path.display()))
            })?;
        for row in 0..batch.num_rows() {
            ordinal += 1;
            // Each row's timestamp validates before its session column and full
            // decode. Validation is interleaved by row: an earlier row's decode
            // error precedes a later row's timestamp or session error.
            // `single_pass_reports_an_earlier_decode_error_before_a_later_null_timestamp`
            // pins that order.
            let timestamp = unsigned_value(
                batch.column(indices.timestamp).as_ref(),
                row,
                path,
                COL_TIME,
                ordinal,
            )?
            .ok_or_else(|| column_value_error(path, COL_TIME, ordinal, "must not be null"))?
                as f64;
            let session_id = session_index
                .map(|index| {
                    string_value(
                        batch.column(index).as_ref(),
                        row,
                        path,
                        session_column.unwrap_or(DEFAULT_BASETEN_SESSION_COLUMN),
                        ordinal,
                    )
                })
                .transpose()?
                .flatten();
            min_timestamp = min_timestamp.min(timestamp);
            rows.push((
                indices.decode(&batch, row, path, ordinal)?,
                session_id,
                ordinal,
            ));
        }
        Ok(true)
    })?;
    Ok(ColumnarRows {
        rows,
        min_timestamp,
    })
}

/// Read a columnar trace under a retained-row cap, stopping the decode as soon
/// as the cap is met.
///
/// The cap counts rows the pre-cap filters keep, so the decode cannot stop at
/// `limit` source rows: it must keep reading until `limit` rows are retained.
/// That still bounds the retained vector by `limit` and stops pulling batches
/// once it is full, so a capped run over a multi-GB trace holds prefix-sized
/// decoded memory instead of the whole trace.
///
/// The timestamp minimum needs one extra pass over the timestamp column alone:
/// the offset window and timestamp normalization are relative to the earliest
/// row in the whole source, so it cannot be taken from the retained prefix.
/// That pass is silent about per-row failures -- the decode pass below
/// re-validates every row it reaches in source order, so a diagnostic is never
/// reordered or invented by the pre-pass. Rows past the retained prefix are
/// not validated, which is the same tail the registry's post-load truncation
/// would discard.
fn read_capped_columnar_rows(
    source: &ColumnarSource,
    path: &Path,
    replay: &ReplayOptions,
    config: &LoadConfig,
    limit: usize,
    session_column: Option<&'static str>,
    mut columns: Vec<&'static str>,
) -> Result<ColumnarRows> {
    let mut min_timestamp = f64::INFINITY;
    let mut pre_ordinal = 0_usize;
    source.for_each_batch(&[COL_TIME], |batch| {
        let index = batch.schema().index_of(COL_TIME).map_err(|_| {
            DatasetError::Validation(format!("{} is missing {COL_TIME}", path.display()))
        })?;
        for row in 0..batch.num_rows() {
            pre_ordinal += 1;
            if let Some(timestamp) = unsigned_value(
                batch.column(index).as_ref(),
                row,
                path,
                COL_TIME,
                pre_ordinal,
            )
            .ok()
            .flatten()
            {
                min_timestamp = min_timestamp.min(timestamp as f64);
            }
        }
        Ok(true)
    })?;
    if let Some(session_column) = session_column {
        columns.push(session_column);
    }
    let mut rows = Vec::new();
    let _ = rows.try_reserve(presized_row_capacity(source.row_count, Some(limit)));
    let mut ordinal = 0_usize;
    source.for_each_batch(&columns, |batch| {
        let indices = BasetenBatchIndices::new(&batch, path)?;
        let session_index = session_column
            .map(|column| batch.schema().index_of(column))
            .transpose()
            .map_err(|_| {
                DatasetError::Validation(format!("{} is missing session column", path.display()))
            })?;
        for row in 0..batch.num_rows() {
            ordinal += 1;
            // Validate the timestamp before the row's full decode; the decoded
            // row carries the same value, so it is not bound here.
            unsigned_value(
                batch.column(indices.timestamp).as_ref(),
                row,
                path,
                COL_TIME,
                ordinal,
            )?
            .ok_or_else(|| column_value_error(path, COL_TIME, ordinal, "must not be null"))?;
            let session_id = session_index
                .map(|index| {
                    string_value(
                        batch.column(index).as_ref(),
                        row,
                        path,
                        session_column.unwrap_or(DEFAULT_BASETEN_SESSION_COLUMN),
                        ordinal,
                    )
                })
                .transpose()?
                .flatten();
            let mut decoded = indices.decode(&batch, row, path, ordinal)?;
            if !filter_and_normalize(&mut decoded, min_timestamp, config, replay) {
                continue;
            }
            rows.push((decoded, session_id, ordinal));
            if rows.len() >= limit {
                return Ok(false);
            }
        }
        Ok(true)
    })?;
    Ok(ColumnarRows {
        rows,
        min_timestamp,
    })
}

/// The columns every decode pass projects: the required set plus whichever
/// optional columns this file has and the replay options admit.
fn columnar_projection(source: &ColumnarSource, replay: &ReplayOptions) -> Vec<&'static str> {
    let mut columns = required_columns().to_vec();
    for column in [
        "duration_e2e_ms",
        "duration_ttft_ms",
        "cached_tokens_reference",
    ] {
        if source.has_columns(&[column]) {
            columns.push(column);
        }
    }
    if !replay.omit_kv_hints {
        for column in ["total_hashes", "block_size"] {
            if source.has_columns(&[column]) {
                columns.push(column);
            }
        }
    }
    columns
}

/// Whole-session sampling path: one metadata pass resolves the kept sessions,
/// then one decode pass reads only the kept rows.
fn read_sampled_columnar_rows(
    source: &ColumnarSource,
    path: &Path,
    replay: &ReplayOptions,
    rng_root: aiperf_core::rng::RngRoot,
    max_rows: Option<usize>,
    session_column: Option<&'static str>,
    columns: Vec<&'static str>,
) -> Result<ColumnarRows> {
    let mut metadata_columns = vec![COL_TIME];
    if let Some(session_column) = session_column {
        metadata_columns.push(session_column);
    }
    let mut metadata = Vec::new();
    source.for_each_batch(&metadata_columns, |batch| {
        if max_rows.is_some_and(|limit| metadata.len() >= limit) {
            return Ok(false);
        }
        let timestamp_index = batch.schema().index_of(COL_TIME).map_err(|_| {
            DatasetError::Validation(format!("{} is missing {COL_TIME}", path.display()))
        })?;
        let session_index = session_column
            .map(|column| batch.schema().index_of(column))
            .transpose()
            .map_err(|_| {
                DatasetError::Validation(format!("{} is missing session column", path.display()))
            })?;
        for row in 0..batch.num_rows() {
            if max_rows.is_some_and(|limit| metadata.len() >= limit) {
                break;
            }
            let ordinal = metadata.len() + 1;
            let timestamp = unsigned_value(
                batch.column(timestamp_index).as_ref(),
                row,
                path,
                COL_TIME,
                ordinal,
            )?
            .ok_or_else(|| column_value_error(path, COL_TIME, ordinal, "must not be null"))?
                as f64;
            let session_id = session_index
                .map(|index| {
                    string_value(
                        batch.column(index).as_ref(),
                        row,
                        path,
                        session_column.unwrap_or(DEFAULT_BASETEN_SESSION_COLUMN),
                        ordinal,
                    )
                })
                .transpose()?
                .flatten();
            metadata.push(TraceMetadata {
                timestamp,
                session_id,
            });
        }
        Ok(!max_rows.is_some_and(|limit| metadata.len() >= limit))
    })?;
    let min_timestamp = metadata
        .iter()
        .map(|row| row.timestamp)
        .fold(f64::INFINITY, f64::min);
    let keep = sampled_metadata_mask(
        &metadata,
        replay.session_sample_ratio,
        session_column.is_some(),
        rng_root,
    )?;
    let mut rows = Vec::with_capacity(keep.iter().filter(|is_kept| **is_kept).count());
    let mut ordinal = 0_usize;
    source.for_each_batch(&columns, |batch| {
        let indices = BasetenBatchIndices::new(&batch, path)?;
        for row in 0..batch.num_rows() {
            if ordinal >= metadata.len() {
                break;
            }
            let metadata_row = metadata.get(ordinal).ok_or_else(|| {
                DatasetError::Validation(format!(
                    "{} changed row count between columnar scans",
                    path.display()
                ))
            })?;
            let is_kept = keep.get(ordinal).copied().unwrap_or(false);
            ordinal += 1;
            if !is_kept {
                continue;
            }
            rows.push((
                indices.decode(&batch, row, path, ordinal)?,
                metadata_row.session_id.clone(),
                ordinal,
            ));
        }
        Ok(ordinal < metadata.len())
    })?;
    if ordinal != metadata.len() {
        return Err(DatasetError::Validation(format!(
            "{} changed row count between columnar scans",
            path.display()
        )));
    }
    Ok(ColumnarRows {
        rows,
        min_timestamp,
    })
}

#[async_trait]
impl DatasetLoader for BasetenTraceDatasetLoader {
    fn name(&self) -> &str {
        "baseten_trace"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        let Some(path) = &probe.path else {
            return false;
        };
        if !matches!(
            path.extension().and_then(|extension| extension.to_str()),
            Some("parquet" | "arrow" | "ipc")
        ) {
            return false;
        }
        ColumnarSource::open(path).is_ok_and(|source| can_load_columnar_schema(&source.schema))
    }

    fn reads_parquet(&self) -> bool {
        true
    }

    /// A Baseten capture is one Arrow/Parquet file, never a directory of shards.
    fn reads_parquet_directories(&self) -> bool {
        false
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let replay = ReplayOptions::from_options(&config.options)?;
        replay.reject_extra_input_collisions(&config.endpoint_extra)?;
        // A cap that bounds the source read is row-identical to the registry's
        // post-filter truncation only when the loader drops nothing. This
        // loader drops rows in the offset-window / `max_isl` filter, so the cap
        // must count rows the filter KEEPS. The columnar read therefore applies
        // the filters itself and stops once `max_rows` rows are retained, and
        // the remote read is left uncapped with the retained-row cap applied
        // after the filters below. The one exception is seeded whole-session
        // sampling, which chooses sessions from the (capped) prefix — capping
        // before sampling is what keeps the sampled set stable, so that path
        // bounds the read by `max_rows` and does not re-cap after filtering.
        let sampling = replay.session_sample_ratio.is_some();
        let sample_cap = if sampling { config.max_rows } else { None };
        let retained_cap = if sampling { None } else { config.max_rows };
        let (mut raw_rows, columnar_min_timestamp, source_filtered) = match &config.source {
            DatasetSource::Path(path) => {
                {
                    let columnar = read_columnar_rows(
                        path,
                        &replay,
                        config.rng_root,
                        sample_cap,
                        retained_cap,
                        config,
                    )?;
                    // One shared path for the whole file: a per-row `Arc::from` would allocate
                    // a fresh `Arc` for every row.
                    let shared_path: std::sync::Arc<std::path::Path> =
                        std::sync::Arc::from(path.as_path());
                    let rows = columnar
                        .rows
                        .into_iter()
                        .map(|(row, group_key, ordinal)| {
                            (
                                row,
                                group_key,
                                RowOrigin::FileLine {
                                    path: std::sync::Arc::clone(&shared_path),
                                    line: ordinal,
                                },
                            )
                        })
                        .collect();
                    // `read_capped_columnar_rows` already applied the pre-cap
                    // filters and normalized each retained row; re-running the
                    // filter loop would subtract the minimum a second time.
                    (rows, Some(columnar.min_timestamp), retained_cap.is_some())
                }
            }
            DatasetSource::Url(_) | DatasetSource::HuggingFace { .. } => {
                // Public / `--hf-dataset --hf-format baseten_trace` path: reuse the
                // shared remote parquet/jsonl acquisition, then apply baseten
                // replay normalization below.
                let mut remote_config = config.clone();
                remote_config.max_rows = sample_cap;
                // The Hugging Face arm reads the nested source cap, not
                // `LoadConfig::max_rows`; leaving it set would spend the cap on
                // rows the pre-cap filters discard.
                if let DatasetSource::HuggingFace { max_rows, .. } = &mut remote_config.source {
                    *max_rows = sample_cap;
                }
                let rows = load_raw_rows(&remote_config).await?;
                let rows = rows
                    .into_iter()
                    .map(|raw| {
                        parse_row(&raw.value, &raw.origin).map(|row| (row, None, raw.origin))
                    })
                    .collect::<Result<Vec<_>>>()?;
                (rows, None, false)
            }
            _ => {
                return Err(DatasetError::Validation(
                    "baseten_trace requires a Parquet file path, URL, or Hugging Face source"
                        .into(),
                ));
            }
        };
        let min_timestamp = columnar_min_timestamp.unwrap_or_else(|| {
            raw_rows
                .iter()
                .filter_map(|(row, _, _)| row.timestamp)
                .fold(f64::INFINITY, f64::min)
        });
        let mut out = Vec::with_capacity(raw_rows.len());
        let mut next_ordinal = 0_u64;
        // Retained-row cap: counts rows the filters below keep, so an ineligible
        // row never consumes a slot. `None` when the source read was already
        // capped before seeded session sampling (see `sample_cap`).
        let filter_cap = retained_cap;
        // Oracle `_filter_and_cap_trace` ordering: offset window first, and an
        // offset-skipped row never also counts toward max_isl. The oracle's
        // baseten loader overrides `load_dataset` and
        // never raises its everything-filtered message, so an empty result
        // keeps the pre-existing behavior.
        for (row, group_key, origin) in raw_rows.drain(..) {
            let mut row = row;
            // A columnar capped read already filtered and normalized each row;
            // only the remote arm still filters here.
            if !source_filtered && !filter_and_normalize(&mut row, min_timestamp, config, &replay) {
                continue;
            }
            let group_key = if columnar_min_timestamp.is_some() {
                Some(group_key.unwrap_or_else(|| {
                    let group_key = format!("baseten_{next_ordinal:06}");
                    next_ordinal += 1;
                    group_key
                }))
            } else {
                None
            };
            out.push(RawRow {
                source_scope: None,
                // The row is already typed here; hand it to the paired
                // composer through the typed channel instead of encoding it as
                // a `Value` object for the composer to decode straight back.
                value: Value::Null,
                // The paired `BasetenTraceComposer` reads the typed row only
                // and never retains wire bytes, so no per-row wire is produced.
                wire: None,
                session_id: None,
                group_key,
                typed: Some(TypedRowPayload::Baseten(Box::new(row))),
                origin,
            });
            if filter_cap.is_some_and(|cap| out.len() >= cap) {
                break;
            }
        }
        Ok(out)
    }

    /// The cap is honored, but after the offset-window / `max_isl` filter:
    /// `load` retains the first `max_rows` *eligible* rows, which is exactly
    /// what the registry's post-load truncation would keep, so letting the
    /// registry hand the cap down is row-identical. Seeded whole-session
    /// sampling still caps the read before sampling, which is why this cannot
    /// simply be `false`: the registry would clear the cap and change the
    /// sampled set.
    fn row_cap_bounds_source_read(&self) -> bool {
        true
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::baseten::BuiltinBasetenDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "BasetenTraceDatasetLoader",
        },
        id: "baseten_trace",
        registration_order: 18,
        register: |registry| registry.register_declared(
            "baseten_trace",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(BasetenTraceDatasetLoader),
                ::std::sync::Arc::new(BasetenTraceComposer),
            )
        ),
    }
);

fn in_window_ms(timestamp_ms: f64, config: &LoadConfig) -> bool {
    config
        .start_offset_ms
        .is_none_or(|start| timestamp_ms >= start)
        && config.end_offset_ms.is_none_or(|end| timestamp_ms <= end)
}

/// Take the row the paired loader already decoded, or decode it here.
///
/// The loader builds a [`BasetenRow`] directly from the columnar read and hands
/// it over in [`RawRow::typed`], so the composer does not walk a `Value` object
/// it never needed. A row without that typed payload — a hand-built row, or a
/// producer that keeps the generic path — still decodes here, so the fallback
/// is exactly the pre-typed-channel behavior.
fn take_baseten_row(value: Value, typed: Option<TypedRowPayload>) -> Result<BasetenRow> {
    match typed {
        Some(TypedRowPayload::Baseten(row)) => Ok(*row),
        _ => row_from_value(value),
    }
}

/// Consumes the intermediate JSON value back into a row, moving the prompt text
/// and hash ids out of the tree instead of copying them.
///
/// This is the fallback for a [`RawRow`] that carries no typed payload; the
/// paired loader's own rows never reach it.
fn row_from_value(mut value: Value) -> Result<BasetenRow> {
    let Value::Object(object) = &mut value else {
        return Err(DatasetError::Validation(
            "invalid baseten_trace intermediate row".into(),
        ));
    };
    let prompt = match object.remove("prompt") {
        Some(Value::String(prompt)) => prompt,
        _ => String::new(),
    };
    let total_hashes = match object.remove("total_hashes") {
        Some(Value::Array(values)) => values.into_iter().filter_map(|v| v.as_i64()).collect(),
        _ => Vec::new(),
    };
    let provided_session_id = match object.remove("provided_session_id") {
        Some(Value::String(session_id)) => Some(session_id),
        _ => None,
    };
    let poor_man_session_id = match object.remove("poor_man_session_id") {
        Some(Value::String(session_id)) => Some(session_id),
        _ => None,
    };
    Ok(BasetenRow {
        prompt,
        input_tokens: object
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: object
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        total_hashes,
        provided_session_id,
        poor_man_session_id,
        duration_e2e_ms: object.get("duration_e2e_ms").and_then(Value::as_f64),
        duration_ttft_ms: object.get("duration_ttft_ms").and_then(Value::as_f64),
        cached_tokens_reference: object
            .get("cached_tokens_reference")
            .and_then(Value::as_u64),
        block_size: object
            .get("block_size")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok()),
        timestamp: object.get("timestamp").and_then(Value::as_f64),
        delay: None,
        output_length: object
            .get("output_length")
            .and_then(Value::as_u64)
            .map(|value| value as u32)
            .unwrap_or(1),
    })
}

impl Composer for BasetenTraceComposer {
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

/// Apply the shared trace-synthesis transform to grouped Baseten rows.
///
/// The oracle's Baseten loader accepts output-length synthesis and the
/// ISL/OSL caps and rejects the timestamp-speedup and hash-reshaping fields
/// (`baseten_trace.py`), so the only structural transform that can
/// reach here is `output_len_multiplier`; the composer applies it to the
/// recorded output length. `hash_ids` are excluded from the oracle's
/// synthesized dict, which keeps the forwarded KV hints aligned with the
/// verbatim prompt — the same reason the loader rejects prompt reshaping.
///
/// Native runs this transform after open-loop-strict session explosion or
/// closed-loop back-pressure and idle-gap reflow; Python synthesizes grouped
/// traces before `convert_to_conversations` applies those adjustments. This is
/// harmless for the transform Baseten accepts: output-length synthesis only
/// rewrites each row's own output length. Timestamps are withheld from the
/// synthesizer (speedup is rejected, so it has nothing to scale) because the
/// replay speedup may already have made them fractional and the synthesizer
/// truncates every timestamp it is given.
fn synthesize_baseten_sessions(
    sessions: &mut [(String, Vec<BasetenRow>)],
    config: &ComposeConfig,
) -> Result<()> {
    let Some(synthesis) = config
        .trace_synthesis
        .as_ref()
        .filter(|synthesis| synthesis.has_structural_transform())
    else {
        return Ok(());
    };
    let mut records = sessions
        .iter()
        .flat_map(|(_, rows)| rows)
        .map(|row| TraceSynthesisRecord {
            hash_ids: Vec::new(),
            input_length: row.input_tokens,
            timestamp_ms: None,
            output_length: Some(row.output_length),
        })
        .collect::<Vec<_>>();
    PrefixTraceSynthesizer::new(synthesis.clone(), config.rng_root)?.synthesize(&mut records)?;
    for (row, synthesized) in sessions
        .iter_mut()
        .flat_map(|(_, rows)| rows.iter_mut())
        .zip(records)
    {
        if let Some(output_length) = synthesized.output_length {
            row.output_length = output_length;
        }
    }
    Ok(())
}

impl BasetenTraceComposer {
    /// Compose one trace file, optionally reporting the stage split.
    ///
    /// The stages are the parse/group/order pass, the whole-corpus token count,
    /// and the serial conversation assembly. `compose_tokenize` covers the
    /// prepared batch decision and, when the tokenizer takes the batch, the
    /// parallel count; a backend that keeps the inline per-row count carries
    /// that cost in `compose_assemble` instead, so the two legs' `compose_tokenize`
    /// values are not comparable across backends.
    #[allow(clippy::too_many_arguments)]
    fn compose_inner(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        _session_ids: &mut SessionIdGenerator,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        let replay = ReplayOptions::from_options(&config.format_options)?;
        let parse_span = timing.map(|timing| timing.span("compose_parse"));
        let has_resolved_groups = rows.iter().all(|row| row.group_key.is_some());
        let mut group_keys = Vec::with_capacity(rows.len());
        let mut parsed = Vec::with_capacity(rows.len());
        for row in rows {
            let RawRow {
                value,
                group_key,
                typed,
                ..
            } = row;
            group_keys.push(group_key);
            parsed.push(take_baseten_row(value, typed)?);
        }

        // Open-loop idle-gap reflow runs on every timed row, before grouping,
        // so a sparse (sampled) trace does not idle through dead air.
        // Closed-loop defers the reflow until after back-pressure clears
        // continuation timestamps, so it only touches session-start turns.
        if replay.open_loop && replay.max_idle_gap_cap_ms.is_some() {
            apply_idle_gap_cap(&mut parsed, replay.max_idle_gap_cap_ms);
        }

        let session_key = (!has_resolved_groups)
            .then(|| choose_session_key(&parsed))
            .flatten();
        if !has_resolved_groups && let Some(ratio) = replay.session_sample_ratio {
            sample_trace_sessions(&mut parsed, session_key, ratio, config.rng_root)?;
        }

        let mut groups: HashMap<String, Vec<BasetenRow>> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        let mut next_ordinal: u64 = 0;
        for (index, row) in parsed.drain(..).enumerate() {
            let session_id = group_keys
                .get_mut(index)
                .and_then(Option::take)
                .or_else(|| match session_key {
                    Some(SessionKey::Provided) => row.provided_session_id.clone(),
                    Some(SessionKey::PoorMan) => row.poor_man_session_id.clone(),
                    None => None,
                })
                .unwrap_or_else(|| {
                    let id = format!("baseten_{next_ordinal:06}");
                    next_ordinal += 1;
                    id
                });
            // One hash probe per row instead of a `contains_key` probe followed
            // by an `entry` probe for the same key.
            match groups.entry(session_id) {
                Entry::Occupied(mut occupied) => occupied.get_mut().push(row),
                Entry::Vacant(vacant) => {
                    order.push(vacant.key().clone());
                    vacant.insert(Vec::new()).push(row);
                }
            }
        }
        for rows in groups.values_mut() {
            rows.sort_by(|a, b| {
                a.timestamp
                    .unwrap_or(0.0)
                    .partial_cmp(&b.timestamp.unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        // Order sessions by first-event timestamp (then session id), matching
        // Python's `_order_groups`.
        order.sort_by(|a, b| {
            let ta = groups[a]
                .first()
                .and_then(|row| row.timestamp)
                .unwrap_or(0.0);
            let tb = groups[b]
                .first()
                .and_then(|row| row.timestamp)
                .unwrap_or(0.0);
            ta.partial_cmp(&tb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(b))
        });

        let mut sessions: Vec<(String, Vec<BasetenRow>)> = order
            .into_iter()
            .map(|id| {
                let rows = groups.remove(&id).unwrap_or_default();
                (id, rows)
            })
            .collect();

        if replay.open_loop && replay.open_loop_strict {
            let mut exploded = Vec::new();
            for (session_id, rows) in sessions {
                for (index, row) in rows.into_iter().enumerate() {
                    exploded.push((format!("{session_id}#{index}"), vec![row]));
                }
            }
            sessions = exploded;
        } else if !replay.open_loop {
            for (_, rows) in &mut sessions {
                apply_back_pressure(rows, &replay);
            }
            if replay.max_idle_gap_cap_ms.is_some() {
                let mut flat: Vec<&mut BasetenRow> = sessions
                    .iter_mut()
                    .flat_map(|(_, rows)| rows.iter_mut())
                    .collect();
                let timed_ms: Vec<f64> = flat.iter().filter_map(|row| row.timestamp).collect();
                let timed_indices: Vec<usize> = flat
                    .iter()
                    .enumerate()
                    .filter(|(_, row)| row.timestamp.is_some())
                    .map(|(index, _)| index)
                    .collect();
                let reflowed = reflow_idle_gaps(&timed_ms, replay.max_idle_gap_cap_ms);
                for (position, &index) in timed_indices.iter().enumerate() {
                    flat[index].timestamp = Some(reflowed[position]);
                }
            }
        }
        synthesize_baseten_sessions(&mut sessions, config)?;
        drop(parse_span);

        // The composer needs only each prompt's token count, and every prompt is
        // known before the assembly loop, so state the combined size once and
        // count the corpus as one batch instead of encoding row by row. A cold
        // build whose corpus repays the tokenizer's one-time preparation
        // publishes the linear-time encode path first and then counts in
        // parallel; a small first load keeps the inline per-row count.
        //
        // The counts are retained as per-row results, not a single error, so a
        // failing prompt still surfaces on its own row's turn, after that row
        // was parsed and validated — the same precedence the serial loop had.
        let tokenize_span = timing.map(|timing| timing.span("compose_tokenize"));
        let mut prepared_counts = {
            let total_bytes = sessions.iter().fold(0_usize, |bytes, (_, rows)| {
                rows.iter()
                    .fold(bytes, |bytes, row| bytes + row.prompt.len())
            });
            // `count_batch` divides the batch across the process-wide pool, so
            // the preparation is amortized against work the pool divides and
            // the bound scales with that width.
            tokenizer
                .prepare_batch_for(total_bytes, tokenizer.count_batch_parallelism())
                .then(|| {
                    let text_count = sessions.iter().map(|(_, rows)| rows.len()).sum();
                    let mut texts = Vec::with_capacity(text_count);
                    for (_, rows) in &sessions {
                        for row in rows {
                            texts.push(row.prompt.as_str());
                        }
                    }
                    tokenizer.count_batch(&texts).into_iter()
                })
        };
        drop(tokenize_span);

        let assemble_span = timing.map(|timing| timing.span("compose_assemble"));
        let mut conversations = Vec::with_capacity(sessions.len());
        let mut accounting = TraceRowAccounting::default();
        for (session_id, rows) in sessions {
            let mut conversation = Conversation::new(SessionId::new(session_id));
            if rows.len() > 1 {
                conversation.context_mode =
                    config.stamped_context_mode(ConversationContextMode::MessageArrayWithResponses);
            }

            for row in rows {
                // Stored text accounting uses the local tokenizer count; the
                // REPORTED input_tokens below stays the recorded value regardless,
                // since the wire sends this literal prompt text verbatim and
                // the original request was tokenized by a possibly-different
                // tokenizer -- matching Python's faithful-replay design
                // (`trace.input_length = int(trace.input_tokens)`, fully
                // decoupled from any local re-tokenization).
                let encode_tokens = match prepared_counts.as_mut().and_then(Iterator::next) {
                    Some(count) => count?,
                    None => tokenizer.count(&row.prompt)?,
                };
                // Cap once and reuse for both max_tokens and the injected
                // min_tokens hint -- Python applies max_osl capping
                // (_cap_grouped_traces_max_osl) before building the request
                // body, so min_tokens reflects the CAPPED length. Using the
                // raw recorded length for min_tokens here would let it
                // exceed max_tokens whenever `max_output_tokens` caps below
                // a row's recorded output_tokens, an invalid request.
                let capped_output_length = accounting
                    .cap_trace_output(Some(row.output_length), config.max_output_tokens)
                    .unwrap_or(row.output_length);
                let outcome = recorded_outcome(&row);
                let timestamp_ms = row.timestamp;
                let delay_ms = row.delay;
                let input_tokens = row.input_tokens;
                // Both large fields are consumed, not borrowed: the request body
                // takes the hash-id vector and the segment store takes the
                // prompt, so neither is copied out of the row.
                let extra_body = build_request_body(
                    row.total_hashes,
                    row.block_size,
                    capped_output_length,
                    &replay,
                );
                // `row.prompt` is an owned `String` and therefore already valid
                // UTF-8; the byte-taking entry point would re-validate the
                // whole prompt and wrap it in a `Bytes` only to hand the bytes
                // straight back.
                let handle = segments.intern_text_str(
                    "user",
                    &row.prompt,
                    u32::try_from(encode_tokens).map_err(|_| {
                        DatasetError::Validation("text token count exceeds u32".into())
                    })?,
                )?;
                let extra_body_handle = if extra_body.as_object().is_some_and(|obj| !obj.is_empty())
                {
                    let bytes = serde_json::to_vec(&extra_body).map_err(DatasetError::from)?;
                    let handle = segments.intern_raw(Bytes::from(bytes))?;

                    Some(handle)
                } else {
                    None
                };
                let mut turn = Turn {
                    timestamp_ms,
                    delay_ms,
                    recorded_outcome: outcome,
                    input_tokens: Some(input_tokens),
                    max_tokens: Some(capped_output_length),
                    extra_body: extra_body_handle,
                    content: smallvec![ContentGroup {
                        kind: MediaKind::Text,
                        name: "text".into(),
                        handles: smallvec![handle],
                        uuids: smallvec![],
                        intentional_empty: false,
                    }],
                    ..Turn::default()
                };
                config.finalizer()?.finalize_turn(&mut turn)?;
                conversation.turns.push(turn);
            }
            conversations.push(conversation);
        }
        drop(assemble_span);
        accounting.log_capping(config.max_output_tokens);
        Ok(conversations)
    }
}

fn recorded_outcome(row: &BasetenRow) -> Option<RecordedOutcome> {
    if row.duration_e2e_ms.is_none()
        && row.duration_ttft_ms.is_none()
        && row.cached_tokens_reference.is_none()
    {
        return None;
    }
    Some(RecordedOutcome {
        duration_e2e_ms: row.duration_e2e_ms,
        duration_ttft_ms: row.duration_ttft_ms,
        cached_tokens_reference: row.cached_tokens_reference,
    })
}

fn apply_idle_gap_cap(rows: &mut [BasetenRow], cap_ms: Option<f64>) {
    let timed_ms: Vec<f64> = rows.iter().filter_map(|row| row.timestamp).collect();
    if timed_ms.is_empty() {
        return;
    }
    let reflowed = reflow_idle_gaps(&timed_ms, cap_ms);
    let mut position = 0;
    for row in rows.iter_mut() {
        if row.timestamp.is_some() {
            row.timestamp = Some(reflowed[position]);
            position += 1;
        }
    }
}

/// Convert continuation turns from absolute timestamps to inter-turn delays.
/// The recorded start-to-start gap already includes the prior turn's service
/// time, and fixed-schedule replay applies `delay` AFTER the prior turn
/// completes, so subtract the prior turn's recorded end-to-end duration to
/// avoid double-counting server time. `duration_e2e_ms` is not
/// speedup-scaled, so divide it to match the already-scaled timestamps.
fn apply_back_pressure(rows: &mut [BasetenRow], replay: &ReplayOptions) {
    let mut prev_ts: Option<f64> = None;
    let mut prev_e2e_ms = 0.0_f64;
    for (index, row) in rows.iter_mut().enumerate() {
        let ts = row.timestamp.unwrap_or(0.0);
        if index == 0 {
            prev_ts = Some(ts);
            prev_e2e_ms = row.duration_e2e_ms.unwrap_or(0.0) / replay.speedup;
            continue;
        }
        let gap = (ts - prev_ts.unwrap_or(0.0)).max(0.0);
        let delay = (gap - prev_e2e_ms).max(0.0);
        row.delay = Some(replay.clamp_delay(delay));
        row.timestamp = None;
        prev_ts = Some(ts);
        prev_e2e_ms = row.duration_e2e_ms.unwrap_or(0.0) / replay.speedup;
    }
}

/// KV-cache-aware routing hints injected per-turn: `min_tokens` from the
/// max-osl-capped output length (matching `max_tokens`, both derived from
/// the same value so the pair is never contradictory), plus
/// `hash_ids`/`block_size` unless `--omit-kv-hints` is set. Inert when
/// there is no routing choice; some strict frontends reject unknown body
/// params, hence the opt-out.
///
/// The hash ids are taken by value: the request body is their last consumer, so
/// the hint tree owns them instead of cloning a vector per row. Insertion order
/// and value shapes are the request wire and must stay unchanged.
fn build_request_body(
    total_hashes: Vec<i64>,
    block_size: Option<usize>,
    capped_output_length: u32,
    replay: &ReplayOptions,
) -> Value {
    let mut body = Map::with_capacity(3);
    if replay.force_min_tokens {
        body.insert("min_tokens".to_string(), Value::from(capped_output_length));
    }
    if !replay.omit_kv_hints {
        if !total_hashes.is_empty() {
            body.insert(
                "hash_ids".to_string(),
                Value::Array(total_hashes.into_iter().map(Value::from).collect()),
            );
        }
        if let Some(block_size) = block_size {
            body.insert("block_size".to_string(), Value::from(block_size));
        }
    }
    Value::Object(body)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int64Array, ListArray, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::ipc::writer::FileWriter;
    use parquet::data_type::{ByteArrayType, Int64Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use serde_json::json;

    use super::*;
    use crate::dataset::DatasetProbe;
    use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
    use aiperf_core::host_probe::allocation_probe::AllocationProbe;
    use aiperf_core::rng::RngRoot;
    use aiperf_core::segment_store::SegmentStore;
    use aiperf_core::segment_store::segment::ContentMetadata;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    struct FixtureRow {
        timestamp_start_unix_ms: i64,
        prompt: &'static str,
        input_tokens: i64,
        output_tokens: i64,
        provided_session_id: &'static str,
        duration_e2e_ms: i64,
        duration_ttft_ms: Option<i64>,
        cached_tokens_reference: Option<i64>,
    }

    /// Write a minimal Baseten-shaped Parquet fixture (the required columns
    /// plus `provided_session_id`/`duration_e2e_ms` and the nullable
    /// `duration_ttft_ms`/`cached_tokens_reference`) to a temp file, return
    /// its path.
    fn write_fixture(directory: &Path, rows: &[FixtureRow]) -> std::path::PathBuf {
        let schema = Arc::new(
            parse_message_type(
                "message schema {
                    REQUIRED INT64 timestamp_start_unix_ms;
                    REQUIRED BYTE_ARRAY prompt (UTF8);
                    REQUIRED INT64 input_tokens;
                    REQUIRED INT64 output_tokens;
                    REQUIRED BYTE_ARRAY provided_session_id (UTF8);
                    REQUIRED INT64 duration_e2e_ms;
                    OPTIONAL INT64 duration_ttft_ms;
                    OPTIONAL INT64 cached_tokens_reference;
                }",
            )
            .unwrap(),
        );
        let path = directory.join("baseten.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, Default::default()).unwrap();
        let mut row_group = writer.next_row_group().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(
                &rows
                    .iter()
                    .map(|r| r.timestamp_start_unix_ms)
                    .collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<ByteArrayType>()
            .write_batch(
                &rows
                    .iter()
                    .map(|r| parquet::data_type::ByteArray::from(r.prompt.as_bytes().to_vec()))
                    .collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(
                &rows.iter().map(|r| r.input_tokens).collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(
                &rows.iter().map(|r| r.output_tokens).collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<ByteArrayType>()
            .write_batch(
                &rows
                    .iter()
                    .map(|r| {
                        parquet::data_type::ByteArray::from(
                            r.provided_session_id.as_bytes().to_vec(),
                        )
                    })
                    .collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(
                &rows.iter().map(|r| r.duration_e2e_ms).collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        let values = rows
            .iter()
            .filter_map(|row| row.duration_ttft_ms)
            .collect::<Vec<_>>();
        let definition_levels = rows
            .iter()
            .map(|row| i16::from(row.duration_ttft_ms.is_some()))
            .collect::<Vec<_>>();
        column
            .typed::<Int64Type>()
            .write_batch(&values, Some(&definition_levels), None)
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        let values = rows
            .iter()
            .filter_map(|row| row.cached_tokens_reference)
            .collect::<Vec<_>>();
        let definition_levels = rows
            .iter()
            .map(|row| i16::from(row.cached_tokens_reference.is_some()))
            .collect::<Vec<_>>();
        column
            .typed::<Int64Type>()
            .write_batch(&values, Some(&definition_levels), None)
            .unwrap();
        column.close().unwrap();

        row_group.close().unwrap();
        writer.close().unwrap();
        path
    }

    fn write_arrow_fixture(
        directory: &Path,
        suffix: &str,
        rows: &[FixtureRow],
    ) -> std::path::PathBuf {
        let schema = Arc::new(Schema::new(vec![
            Field::new(COL_TIME, DataType::Int64, false),
            Field::new("prompt", DataType::Utf8, false),
            Field::new("input_tokens", DataType::Int64, false),
            Field::new("output_tokens", DataType::Int64, false),
            Field::new(DEFAULT_BASETEN_SESSION_COLUMN, DataType::Utf8, false),
            Field::new("duration_e2e_ms", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    rows.iter().map(|row| row.timestamp_start_unix_ms),
                )),
                Arc::new(StringArray::from_iter_values(
                    rows.iter().map(|row| row.prompt),
                )),
                Arc::new(Int64Array::from_iter_values(
                    rows.iter().map(|row| row.input_tokens),
                )),
                Arc::new(Int64Array::from_iter_values(
                    rows.iter().map(|row| row.output_tokens),
                )),
                Arc::new(StringArray::from_iter_values(
                    rows.iter().map(|row| row.provided_session_id),
                )),
                Arc::new(Int64Array::from_iter_values(
                    rows.iter().map(|row| row.duration_e2e_ms),
                )),
            ],
        )
        .unwrap();
        let path = directory.join(format!("baseten.{suffix}"));
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(file, &schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        path
    }

    /// Rows in the allocation fixture: enough that a per-row cost is visible
    /// above the loader's fixed per-file overhead.
    const WIRE_TEST_ROWS: usize = 40;

    /// Pinned allocation ceiling for one `load` of [`WIRE_TEST_ROWS`] rows.
    ///
    /// Measured on a Linux development host (rustc 1.99.1): 1069 allocations with the
    /// per-row wire omitted, 1229 with it. The bound sits between the two with
    /// roughly equal headroom on each side, so it detects per-row wire
    /// serialization without pinning an exact count.
    const WIRE_ALLOCATION_CEILING: u64 = 1150;

    /// Arrow IPC fixture with the widest per-row shape the loader accepts: a
    /// ~1.5 KB literal prompt and 32 KV hash ids per row, matching the shape
    /// the load-speed calibration replays.
    fn write_wire_allocation_fixture(directory: &Path) -> std::path::PathBuf {
        let prompts = (0..WIRE_TEST_ROWS)
            .map(|index| {
                let mut prompt = format!("row {index}: ");
                while prompt.len() < 1_500 {
                    prompt.push_str("summarize the customer transcript ");
                }
                prompt
            })
            .collect::<Vec<_>>();
        let hashes = (0..WIRE_TEST_ROWS)
            .map(|index| {
                (0..32_i64)
                    .map(|slot| (index as i64) * 37 + slot * 11)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new(vec![
            Field::new(COL_TIME, DataType::Int64, false),
            Field::new("prompt", DataType::Utf8, false),
            Field::new("input_tokens", DataType::Int64, false),
            Field::new("output_tokens", DataType::Int64, false),
            Field::new(DEFAULT_BASETEN_SESSION_COLUMN, DataType::Utf8, false),
            Field::new(
                "total_hashes",
                DataType::new_list(DataType::Int64, true),
                true,
            ),
            Field::new("block_size", DataType::Int64, true),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values(0_i64..WIRE_TEST_ROWS as i64)),
            Arc::new(StringArray::from_iter_values(
                prompts.iter().map(String::as_str),
            )),
            Arc::new(Int64Array::from_iter_values(std::iter::repeat_n(
                320_i64,
                WIRE_TEST_ROWS,
            ))),
            Arc::new(Int64Array::from_iter_values(std::iter::repeat_n(
                40_i64,
                WIRE_TEST_ROWS,
            ))),
            Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                "session",
                WIRE_TEST_ROWS,
            ))),
            Arc::new(ListArray::from_iter_primitive::<
                arrow::datatypes::Int64Type,
                _,
                _,
            >(
                hashes.iter().map(|row| Some(row.iter().copied().map(Some))),
            )),
            Arc::new(Int64Array::from_iter_values(std::iter::repeat_n(
                16_i64,
                WIRE_TEST_ROWS,
            ))),
        ];
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        let path = directory.join("baseten-wire.arrow");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(file, &schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        path
    }

    fn write_session_policy_fixture(directory: &Path) -> std::path::PathBuf {
        let schema = Arc::new(Schema::new(vec![
            Field::new(COL_TIME, DataType::Int64, false),
            Field::new("prompt", DataType::Utf8, false),
            Field::new("input_tokens", DataType::Int64, false),
            Field::new("output_tokens", DataType::Int64, false),
            Field::new(DEFAULT_BASETEN_SESSION_COLUMN, DataType::Utf8, false),
            Field::new(COL_POOR_MAN_SESSION, DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0_i64..6)),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e", "f"])),
                Arc::new(Int64Array::from_iter_values(std::iter::repeat_n(1, 6))),
                Arc::new(Int64Array::from_iter_values(std::iter::repeat_n(1, 6))),
                Arc::new(StringArray::from(vec!["p1", "p1", "p2", "p2", "p3", "p4"])),
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n("one", 6))),
            ],
        )
        .unwrap();
        let path = directory.join("session-policy.arrow");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(file, &schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        path
    }

    fn write_wide_late_invalid_fixture(directory: &Path) -> std::path::PathBuf {
        let schema = Arc::new(Schema::new(vec![
            Field::new(COL_TIME, DataType::Int64, false),
            Field::new("prompt", DataType::Utf8, false),
            Field::new("input_tokens", DataType::Int64, false),
            Field::new("output_tokens", DataType::Int64, false),
            Field::new(DEFAULT_BASETEN_SESSION_COLUMN, DataType::Utf8, false),
            Field::new("unused_blob", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0_i64..131)),
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    "prompt", 131,
                ))),
                Arc::new(Int64Array::from_iter_values(
                    (0..131).map(|index| if index == 130 { -1 } else { 1 }),
                )),
                Arc::new(Int64Array::from_iter_values(std::iter::repeat_n(1, 131))),
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    "session", 131,
                ))),
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    "unused-wide-value",
                    131,
                ))),
            ],
        )
        .unwrap();
        let path = directory.join("wide-late-invalid.arrow");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(file, &schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        path
    }

    /// A first-row `total_hashes` list carrying a null element (`[1, null, 2]`).
    ///
    /// The oracle declares `total_hashes: list[NonNegativeInt]` and validates
    /// the first ten retained rows, so a first-row fixture is the unambiguous
    /// rejection case. Written as Arrow IPC or Parquet from one batch so both
    /// columnar paths are covered by the same shape.
    fn write_nullable_hash_fixture(directory: &Path, arrow_ipc: bool) -> std::path::PathBuf {
        use arrow::array::ListArray;
        use arrow::datatypes::Int64Type;
        use parquet::arrow::ArrowWriter;

        let schema = Arc::new(Schema::new(vec![
            Field::new(COL_TIME, DataType::Int64, false),
            Field::new("prompt", DataType::Utf8, false),
            Field::new("input_tokens", DataType::Int64, false),
            Field::new("output_tokens", DataType::Int64, false),
            Field::new(DEFAULT_BASETEN_SESSION_COLUMN, DataType::Utf8, false),
            Field::new(
                "total_hashes",
                DataType::new_list(DataType::Int64, true),
                true,
            ),
        ]));
        // Row 1 is the malformed list; row 2 is well formed so the fixture is
        // not rejected merely for being a single row.
        let hashes = vec![
            Some(vec![Some(1_i64), None, Some(2)]),
            Some(vec![Some(3_i64), Some(4)]),
        ];
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0_i64..2)),
                Arc::new(StringArray::from_iter_values(["first", "second"])),
                Arc::new(Int64Array::from_iter_values([4_i64, 5])),
                Arc::new(Int64Array::from_iter_values([2_i64, 3])),
                Arc::new(StringArray::from_iter_values(["session-a", "session-a"])),
                Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
                    hashes
                        .into_iter()
                        .map(|row| row.map(|values| values.into_iter())),
                )),
            ],
        )
        .unwrap();
        let path = directory.join(if arrow_ipc {
            "nullable-hash.arrow"
        } else {
            "nullable-hash.parquet"
        });
        let file = std::fs::File::create(&path).unwrap();
        if arrow_ipc {
            let mut writer = FileWriter::try_new(file, &schema).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        } else {
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        path
    }

    async fn build(
        path: std::path::PathBuf,
        options: Map<String, Value>,
    ) -> crate::dataset::Dataset {
        build_with_loader(Arc::new(BasetenTraceDatasetLoader), path, options).await
    }

    async fn build_with_loader(
        loader: Arc<dyn DatasetLoader>,
        path: std::path::PathBuf,
        options: Map<String, Value>,
    ) -> crate::dataset::Dataset {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader,
                Arc::new(BasetenTraceComposer),
            ))
            .unwrap();
        let mut load = LoadConfig::new(DatasetSource::Path(path));
        load.options = options.clone();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose.format_options = options;
        registry
            .build_dataset(
                Some("baseten_trace"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap()
    }

    /// Structural selection must reach the same loader guard as the explicit
    /// config validator, including both collision families and their opt-outs.
    #[tokio::test]
    async fn auto_detected_parquet_rejects_colliding_endpoint_extras() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 1_000,
                prompt: "hello",
                input_tokens: 4,
                output_tokens: 3,
                provided_session_id: "session",
                duration_e2e_ms: 10,
                duration_ttft_ms: Some(2),
                cached_tokens_reference: None,
            }],
        );
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(BasetenTraceDatasetLoader),
                Arc::new(BasetenTraceComposer),
            ))
            .unwrap();
        let mut load = LoadConfig::new(DatasetSource::Path(path));
        load.endpoint_extra = ["min_tokens", "hash_ids", "block_size", "max_tokens"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        let error = registry
            .build_dataset_with_format(None, &load, &compose, &TiktokenTokenizer::builtin())
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("--extra-inputs min_tokens is overwritten per-turn")
                && error.contains("--no-force-min-tokens")
                && error.contains("; --extra-inputs hash_ids")
                && error.contains("; --extra-inputs block_size")
                && error.contains("--omit-kv-hints"),
            "{error}"
        );

        load.options.insert("force_min_tokens".into(), json!(false));
        load.options.insert("omit_kv_hints".into(), json!(true));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose.format_options = load.options.clone();
        let (dataset, format) = registry
            .build_dataset_with_format(None, &load, &compose, &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        assert_eq!(format, "baseten_trace");
        assert_eq!(dataset.conversations().len(), 1);
        // `max_tokens` remains unguarded, as in the oracle, but the disabled
        // injections leave no composer-owned extras on this control.
        assert!(dataset.conversations()[0].turns[0].extra_body.is_none());
    }

    /// Encode a row for the composer's generic `Value` fallback.
    ///
    /// The equivalence test compares this independent serialization with
    /// the typed loader path.
    fn encode_row(row: BasetenRow) -> Value {
        let mut object = Map::with_capacity(12);
        object.insert("prompt".to_string(), Value::String(row.prompt));
        object.insert("input_tokens".to_string(), Value::from(row.input_tokens));
        object.insert("output_tokens".to_string(), Value::from(row.output_tokens));
        object.insert(
            "total_hashes".to_string(),
            Value::Array(row.total_hashes.into_iter().map(Value::from).collect()),
        );
        object.insert(
            "provided_session_id".to_string(),
            Value::from(row.provided_session_id),
        );
        object.insert(
            "poor_man_session_id".to_string(),
            Value::from(row.poor_man_session_id),
        );
        object.insert(
            "duration_e2e_ms".to_string(),
            Value::from(row.duration_e2e_ms),
        );
        object.insert(
            "duration_ttft_ms".to_string(),
            Value::from(row.duration_ttft_ms),
        );
        object.insert(
            "cached_tokens_reference".to_string(),
            Value::from(row.cached_tokens_reference),
        );
        object.insert("block_size".to_string(), Value::from(row.block_size));
        object.insert("timestamp".to_string(), Value::from(row.timestamp));
        object.insert("output_length".to_string(), Value::from(row.output_length));
        Value::Object(object)
    }

    /// Reference loader for the composer's generic `Value` encoding.
    ///
    /// It registers under the format's own name so explicit format lookup
    /// selects it; only the row-handoff representation differs.
    struct ValuePathLoader;

    #[async_trait]
    impl DatasetLoader for ValuePathLoader {
        fn name(&self) -> &str {
            "baseten_trace"
        }

        fn can_load(&self, _probe: &DatasetProbe) -> bool {
            false
        }

        async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
            let rows = BasetenTraceDatasetLoader.load(config).await?;
            Ok(rows
                .into_iter()
                .map(|row| {
                    let RawRow {
                        typed,
                        group_key,
                        origin,
                        ..
                    } = row;
                    let Some(TypedRowPayload::Baseten(row)) = typed else {
                        panic!("the paired loader must hand a typed row");
                    };
                    RawRow {
                        source_scope: None,
                        value: encode_row(*row),
                        wire: None,
                        session_id: None,
                        group_key,
                        typed: None,
                        origin,
                    }
                })
                .collect())
        }

        fn preferred_sampling_strategy(&self) -> &str {
            "sequential"
        }

        fn reads_parquet(&self) -> bool {
            true
        }
    }

    /// The loader does not build a per-row `Value` tree for a typed row.
    /// The first retained row must carry the typed handoff without a tree.
    #[tokio::test]
    async fn load_leaves_no_per_row_value_tree() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 1_000,
                prompt: "first",
                input_tokens: 4,
                output_tokens: 2,
                provided_session_id: "session-a",
                duration_e2e_ms: 30,
                duration_ttft_ms: Some(10),
                cached_tokens_reference: None,
            }],
        );
        let rows = BasetenTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].value,
            Value::Null,
            "the loader must not build a per-row Value tree it already typed"
        );
    }

    /// Rows from the paired loader carry the typed channel and no `Value`
    /// tree. Both assertions are required to prove the handoff representation.
    #[tokio::test]
    async fn load_hands_the_typed_row_and_leaves_no_value_tree() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 1_000,
                    prompt: "first",
                    input_tokens: 4,
                    output_tokens: 2,
                    provided_session_id: "session-a",
                    duration_e2e_ms: 30,
                    duration_ttft_ms: Some(10),
                    cached_tokens_reference: None,
                },
                FixtureRow {
                    timestamp_start_unix_ms: 2_000,
                    prompt: "second",
                    input_tokens: 5,
                    output_tokens: 3,
                    provided_session_id: "session-b",
                    duration_e2e_ms: 40,
                    duration_ttft_ms: None,
                    cached_tokens_reference: Some(1),
                },
            ],
        );
        let rows = BasetenTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 2);
        for row in &rows {
            assert!(
                matches!(row.typed, Some(TypedRowPayload::Baseten(_))),
                "the loader must hand its typed row to the paired composer"
            );
            assert_eq!(
                row.value,
                Value::Null,
                "the loader must not build a per-row Value tree it already typed"
            );
        }
    }

    /// The typed handoff and generic `Value` round trip compose identical data.
    /// Both loaders receive the same fixture and seed; every conversation,
    /// turn, handle, timestamp and derived delay must match.
    #[tokio::test]
    async fn typed_handoff_composes_the_same_dataset_as_the_value_round_trip() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 1_000,
                    prompt: "first prompt",
                    input_tokens: 4,
                    output_tokens: 2,
                    provided_session_id: "session-a",
                    duration_e2e_ms: 30,
                    duration_ttft_ms: Some(10),
                    cached_tokens_reference: None,
                },
                FixtureRow {
                    timestamp_start_unix_ms: 1_500,
                    prompt: "second prompt",
                    input_tokens: 5,
                    output_tokens: 3,
                    provided_session_id: "session-a",
                    duration_e2e_ms: 40,
                    duration_ttft_ms: None,
                    cached_tokens_reference: Some(1),
                },
                FixtureRow {
                    timestamp_start_unix_ms: 2_000,
                    prompt: "third prompt",
                    input_tokens: 6,
                    output_tokens: 4,
                    provided_session_id: "session-b",
                    duration_e2e_ms: 50,
                    duration_ttft_ms: Some(20),
                    cached_tokens_reference: Some(2),
                },
            ],
        );
        let typed = build(path.clone(), Map::new()).await;
        let value_path = build_with_loader(Arc::new(ValuePathLoader), path, Map::new()).await;
        assert_eq!(
            typed.conversations(),
            value_path.conversations(),
            "the typed handoff must compose the same conversations as the Value round trip"
        );
    }

    #[test]
    fn can_load_requires_parquet_extension_and_required_columns() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 0,
                prompt: "hi",
                input_tokens: 1,
                output_tokens: 1,
                provided_session_id: "s",
                duration_e2e_ms: 0,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            }],
        );
        assert!(BasetenTraceDatasetLoader.can_load(&DatasetProbe {
            value: None,
            path: Some(path.clone()),
        }));

        let not_parquet = directory.path().join("baseten.jsonl");
        std::fs::write(&not_parquet, "{}\n").unwrap();
        assert!(!BasetenTraceDatasetLoader.can_load(&DatasetProbe {
            value: None,
            path: Some(not_parquet),
        }));
    }

    #[test]
    fn columnar_first_timestamp_present_reads_parquet_and_arrow_ipc() {
        let directory = tempfile::tempdir().unwrap();
        let rows = [FixtureRow {
            timestamp_start_unix_ms: 1_000,
            prompt: "first",
            input_tokens: 4,
            output_tokens: 3,
            provided_session_id: "s",
            duration_e2e_ms: 0,
            duration_ttft_ms: None,
            cached_tokens_reference: None,
        }];
        let parquet = write_fixture(directory.path(), &rows);
        assert_eq!(columnar_first_timestamp_present(&parquet), Some(true));
        for suffix in ["arrow", "ipc"] {
            let path = write_arrow_fixture(directory.path(), suffix, &rows);
            assert_eq!(
                columnar_first_timestamp_present(&path),
                Some(true),
                "{suffix} time column"
            );
        }
        // A non-columnar path has no schema to inspect.
        let jsonl = directory.path().join("trace.jsonl");
        std::fs::write(&jsonl, "{}\n").unwrap();
        assert_eq!(columnar_first_timestamp_present(&jsonl), None);
    }

    /// A prepared batch must store each prompt's own token count.
    ///
    /// The fixture's combined prompt bytes cross the tokenizer's amortize bound,
    /// so the composer counts the whole corpus as one batch instead of encoding
    /// row by row. A batch that dropped, duplicated, or shifted a count still
    /// builds a dataset, so this reads every turn's stored count back and
    /// compares it with the tokenizer's own count for that turn's text. The
    /// prompts differ in length, so a shifted count cannot pass by coincidence.
    #[tokio::test]
    async fn prepared_batch_stores_each_prompts_own_token_count() {
        let directory = tempfile::tempdir().unwrap();
        let filler = "alpha beta gamma delta epsilon zeta eta theta ".repeat(3_000);
        // `FixtureRow` borrows its prompt; the fixture outlives the test process.
        let prompts: Vec<&'static str> = (1..=4)
            .map(|index| {
                Box::leak(format!("{filler}{}", "word ".repeat(index * 7)).into_boxed_str())
                    as &'static str
            })
            .collect();
        let rows: Vec<FixtureRow> = prompts
            .iter()
            .enumerate()
            .map(|(index, prompt)| FixtureRow {
                timestamp_start_unix_ms: index as i64,
                prompt,
                input_tokens: 1,
                output_tokens: 1,
                provided_session_id: "s",
                duration_e2e_ms: 0,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            })
            .collect();
        assert!(
            rows.iter().map(|row| row.prompt.len()).sum::<usize>() >= 512 * 1024,
            "the fixture must cross the tokenizer's amortize bound"
        );
        let dataset = build(write_fixture(directory.path(), &rows), Map::new()).await;
        let store = dataset.segments().clone();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut stored = Vec::new();
        for conversation in dataset.conversations() {
            for turn in &conversation.turns {
                let handle = turn.content[0].handles[0];
                let ContentMetadata::Text { token_count, .. } =
                    store.required_node(handle).unwrap().metadata
                else {
                    panic!("composed baseten content must be a Text node");
                };
                let text =
                    std::str::from_utf8(store.bytes(store.view(handle).unwrap()).unwrap()).unwrap();
                assert_eq!(
                    u64::from(token_count),
                    tokenizer.encode(text).unwrap().len() as u64,
                    "turn {} stored another prompt's count",
                    stored.len()
                );
                stored.push(u64::from(token_count));
            }
        }
        assert_eq!(stored.len(), prompts.len());
        let mut distinct = stored.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), prompts.len());
    }

    #[tokio::test]
    async fn arrow_ipc_detection_and_composition_match_parquet() {
        let directory = tempfile::tempdir().unwrap();
        let rows = [
            FixtureRow {
                timestamp_start_unix_ms: 1_000,
                prompt: "first",
                input_tokens: 4,
                output_tokens: 3,
                provided_session_id: "shared",
                duration_e2e_ms: 10,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            },
            FixtureRow {
                timestamp_start_unix_ms: 1_250,
                prompt: "second",
                input_tokens: 5,
                output_tokens: 2,
                provided_session_id: "shared",
                duration_e2e_ms: 20,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            },
        ];
        let parquet = write_fixture(directory.path(), &rows);
        let arrow = write_arrow_fixture(directory.path(), "arrow", &rows);
        let ipc = write_arrow_fixture(directory.path(), "ipc", &rows);
        for path in [&arrow, &ipc] {
            assert!(BasetenTraceDatasetLoader.can_load(&DatasetProbe {
                value: None,
                path: Some(path.clone()),
            }));
        }

        let parquet_dataset = build(parquet, Map::new()).await;
        let direct_rows = BasetenTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(arrow.clone())))
            .await
            .unwrap();
        assert_eq!(
            direct_rows
                .iter()
                .map(|row| &row.origin)
                .collect::<Vec<_>>(),
            vec![
                &RowOrigin::FileLine {
                    path: std::sync::Arc::from(arrow.as_path()),
                    line: 1,
                },
                &RowOrigin::FileLine {
                    path: std::sync::Arc::from(arrow.as_path()),
                    line: 2,
                },
            ]
        );
        let arrow_dataset = build(arrow, Map::new()).await;
        let ipc_dataset = build(ipc, Map::new()).await;
        assert_eq!(parquet_dataset.conversations().len(), 1);
        assert_eq!(arrow_dataset.conversations().len(), 1);
        assert_eq!(ipc_dataset.conversations().len(), 1);
        let parquet_turns = &parquet_dataset.conversations()[0].turns;
        let arrow_turns = &arrow_dataset.conversations()[0].turns;
        let ipc_turns = &ipc_dataset.conversations()[0].turns;
        assert_eq!(arrow_turns.len(), parquet_turns.len());
        assert_eq!(ipc_turns.len(), parquet_turns.len());
        for ((arrow_turn, ipc_turn), parquet_turn) in
            arrow_turns.iter().zip(ipc_turns).zip(parquet_turns)
        {
            for columnar_turn in [arrow_turn, ipc_turn] {
                assert_eq!(columnar_turn.timestamp_ms, parquet_turn.timestamp_ms);
                assert_eq!(columnar_turn.input_tokens, parquet_turn.input_tokens);
                assert_eq!(columnar_turn.max_tokens, parquet_turn.max_tokens);
            }
        }
    }

    /// Oracle `_reject_extra_input_collisions`: the guard fires at load, so a
    /// content-auto-detected Parquet trace (no explicit format) is refused too.
    #[tokio::test]
    async fn colliding_endpoint_extra_is_refused_for_an_auto_detected_trace() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 1_000,
                prompt: "first",
                input_tokens: 4,
                output_tokens: 3,
                provided_session_id: "shared",
                duration_e2e_ms: 10,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            }],
        );
        let attempt = |extra: Value, options: Map<String, Value>, format: Option<&'static str>| {
            let path = path.clone();
            async move {
                let mut registry = LoaderRegistry::new();
                registry
                    .register(DatasetFormatRegistration::new(
                        Arc::new(BasetenTraceDatasetLoader),
                        Arc::new(BasetenTraceComposer),
                    ))
                    .unwrap();
                let mut load = LoadConfig::new(DatasetSource::Path(path));
                load.options = options.clone();
                load.endpoint_extra = extra.as_object().unwrap().keys().cloned().collect();
                let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
                compose.format_options = options;
                registry
                    .build_dataset(format, &load, &compose, &TiktokenTokenizer::builtin())
                    .await
            }
        };
        for format in [None, Some("baseten_trace")] {
            let error = attempt(json!({"min_tokens": 5}), Map::new(), format)
                .await
                .map(|_| ())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(
                    "--extra-inputs min_tokens is overwritten per-turn by the baseten_trace \
                     loader; pass --no-force-min-tokens to send your value instead"
                ),
                "{format:?}: {error}"
            );
            let error = attempt(
                json!({"hash_ids": [1], "block_size": 16}),
                Map::new(),
                format,
            )
            .await
            .map(|_| ())
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("hash_ids is overwritten")
                    && error.contains("; --extra-inputs block_size")
                    && error.contains("--omit-kv-hints"),
                "{format:?}: {error}"
            );
            attempt(
                json!({"min_tokens": 5}),
                Map::from_iter([("force_min_tokens".to_owned(), Value::Bool(false))]),
                format,
            )
            .await
            .expect("the opt-out lets the user's min_tokens through");
            attempt(json!({"max_tokens": 5}), Map::new(), format)
                .await
                .expect("max_tokens is not guarded");
        }
    }

    /// Counts allocations across one `load` of the widest realistic fixture.
    ///
    /// The loader's intermediate row is consumed as a `Value` by the paired
    /// composer, so the per-row JSON `wire` it once serialized -- the 12-entry
    /// map including prompt text and the whole `total_hashes` array -- was
    /// discarded unread. Allocation counts, not elapsed time, so the bound is a
    /// deterministic integer.
    #[tokio::test]
    async fn load_does_not_serialize_a_per_row_wire() {
        let directory = tempfile::tempdir().unwrap();
        let config = LoadConfig::new(DatasetSource::Path(write_wire_allocation_fixture(
            directory.path(),
        )));

        // Warm the page cache and the columnar reader's scratch buffers so the
        // measured pass reflects steady-state row work.
        let warm = BasetenTraceDatasetLoader.load(&config).await.unwrap();
        assert_eq!(warm.len(), WIRE_TEST_ROWS);
        drop(warm);

        let probe = AllocationProbe::start();
        let rows = BasetenTraceDatasetLoader.load(&config).await.unwrap();
        let sample = probe.finish();

        assert_eq!(rows.len(), WIRE_TEST_ROWS);
        assert!(
            rows.iter().all(|row| row.wire.is_none()),
            "baseten_trace must not retain an intermediate wire"
        );
        assert!(
            sample.allocation_count <= WIRE_ALLOCATION_CEILING,
            "loading {WIRE_TEST_ROWS} baseten rows allocated {} times; \
             the discarded per-row wire serialization is back",
            sample.allocation_count
        );
    }

    #[tokio::test]
    async fn configured_default_session_column_controls_grouping() {
        let directory = tempfile::tempdir().unwrap();
        let dataset = build(write_session_policy_fixture(directory.path()), Map::new()).await;
        let mut turn_counts = dataset
            .conversations()
            .iter()
            .map(|conversation| conversation.turns.len())
            .collect::<Vec<_>>();
        turn_counts.sort_unstable();
        assert_eq!(turn_counts, vec![1, 1, 2, 2]);
    }

    #[tokio::test]
    async fn projected_batches_skip_unused_columns_and_validate_late_rows() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_wide_late_invalid_fixture(directory.path());
        let _ = take_columnar_scans();
        let error = BasetenTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&path.display().to_string()));
        assert!(message.contains("row 131"));
        assert!(message.contains("column input_tokens"));
        let scans = take_columnar_scans();
        assert!(!scans.is_empty());
        assert!(scans.iter().all(|(columns, rows)| {
            *rows <= PARQUET_BATCH_SIZE && !columns.iter().any(|column| column == "unused_blob")
        }));
    }

    /// A null `total_hashes` member is rejected rather than silently dropped.
    ///
    /// The reference `list[NonNegativeInt]` contract has no null member.
    /// Filtering `[1, null, 2]` into `[1, 2]` would rewrite the outgoing
    /// `hash_ids` KV-cache hint.
    #[tokio::test]
    async fn nullable_hash_list_elements_are_rejected_not_dropped() {
        for arrow_ipc in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let path = write_nullable_hash_fixture(directory.path(), arrow_ipc);
            let error = BasetenTraceDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
                .await
                .unwrap_err();
            let message = error.to_string();
            assert!(message.contains(&path.display().to_string()), "{message}");
            assert!(message.contains("row 1"), "{message}");
            assert!(message.contains("column total_hashes"), "{message}");
            assert!(message.contains("list element is null"), "{message}");
        }
    }

    /// The offset window still filters at the baseten loader, but an empty
    /// result stays an empty load: the oracle's baseten loader overrides
    /// `load_dataset` and
    /// never raises the everything-filtered message (matching the oracle's
    /// actual raise set).
    #[tokio::test]
    async fn empty_offset_window_filters_without_the_everything_filtered_raise() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 1_000,
                    prompt: "a",
                    input_tokens: 4,
                    output_tokens: 2,
                    provided_session_id: "s1",
                    duration_e2e_ms: 5,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
                FixtureRow {
                    timestamp_start_unix_ms: 1_500,
                    prompt: "b",
                    input_tokens: 6,
                    output_tokens: 3,
                    provided_session_id: "s2",
                    duration_e2e_ms: 7,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
            ],
        );
        let mut load = LoadConfig::new(DatasetSource::Path(path.clone()));
        // Timestamps zero-align to the earliest row (0 and 500 ms here), so a
        // start offset past the span excludes both.
        load.start_offset_ms = Some(60_000.0);
        let rows = BasetenTraceDatasetLoader.load(&load).await.unwrap();
        assert!(
            rows.is_empty(),
            "the window excludes both rows without raising: {rows:?}"
        );
    }

    #[tokio::test]
    async fn open_loop_replay_keeps_absolute_timestamps_and_injects_kv_hints() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 1_000,
                    prompt: "first",
                    input_tokens: 10,
                    output_tokens: 5,
                    provided_session_id: "s1",
                    duration_e2e_ms: 200,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
                FixtureRow {
                    timestamp_start_unix_ms: 3_000,
                    prompt: "second",
                    input_tokens: 8,
                    output_tokens: 0, // canceled request: output_tokens=0 floors to 1.
                    provided_session_id: "s2",
                    duration_e2e_ms: 100,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
            ],
        );
        let dataset = build(path, Map::new()).await;
        assert_eq!(dataset.conversations().len(), 2);
        // Ordered by first-event timestamp: s1 (1000) before s2 (3000).
        let first = &dataset.conversations()[0];
        assert_eq!(first.turns[0].timestamp_ms, Some(0.0)); // normalized: 1000 - min(1000).
        assert_eq!(first.turns[0].max_tokens, Some(5));
        let second = &dataset.conversations()[1];
        assert_eq!(second.turns[0].timestamp_ms, Some(2000.0));
        assert_eq!(second.turns[0].max_tokens, Some(1)); // floored from 0.

        let store = dataset.segments();
        let node = store.node(first.turns[0].extra_body.unwrap()).unwrap();
        assert!(matches!(node.metadata, ContentMetadata::Raw));
        let wire = store.bytes(node.bytes.unwrap()).unwrap();
        let body: Value = serde_json::from_slice(wire).unwrap();
        assert_eq!(body["min_tokens"], json!(5));
    }

    #[tokio::test]
    async fn max_output_tokens_cap_applies_to_both_max_tokens_and_min_tokens() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::max_output_tokens_cap_applies_to_both_max_tokens_and_min_tokens"
            ),
            &[],
        ) {
            return;
        }
        // min_tokens must never exceed max_tokens: Python caps output_length
        // (max_osl) BEFORE building the request body, so the injected
        // min_tokens reflects the capped value, not the raw recorded one.
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 0,
                prompt: "hi",
                input_tokens: 3,
                output_tokens: 100,
                provided_session_id: "s1",
                duration_e2e_ms: 0,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            }],
        );
        for (cap, expected) in [(Some(10), 10), (Some(100), 100), (None, 100)] {
            let load = LoadConfig::new(DatasetSource::Path(path.clone()));
            let rows = BasetenTraceDatasetLoader.load(&load).await.unwrap();
            let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
            compose.max_output_tokens = cap;
            let mut store = LayeredSegmentBuilder::new();
            let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
            let mut session_ids = SessionIdGenerator::new("session");
            let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                BasetenTraceComposer.compose(
                    rows,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                    &mut store,
                    &mut programs,
                    &mut session_ids,
                )
            });
            let conversations = result.unwrap();
            let turn = &conversations[0].turns[0];
            assert_eq!(turn.max_tokens, Some(expected));
            let node = store.node(turn.extra_body.unwrap()).unwrap();
            assert!(matches!(node.metadata, ContentMetadata::Raw));
            let wire = store.bytes(node.bytes.unwrap()).unwrap();
            let body: Value = serde_json::from_slice(wire).unwrap();
            assert_eq!(body["min_tokens"], json!(expected));
            let reports: Vec<_> = logs
                .lines()
                .filter(|line| line.contains("traces exceeded max_osl"))
                .map(|line| {
                    line.split_once("INFO ")
                        .expect("cap summary is INFO")
                        .1
                        .trim()
                })
                .collect();
            if cap == Some(10) {
                assert_eq!(
                    reports,
                    ["1 traces exceeded max_osl of 10 and were capped to 10"]
                );
            } else {
                assert!(
                    reports.is_empty(),
                    "no changed row means no summary: {logs}"
                );
            }
        }
    }

    #[tokio::test]
    async fn omit_kv_hints_and_no_force_min_tokens_disable_injection() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 0,
                prompt: "hi",
                input_tokens: 3,
                output_tokens: 4,
                provided_session_id: "s1",
                duration_e2e_ms: 0,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            }],
        );
        let mut options = Map::new();
        options.insert("omit_kv_hints".into(), json!(true));
        options.insert("force_min_tokens".into(), json!(false));
        let dataset = build(path, options).await;
        assert!(dataset.conversations()[0].turns[0].extra_body.is_none());
    }

    #[tokio::test]
    async fn recorded_outcomes_survive_when_request_hints_are_disabled() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 0,
                prompt: "hi",
                input_tokens: 128,
                output_tokens: 4,
                provided_session_id: "s1",
                duration_e2e_ms: 800,
                duration_ttft_ms: Some(120),
                cached_tokens_reference: Some(64),
            }],
        );
        let mut options = Map::new();
        options.insert("omit_kv_hints".into(), json!(true));
        options.insert("force_min_tokens".into(), json!(false));

        let dataset = build(path, options).await;
        let turn = &dataset.conversations()[0].turns[0];
        let outcome = turn.recorded_outcome.as_ref().unwrap();
        assert_eq!(outcome.duration_e2e_ms, Some(800.0));
        assert_eq!(outcome.duration_ttft_ms, Some(120.0));
        assert_eq!(outcome.cached_tokens_reference, Some(64));
        assert!(turn.extra_body.is_none());
    }

    #[tokio::test]
    async fn recorded_outcomes_survive_closed_loop_replay() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 0,
                    prompt: "turn one",
                    input_tokens: 128,
                    output_tokens: 5,
                    provided_session_id: "shared",
                    duration_e2e_ms: 200,
                    duration_ttft_ms: Some(40),
                    cached_tokens_reference: Some(0),
                },
                FixtureRow {
                    timestamp_start_unix_ms: 1_000,
                    prompt: "turn two",
                    input_tokens: 192,
                    output_tokens: 5,
                    provided_session_id: "shared",
                    duration_e2e_ms: 100,
                    duration_ttft_ms: Some(30),
                    cached_tokens_reference: Some(128),
                },
            ],
        );
        let mut options = Map::new();
        options.insert("open_loop_replay".into(), json!(false));

        let dataset = build(path, options).await;
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns[1].delay_ms, Some(800.0));
        let first = turns[0].recorded_outcome.as_ref().unwrap();
        assert_eq!(first.duration_ttft_ms, Some(40.0));
        assert_eq!(first.cached_tokens_reference, Some(0));
        let second = turns[1].recorded_outcome.as_ref().unwrap();
        assert_eq!(second.duration_ttft_ms, Some(30.0));
        assert_eq!(second.cached_tokens_reference, Some(128));
    }

    #[tokio::test]
    async fn missing_ttft_and_cached_outcomes_remain_absent() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 0,
                prompt: "hi",
                input_tokens: 1,
                output_tokens: 1,
                provided_session_id: "s",
                duration_e2e_ms: 0,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            }],
        );

        let dataset = build(path, Map::new()).await;
        let outcome = dataset.conversations()[0].turns[0]
            .recorded_outcome
            .as_ref()
            .unwrap();
        assert_eq!(outcome.duration_e2e_ms, Some(0.0));
        assert_eq!(outcome.duration_ttft_ms, None);
        assert_eq!(outcome.cached_tokens_reference, None);
    }

    #[tokio::test]
    async fn same_session_rows_group_into_one_multiturn_conversation() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 0,
                    prompt: "turn one",
                    input_tokens: 5,
                    output_tokens: 5,
                    provided_session_id: "shared",
                    duration_e2e_ms: 50,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
                FixtureRow {
                    timestamp_start_unix_ms: 500,
                    prompt: "turn two",
                    input_tokens: 5,
                    output_tokens: 5,
                    provided_session_id: "shared",
                    duration_e2e_ms: 50,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
            ],
        );
        let dataset = build(path, Map::new()).await;
        assert_eq!(dataset.conversations().len(), 1);
        assert_eq!(dataset.conversations()[0].turns.len(), 2);
        assert_eq!(
            dataset.conversations()[0].context_mode,
            Some(ConversationContextMode::MessageArrayWithResponses)
        );
    }

    #[tokio::test]
    async fn closed_loop_replay_converts_gap_into_delay_minus_prior_service_time() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 0,
                    prompt: "turn one",
                    input_tokens: 5,
                    output_tokens: 5,
                    provided_session_id: "shared",
                    duration_e2e_ms: 200,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
                FixtureRow {
                    timestamp_start_unix_ms: 1_000,
                    prompt: "turn two",
                    input_tokens: 5,
                    output_tokens: 5,
                    provided_session_id: "shared",
                    duration_e2e_ms: 100,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
            ],
        );
        let mut options = Map::new();
        options.insert("open_loop_replay".into(), json!(false));
        let dataset = build(path, options).await;
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns[0].timestamp_ms, Some(0.0));
        assert_eq!(turns[0].delay_ms, None);
        // gap=1000, prior turn's recorded service time=200 -> delay=800.
        assert_eq!(turns[1].timestamp_ms, None);
        assert_eq!(turns[1].delay_ms, Some(800.0));
    }

    #[tokio::test]
    async fn open_loop_strict_explodes_sessions_into_independent_conversations() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 0,
                    prompt: "turn one",
                    input_tokens: 5,
                    output_tokens: 5,
                    provided_session_id: "shared",
                    duration_e2e_ms: 50,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
                FixtureRow {
                    timestamp_start_unix_ms: 500,
                    prompt: "turn two",
                    input_tokens: 5,
                    output_tokens: 5,
                    provided_session_id: "shared",
                    duration_e2e_ms: 50,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
            ],
        );
        let mut options = Map::new();
        options.insert("open_loop_strict".into(), json!(true));
        let dataset = build(path, options).await;
        assert_eq!(dataset.conversations().len(), 2);
        for conversation in dataset.conversations() {
            assert_eq!(conversation.turns.len(), 1);
        }
    }

    #[test]
    fn reflow_idle_gaps_caps_large_gaps_and_preserves_order_and_ties() {
        // Ports the Python docstring example semantics: a >cap gap shortens to
        // the cap; ties keep input order (stable); no cap is the identity.
        let timestamps = [0.0, 100_000.0, 100_500.0];
        let reflowed = reflow_idle_gaps(&timestamps, Some(1_000.0));
        assert_eq!(reflowed, vec![0.0, 1_000.0, 1_500.0]);
        assert_eq!(reflow_idle_gaps(&timestamps, None), timestamps.to_vec());
    }

    #[test]
    fn choose_session_key_prefers_the_stronger_repeated_signal() {
        let rows = |provided: &[Option<&str>], poor_man: &[Option<&str>]| -> Vec<BasetenRow> {
            provided
                .iter()
                .zip(poor_man)
                .map(|(p, m)| BasetenRow {
                    prompt: String::new(),
                    input_tokens: 0,
                    output_tokens: 0,
                    total_hashes: Vec::new(),
                    provided_session_id: p.map(str::to_string),
                    poor_man_session_id: m.map(str::to_string),
                    duration_e2e_ms: None,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                    block_size: None,
                    timestamp: None,
                    delay: None,
                    output_length: 1,
                })
                .collect()
        };
        // provided has one repeated pair, poor_man has none -> provided wins.
        let strong_provided = rows(&[Some("a"), Some("a"), Some("b")], &[None, None, None]);
        assert_eq!(
            choose_session_key(&strong_provided),
            Some(SessionKey::Provided)
        );

        // Neither column repeats -> no session key found.
        let no_signal = rows(&[Some("a"), Some("b")], &[Some("x"), Some("y")]);
        assert_eq!(choose_session_key(&no_signal), None);

        // Equal (both have one repeated pair) -> provided wins ties.
        let tied = rows(&[Some("a"), Some("a")], &[Some("x"), Some("x")]);
        assert_eq!(choose_session_key(&tied), Some(SessionKey::Provided));
    }

    #[test]
    fn sample_trace_sessions_keeps_whole_sessions_deterministically() {
        let mut rows = vec![
            BasetenRow {
                prompt: "a1".into(),
                input_tokens: 1,
                output_tokens: 1,
                total_hashes: Vec::new(),
                provided_session_id: Some("a".into()),
                poor_man_session_id: None,
                duration_e2e_ms: None,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
                block_size: None,
                timestamp: Some(0.0),
                delay: None,
                output_length: 1,
            },
            BasetenRow {
                prompt: "a2".into(),
                input_tokens: 1,
                output_tokens: 1,
                total_hashes: Vec::new(),
                provided_session_id: Some("a".into()),
                poor_man_session_id: None,
                duration_e2e_ms: None,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
                block_size: None,
                timestamp: Some(10.0),
                delay: None,
                output_length: 1,
            },
            BasetenRow {
                prompt: "b1".into(),
                input_tokens: 1,
                output_tokens: 1,
                total_hashes: Vec::new(),
                provided_session_id: Some("b".into()),
                poor_man_session_id: None,
                duration_e2e_ms: None,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
                block_size: None,
                timestamp: Some(20.0),
                delay: None,
                output_length: 1,
            },
            BasetenRow {
                prompt: "c1".into(),
                input_tokens: 1,
                output_tokens: 1,
                total_hashes: Vec::new(),
                provided_session_id: Some("c".into()),
                poor_man_session_id: None,
                duration_e2e_ms: None,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
                block_size: None,
                timestamp: Some(30.0),
                delay: None,
                output_length: 1,
            },
        ];
        sample_trace_sessions(
            &mut rows,
            Some(SessionKey::Provided),
            0.01,
            aiperf_core::rng::RngRoot::new(Some(7)),
        )
        .unwrap();
        // Tiny ratio keeps at least one whole session; both turns of "a" stay together
        // when that session is chosen.
        assert!(!rows.is_empty());
        let sessions: std::collections::HashSet<_> = rows
            .iter()
            .map(|row| row.provided_session_id.as_deref().unwrap())
            .collect();
        assert!(!sessions.is_empty());
        for session in &sessions {
            let count = rows
                .iter()
                .filter(|row| row.provided_session_id.as_deref() == Some(session))
                .count();
            if *session == "a" {
                assert_eq!(count, 2, "session a must stay intact when kept");
            }
        }
    }

    #[test]
    fn metadata_sampling_is_deterministic_and_keeps_whole_sessions() {
        let metadata = [
            TraceMetadata {
                timestamp: 0.0,
                session_id: Some("a".into()),
            },
            TraceMetadata {
                timestamp: 1.0,
                session_id: Some("a".into()),
            },
            TraceMetadata {
                timestamp: 2.0,
                session_id: Some("b".into()),
            },
            TraceMetadata {
                timestamp: 3.0,
                session_id: Some("b".into()),
            },
        ];
        let first =
            sampled_metadata_mask(&metadata, Some(0.5), true, RngRoot::new(Some(9))).unwrap();
        let second =
            sampled_metadata_mask(&metadata, Some(0.5), true, RngRoot::new(Some(9))).unwrap();
        assert_eq!(first, second);
        assert_eq!(first[0], first[1]);
        assert_eq!(first[2], first[3]);
        assert!(first.iter().any(|is_kept| *is_kept));
    }

    #[test]
    fn metadata_sampling_is_disabled_without_a_session_column() {
        let metadata = [
            TraceMetadata {
                timestamp: 0.0,
                session_id: None,
            },
            TraceMetadata {
                timestamp: 1.0,
                session_id: None,
            },
        ];
        assert_eq!(
            sampled_metadata_mask(&metadata, Some(0.0), false, RngRoot::new(Some(9))).unwrap(),
            vec![true, true]
        );
    }

    #[test]
    fn session_column_policy_covers_preference_configuration_fallback_and_absence() {
        assert_eq!(
            resolve_session_column(true, true, None).unwrap(),
            Some(DEFAULT_BASETEN_SESSION_COLUMN)
        );
        assert_eq!(
            resolve_session_column(true, true, Some(COL_POOR_MAN_SESSION)).unwrap(),
            Some(COL_POOR_MAN_SESSION)
        );
        assert_eq!(
            resolve_session_column(false, true, None).unwrap(),
            Some(COL_POOR_MAN_SESSION)
        );
        assert_eq!(
            resolve_session_column(true, false, Some(COL_POOR_MAN_SESSION)).unwrap(),
            Some(DEFAULT_BASETEN_SESSION_COLUMN)
        );
        assert_eq!(resolve_session_column(false, false, None).unwrap(), None);
        let error = resolve_session_column(true, true, Some("unknown")).unwrap_err();
        assert!(error.to_string().contains("got unknown"));
    }

    // The environment read is exercised through the pure mapping so these
    // tests never mutate the process environment the loader tests read
    // concurrently.
    #[test]
    fn missing_env_var_reads_as_unconfigured() {
        assert_eq!(configured_session_column(Ok(None)).unwrap(), None);
    }

    #[test]
    fn set_env_var_is_read_verbatim_with_no_trimming_or_case_folding() {
        for value in [COL_POOR_MAN_SESSION, " Provided_Session_Id "] {
            assert_eq!(
                configured_session_column(Ok(Some(value.to_string()))).unwrap(),
                Some(value.to_string())
            );
        }
    }

    #[tokio::test]
    async fn max_rows_precedes_seeded_session_sampling_for_direct_and_registry_loads() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_session_policy_fixture(directory.path());
        let mut options = Map::new();
        options.insert("trace_session_sample_ratio".into(), json!(0.5));
        let mut direct_config =
            LoadConfig::new(DatasetSource::Path(path.clone())).with_rng_root(RngRoot::new(Some(9)));
        direct_config.max_rows = Some(4);
        direct_config.options = options.clone();
        let direct_rows = BasetenTraceDatasetLoader
            .load(&direct_config)
            .await
            .unwrap();
        assert!(!direct_rows.is_empty());
        assert!(direct_rows.len() <= 4);
        let direct_groups = direct_rows
            .iter()
            .map(|row| row.group_key.as_deref().unwrap())
            .collect::<std::collections::HashSet<_>>();
        assert!(
            direct_groups
                .iter()
                .all(|group| matches!(*group, "p1" | "p2"))
        );
        for group in &direct_groups {
            assert_eq!(
                direct_rows
                    .iter()
                    .filter(|row| row.group_key.as_deref() == Some(*group))
                    .count(),
                2
            );
        }

        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(BasetenTraceDatasetLoader),
                Arc::new(BasetenTraceComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
        compose.format_options = options;
        let dataset = registry
            .build_dataset(
                Some("baseten_trace"),
                &direct_config,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), direct_groups.len());
        assert_eq!(
            dataset
                .conversations()
                .iter()
                .map(|conversation| conversation.turns.len())
                .sum::<usize>(),
            direct_rows.len()
        );
    }

    /// The row cap counts rows the offset-window filter KEEPS, not source rows.
    ///
    /// `row_cap_bounds_source_read` lets the registry hand `max_rows` to the
    /// loader instead of truncating afterwards, which is row-identical only
    /// when the loader drops nothing. This loader drops rows in the offset
    /// window and `max_isl` filters below, so a cap applied to the source read
    /// would spend the budget on rows the filter discards and return fewer
    /// than `max_rows` rows — silently under-delivering the requested entry
    /// count.
    #[tokio::test]
    async fn row_cap_counts_rows_the_offset_window_keeps() {
        let directory = tempfile::tempdir().unwrap();
        let rows = (0..6)
            .map(|index| FixtureRow {
                timestamp_start_unix_ms: index,
                prompt: "p",
                input_tokens: 1,
                output_tokens: 1,
                provided_session_id: "s",
                duration_e2e_ms: 1,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            })
            .collect::<Vec<_>>();
        let mut config =
            LoadConfig::new(DatasetSource::Path(write_fixture(directory.path(), &rows)));
        config.max_rows = Some(2);
        // Timestamps zero-align to the earliest row (0..=5 ms here), so rows
        // 0..=2 fall before the window and rows 3..=5 are eligible.
        config.start_offset_ms = Some(3.0);
        let loaded = BasetenTraceDatasetLoader.load(&config).await.unwrap();
        assert_eq!(
            loaded.len(),
            2,
            "the cap must count retained rows, not source rows"
        );
        let timestamps = loaded
            .iter()
            .map(|row| match row.typed.as_ref() {
                Some(TypedRowPayload::Baseten(row)) => row.timestamp.unwrap(),
                _ => panic!("expected a typed baseten row"),
            })
            .collect::<Vec<_>>();
        assert_eq!(timestamps, vec![3.0, 4.0]);
    }

    /// The row cap counts rows the `max_isl` filter KEEPS, not source rows.
    ///
    /// Same defect as [`row_cap_counts_rows_the_offset_window_keeps`] on the
    /// other pre-cap filter: an oversized row must not consume a cap slot.
    #[tokio::test]
    async fn row_cap_counts_rows_the_max_isl_filter_keeps() {
        let directory = tempfile::tempdir().unwrap();
        let rows = (0..6)
            .map(|index| FixtureRow {
                timestamp_start_unix_ms: index,
                prompt: "p",
                // Rows 0..=2 are over the cap; rows 3..=5 are eligible.
                input_tokens: if index < 3 { 100 } else { 1 },
                output_tokens: 1,
                provided_session_id: "s",
                duration_e2e_ms: 1,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            })
            .collect::<Vec<_>>();
        let mut config =
            LoadConfig::new(DatasetSource::Path(write_fixture(directory.path(), &rows)));
        config.max_rows = Some(2);
        config.max_input_tokens = Some(10);
        let loaded = BasetenTraceDatasetLoader.load(&config).await.unwrap();
        assert_eq!(
            loaded.len(),
            2,
            "the cap must count retained rows, not source rows"
        );
        let timestamps = loaded
            .iter()
            .map(|row| match row.typed.as_ref() {
                Some(TypedRowPayload::Baseten(row)) => row.timestamp.unwrap(),
                _ => panic!("expected a typed baseten row"),
            })
            .collect::<Vec<_>>();
        assert_eq!(timestamps, vec![3.0, 4.0]);
    }

    /// Serves a synthetic Hugging Face Dataset Viewer `/rows` split, honoring
    /// the `offset`/`length` query the paging loader asks for.
    struct RowsPageFetcher {
        rows: Vec<Value>,
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for RowsPageFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            bearer_token: Option<&str>,
        ) -> crate::dataset::Result<bytes::Bytes> {
            self.fetch_uncached(url, bearer_token, None).await
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<bytes::Bytes> {
            let (offset, length) = rows_page_request(url);
            let end = offset.saturating_add(length).min(self.rows.len());
            let mut body = format!("{{\"num_rows_total\":{},\"rows\":[", self.rows.len());
            for (index, row) in self.rows.iter().enumerate().take(end).skip(offset) {
                if index > offset {
                    body.push(',');
                }
                body.push_str(&format!("{{\"row_idx\":{index},\"row\":{row}}}"));
            }
            body.push_str("]}");
            Ok(bytes::Bytes::from(body))
        }
    }

    /// The `(offset, length)` a `/rows` request asks for, without pulling in a
    /// URL parser just for the query string.
    fn rows_page_request(url: &str) -> (usize, usize) {
        let query = url.split_once('?').map_or("", |(_, query)| query);
        let mut offset = None;
        let mut length = None;
        for pair in query.split('&') {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            match key {
                "offset" => offset = value.parse().ok(),
                "length" => length = value.parse().ok(),
                _ => {}
            }
        }
        (offset.unwrap_or(0), length.unwrap_or(usize::MAX))
    }

    /// A Baseten-shaped row in the Dataset Viewer's JSON envelope.
    fn hf_baseten_row(timestamp: u64, input_tokens: u64) -> Value {
        json!({
            "timestamp_start_unix_ms": timestamp,
            "prompt": "p",
            "input_tokens": input_tokens,
            "output_tokens": 1,
            "provided_session_id": "s",
            "duration_e2e_ms": 1,
        })
    }

    /// Serves one JSONL body for a URL-backed Baseten trace.
    struct UrlRowFetcher {
        body: Bytes,
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for UrlRowFetcher {
        async fn fetch(
            &self,
            _url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            Ok(self.body.clone())
        }

        async fn fetch_uncached(
            &self,
            _url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            Ok(self.body.clone())
        }
    }

    async fn load_url_output_tokens(output_tokens: u64) -> Result<Vec<RawRow>> {
        let row = json!({
            "timestamp_start_unix_ms": 0,
            "prompt": "p",
            "input_tokens": 1,
            "output_tokens": output_tokens,
            "provided_session_id": "s",
            "duration_e2e_ms": 1,
        });
        let mut config = LoadConfig::new(DatasetSource::Url(
            "https://example.test/baseten.jsonl".into(),
        ));
        config.fetcher = Arc::new(UrlRowFetcher {
            body: Bytes::from(format!("{row}\n")),
        });
        BasetenTraceDatasetLoader.load(&config).await
    }

    #[tokio::test]
    async fn remote_output_tokens_match_columnar_u32_boundaries() {
        for (output_tokens, expected_length) in [(0, 1), (1, 1), (u64::from(u32::MAX), u32::MAX)] {
            let rows = load_url_output_tokens(output_tokens).await.unwrap();
            assert_eq!(rows.len(), 1);
            let Some(TypedRowPayload::Baseten(row)) = rows[0].typed.as_ref() else {
                panic!("expected a typed baseten row");
            };
            assert_eq!(row.output_tokens, output_tokens);
            assert_eq!(row.output_length, expected_length);
        }

        let first_overflow = u64::from(u32::MAX) + 1;
        for output_tokens in [first_overflow, u64::MAX] {
            let error = load_url_output_tokens(output_tokens).await.unwrap_err();
            let message = error.to_string();
            assert!(message.contains("output_tokens"), "{message}");
            assert!(message.contains("does not fit in u32"), "{message}");
        }

        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[FixtureRow {
                timestamp_start_unix_ms: 0,
                prompt: "p",
                input_tokens: 1,
                output_tokens: i64::from(u32::MAX) + 1,
                provided_session_id: "s",
                duration_e2e_ms: 1,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            }],
        );
        let columnar_error = BasetenTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path)))
            .await
            .unwrap_err();
        let remote_error = load_url_output_tokens(first_overflow).await.unwrap_err();
        for error in [columnar_error, remote_error] {
            let message = error.to_string();
            assert!(message.contains("output_tokens"), "{message}");
            assert!(message.contains("does not fit in u32"), "{message}");
        }
    }

    /// The Hugging Face arm must apply the row cap after the pre-cap filters.
    ///
    /// `DatasetSource::HuggingFace` carries its own row cap, and acquisition
    /// reads that nested cap rather than `LoadConfig::max_rows`. Leaving it set
    /// spends the budget on rows the offset-window / `max_isl` filters discard,
    /// so a capped HF load silently under-delivers exactly like the local arm
    /// did before the retained-row cap. Six rows, three leading over-length
    /// rows, cap 2: the two eligible rows must survive.
    #[tokio::test]
    async fn hugging_face_row_cap_counts_rows_the_max_isl_filter_keeps() {
        let rows = (0..6)
            .map(|index| hf_baseten_row(index, if index < 3 { 100 } else { 1 }))
            .collect::<Vec<_>>();
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: Some(2),
            revision: None,
        });
        config.max_rows = Some(2);
        config.max_input_tokens = Some(10);
        config.fetcher = Arc::new(RowsPageFetcher { rows });
        let loaded = BasetenTraceDatasetLoader.load(&config).await.unwrap();
        assert_eq!(
            loaded.len(),
            2,
            "the HF arm's cap must count retained rows, not source rows"
        );
        let timestamps = loaded
            .iter()
            .map(|row| match row.typed.as_ref() {
                Some(TypedRowPayload::Baseten(row)) => row.timestamp.unwrap(),
                _ => panic!("expected a typed baseten row"),
            })
            .collect::<Vec<_>>();
        assert_eq!(timestamps, vec![3.0, 4.0]);
    }

    /// A capped columnar read must not decode the whole trace.
    ///
    /// The retained-row cap bounds what the loader keeps, but a read that
    /// materializes every decoded row before truncating still needs memory
    /// proportional to the whole trace. The decode must stop once the cap is
    /// met: with two eligible rows near the front of a 4096-row trace, the
    /// decode pass must scan a bounded prefix, not all 4096 rows. The
    /// timestamp-only minimum pass is excluded because it decodes no row.
    #[tokio::test]
    async fn capped_columnar_read_stops_decoding_once_the_cap_is_met() {
        const TOTAL_ROWS: usize = 4096;
        let directory = tempfile::tempdir().unwrap();
        let rows = (0..TOTAL_ROWS)
            .map(|index| FixtureRow {
                timestamp_start_unix_ms: i64::try_from(index).unwrap(),
                prompt: "p",
                // Rows 0..=99 are over the cap, rows 100..=101 are eligible,
                // and the remaining 3994 rows are over the cap again.
                input_tokens: if (100..102).contains(&index) { 1 } else { 100 },
                output_tokens: 1,
                provided_session_id: "s",
                duration_e2e_ms: 1,
                duration_ttft_ms: None,
                cached_tokens_reference: None,
            })
            .collect::<Vec<_>>();
        let mut config =
            LoadConfig::new(DatasetSource::Path(write_fixture(directory.path(), &rows)));
        config.max_rows = Some(2);
        config.max_input_tokens = Some(10);
        let _ = take_columnar_scans();
        let loaded = BasetenTraceDatasetLoader.load(&config).await.unwrap();
        assert_eq!(loaded.len(), 2);
        let timestamps = loaded
            .iter()
            .map(|row| match row.typed.as_ref() {
                Some(TypedRowPayload::Baseten(row)) => row.timestamp.unwrap(),
                _ => panic!("expected a typed baseten row"),
            })
            .collect::<Vec<_>>();
        assert_eq!(timestamps, vec![100.0, 101.0]);
        // The decode pass projects more than the timestamp column alone; the
        // timestamp-only minimum pass is the one that scans the whole file.
        let decoded_rows = take_columnar_scans()
            .into_iter()
            .filter(|(columns, _)| columns.len() > 1)
            .map(|(_, rows)| rows)
            .sum::<usize>();
        assert!(
            decoded_rows < TOTAL_ROWS,
            "the capped read decoded {decoded_rows} of {TOTAL_ROWS} rows; the cap did not stop the decode"
        );
        assert!(
            decoded_rows <= 2 * PARQUET_BATCH_SIZE,
            "the capped read decoded {decoded_rows} rows for 2 retained rows; expected a bounded prefix"
        );
    }

    /// A 1000-row trace whose row 5 fails the full row decode (negative
    /// `input_tokens`) and whose row 1000 has a null timestamp.
    fn write_error_precedence_fixture(directory: &Path) -> std::path::PathBuf {
        let schema = Arc::new(
            parse_message_type(
                "message schema {
                    OPTIONAL INT64 timestamp_start_unix_ms;
                    REQUIRED BYTE_ARRAY prompt (UTF8);
                    REQUIRED INT64 input_tokens;
                    REQUIRED INT64 output_tokens;
                    REQUIRED BYTE_ARRAY provided_session_id (UTF8);
                    REQUIRED INT64 duration_e2e_ms;
                }",
            )
            .unwrap(),
        );
        let path = directory.join("error-precedence.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, Default::default()).unwrap();
        let mut row_group = writer.next_row_group().unwrap();

        let timestamps = (0_i64..1000)
            .map(|row| (row != 999).then_some(row))
            .collect::<Vec<_>>();
        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(
                &timestamps.iter().flatten().copied().collect::<Vec<_>>(),
                Some(
                    &timestamps
                        .iter()
                        .map(|timestamp| i16::from(timestamp.is_some()))
                        .collect::<Vec<_>>(),
                ),
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<ByteArrayType>()
            .write_batch(
                &(0..1000)
                    .map(|_| parquet::data_type::ByteArray::from(b"prompt".to_vec()))
                    .collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(
                &(0..1000)
                    .map(|row| if row == 4 { -1 } else { 1 })
                    .collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(&vec![1_i64; 1000], None, None)
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<ByteArrayType>()
            .write_batch(
                &(0..1000)
                    .map(|_| parquet::data_type::ByteArray::from(b"session".to_vec()))
                    .collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();

        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(&vec![0_i64; 1000], None, None)
            .unwrap();
        column.close().unwrap();

        row_group.close().unwrap();
        writer.close().unwrap();
        path
    }

    fn read_zigzag_varint(bytes: &[u8], start: usize) -> Option<(i64, usize)> {
        let mut encoded = 0_u64;
        let mut shift = 0_u32;
        for (offset, byte) in bytes.get(start..)?.iter().enumerate() {
            encoded |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                let value = ((encoded >> 1) as i64) ^ -((encoded & 1) as i64);
                return Some((value, start + offset + 1));
            }
            shift += 7;
            if shift >= 64 {
                return None;
            }
        }
        None
    }

    fn write_zigzag_varint(value: i64, out: &mut Vec<u8>) {
        let mut encoded = ((value as u64) << 1) ^ ((value >> 63) as u64);
        loop {
            let byte = (encoded & 0x7f) as u8;
            encoded >>= 7;
            if encoded == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    /// Rewrite the file-level `num_rows` field of a Parquet footer while
    /// leaving its row groups untouched, modelling a corrupt or crafted footer.
    fn forge_footer_row_count(path: &Path, actual_rows: i64, forged_rows: i64) {
        let bytes = std::fs::read(path).unwrap();
        let metadata_len =
            u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap())
                as usize;
        let metadata_start = bytes.len() - 8 - metadata_len;
        let metadata_end = bytes.len() - 8;
        // `FileMetaData` field 3 is `num_rows`, an I64 whose compact-protocol
        // field header is 0x16 (delta 1, type 6). It precedes the row groups,
        // so the first match is the file-level count.
        let header = metadata_start
            + bytes[metadata_start..metadata_end]
                .iter()
                .position(|byte| *byte == 0x16)
                .expect("file-level num_rows field header");
        let (decoded, value_end) = read_zigzag_varint(&bytes, header + 1).expect("num_rows varint");
        assert_eq!(decoded, actual_rows, "footer num_rows field not found");
        let mut patched = bytes[..header + 1].to_vec();
        write_zigzag_varint(forged_rows, &mut patched);
        patched.extend_from_slice(&bytes[value_end..metadata_end]);
        let patched_metadata_len = u32::try_from(patched.len() - metadata_start).unwrap();
        patched.extend_from_slice(&patched_metadata_len.to_le_bytes());
        patched.extend_from_slice(b"PAR1");
        std::fs::write(path, patched).unwrap();
    }

    #[test]
    fn footer_row_count_only_hints_the_decode_buffer_size() {
        assert_eq!(presized_row_capacity(Some(3), None), 3);
        assert_eq!(presized_row_capacity(None, None), 0);
        assert_eq!(presized_row_capacity(Some(10), Some(4)), 4);
        assert_eq!(presized_row_capacity(None, Some(4)), 4);
        assert_eq!(
            presized_row_capacity(Some(usize::MAX), None),
            MAX_PREALLOCATED_ROWS
        );
        assert_eq!(
            presized_row_capacity(Some(usize::MAX), Some(usize::MAX)),
            MAX_PREALLOCATED_ROWS
        );
        assert_eq!(
            presized_row_capacity(Some(MAX_PREALLOCATED_ROWS + 1), None),
            MAX_PREALLOCATED_ROWS
        );
    }

    #[tokio::test]
    async fn a_footer_row_count_that_disagrees_with_its_row_groups_is_a_validation_error() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_fixture(
            directory.path(),
            &[
                FixtureRow {
                    timestamp_start_unix_ms: 1_000,
                    prompt: "first",
                    input_tokens: 4,
                    output_tokens: 2,
                    provided_session_id: "s1",
                    duration_e2e_ms: 5,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
                FixtureRow {
                    timestamp_start_unix_ms: 1_500,
                    prompt: "second",
                    input_tokens: 6,
                    output_tokens: 3,
                    provided_session_id: "s2",
                    duration_e2e_ms: 7,
                    duration_ttft_ms: None,
                    cached_tokens_reference: None,
                },
            ],
        );
        forge_footer_row_count(&path, 2, i64::MAX / 2);
        // The forged count is visible to a raw footer read ...
        assert_eq!(
            count_columnar_records(&path),
            Some(u64::try_from(i64::MAX / 2).unwrap())
        );
        // ... but the loader rejects it instead of sizing a buffer from it.
        let error = BasetenTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&path.display().to_string()), "{message}");
        assert!(message.contains("row groups"), "{message}");
    }

    #[tokio::test]
    async fn single_pass_reports_an_earlier_decode_error_before_a_later_null_timestamp() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_error_precedence_fixture(directory.path());
        let error = BasetenTraceDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(": row 5:"), "{message}");
        assert!(message.contains("column input_tokens"), "{message}");
        assert!(message.contains("must be non-negative"), "{message}");
        assert!(!message.contains(": row 1000:"), "{message}");
    }
}
