// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Built-in AIPerf dataset formats and the `load -> compose -> store` pipeline.
//!
//! This module owns the canonical composers, the built-in format loaders
//! (single/multi-turn, synthetic, random pool, raw payload, and the trace
//! formats), the [`LoaderRegistry`] that detects and dispatches them, and the
//! static dataset-format declarations behind [`register_dataset_format!`]. The
//! loader contracts every format implements live in `crate::dataset`.

pub mod agentic;
mod authored_fields;
pub mod compose;
mod declaration;
pub mod format_resolution;
#[cfg(test)]
mod inline_lowering_parity;
pub mod random_pool;
pub mod raw_payload;
pub mod registry;
pub mod simple;
pub mod synthetic;
pub mod trace;

/// Package handle applying this crate's core loader dataset-format bundle.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinDatasetFormats;

/// Private marker selecting this bundle's dataset-format registrations.
struct BuiltinDatasetFormatsMarker;

/// The bundle selector a built-in core dataset-format declaration names.
pub(crate) fn builtin_dataset_formats_bundle_type_id() -> std::any::TypeId {
    std::any::TypeId::of::<BuiltinDatasetFormatsMarker>()
}

impl BuiltinDatasetFormats {
    /// Apply this bundle's dataset-format registrations to `registry`.
    pub fn apply(
        registry: &mut crate::dataset::loaders::LoaderRegistry,
    ) -> crate::dataset::Result<()> {
        crate::dataset::loaders::apply_dataset_format_bundle::<BuiltinDatasetFormatsMarker>(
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
    std::hint::black_box(BuiltinDatasetFormats);
}

pub use declaration::{
    DATASET_FORMAT_REGISTRATIONS, DatasetFormatRegistrationDeclaration, apply_dataset_format_bundle,
};
pub use random_pool::{RandomPoolComposer, RandomPoolDatasetLoader};
pub use raw_payload::{InputsJsonPayloadLoader, RawPayloadComposer, RawPayloadDatasetLoader};
pub use registry::{DatasetFormatRegistration, LoaderRegistry};
pub use simple::{
    MultiTurnComposer, MultiTurnDatasetLoader, SingleTurnComposer, SingleTurnDatasetLoader,
};
pub use synthetic::{
    SyntheticComposer, SyntheticDatasetLoader, SyntheticRankingsComposer,
    SyntheticRankingsDatasetLoader,
};
pub use trace::{
    BailianTraceComposer, BailianTraceDatasetLoader, BurstGptTraceComposer,
    BurstGptTraceDatasetLoader, MooncakeTraceComposer, MooncakeTraceDatasetLoader,
    SageMakerDataCaptureComposer, SageMakerDataCaptureDatasetLoader,
};

/// Read only the first non-empty record of a JSONL file.
///
/// Directory format detection asks one question of each candidate file — does
/// its first record have this format's shape — so it must not materialize a
/// whole shard to answer it. Reading stops at the record boundary, keeping
/// detection memory bounded by one record plus `BufReader`'s fixed buffer
/// instead of the corpus size.
///
/// Framing is the caller's: `JsonlFraming::LfOnly` for loaders whose oracle
/// reads binary-mode JSONL, `JsonlFraming::Universal` for text-mode readers.
/// Trimming and the byte framing match the previous whole-file scans exactly,
/// so detection decides on the same bytes it did before. An unreadable file
/// yields `None`, which every caller treats as "does not qualify".
pub fn first_record_line(
    path: &std::path::Path,
    framing: crate::dataset::loader::JsonlFraming,
) -> Option<Vec<u8>> {
    first_record_line_impl(path, framing, None, false)
        .ok()
        .flatten()
}

/// Bounded probe for the first data row after any loader-consumed trace header.
pub(crate) fn first_data_record_line_bounded(
    path: &std::path::Path,
    framing: crate::dataset::loader::JsonlFraming,
    max_record_bytes: usize,
) -> std::io::Result<Option<Vec<u8>>> {
    first_record_line_impl(path, framing, Some(max_record_bytes), true)
}

fn first_record_line_impl(
    path: &std::path::Path,
    framing: crate::dataset::loader::JsonlFraming,
    max_record_bytes: Option<usize>,
    skip_consumed_header: bool,
) -> std::io::Result<Option<Vec<u8>>> {
    use std::io::BufRead as _;

    let universal = matches!(framing, crate::dataset::loader::JsonlFraming::Universal);
    let mut reader = std::io::BufReader::new(crate::dataset::loader::file::open_plain_file(path)?);
    let mut record = Vec::new();
    loop {
        record.clear();
        let mut terminated = false;
        loop {
            let available = reader.fill_buf()?;
            if available.is_empty() {
                break;
            }
            let boundary = available
                .iter()
                .position(|byte| *byte == b'\n' || (universal && *byte == b'\r'));
            let take = boundary.unwrap_or(available.len());
            if max_record_bytes.is_some_and(|maximum| record.len() + take > maximum) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "first JSONL record exceeds the admission byte limit",
                ));
            }
            let Some(position) = boundary else {
                record.extend_from_slice(available);
                reader.consume(take);
                continue;
            };
            record.extend_from_slice(&available[..position]);
            // A `\r` at the end of the filled buffer hides a following `\n`;
            // consuming only the `\r` leaves that `\n` to terminate an empty
            // record, which the emptiness check below skips.
            let take = if universal
                && available[position] == b'\r'
                && available.get(position + 1) == Some(&b'\n')
            {
                position + 2
            } else {
                position + 1
            };
            reader.consume(take);
            terminated = true;
            break;
        }
        let trimmed = crate::dataset::loader::trim_jsonl_line(&record);
        if !trimmed.is_empty() {
            if skip_consumed_header
                && crate::dataset::loader::is_consumed_trace_format_header(trimmed)
            {
                if !terminated {
                    return Ok(None);
                }
                continue;
            }
            return Ok(Some(trimmed.to_vec()));
        }
        if !terminated {
            return Ok(None);
        }
    }
}

/// Load every row of a JSONL source without materializing a local corpus.
///
/// [`crate::dataset::loader::gzip_jsonl_rows`] reads a whole file into one
/// buffer before parsing its first record, so peak memory is the corpus size.
/// This reads one record at a time through
/// [`crate::dataset::loader::file::JsonlLines`], which keeps the same
/// magic-sniffed gzip decoding, decoded-byte ceiling, universal-newline
/// framing, line numbering, trimming, and per-record error text as the
/// whole-file reader. Non-file sources delegate unchanged, and a Parquet input
/// keeps the whole-file reader's Parquet branch so a format that declares
/// Parquet support still reads it.
///
/// One error precedence differs for gzip input. This reader frames and parses
/// each record as it is decoded, so an invalid-JSON error on an early line is
/// reported before the reader reaches the member trailer. The whole-file
/// reader decodes and validates the entire member (CRC, size, and the
/// decoded-byte ceiling) before parsing any row, so a corrupt trailer or an
/// over-ceiling stream wins there and loses to an early JSON error here. Plain
/// input is unaffected: both readers parse the same bytes after the same
/// framing.
///
/// For a plain path this is the lower-memory reader. Every row is still
/// collected into the returned `Vec`, but the rows carry no copy of the authored
/// bytes, so the only corpus-sized buffer is the one the reader streams through.
/// The whole-file reader keeps its corpus buffer alive for the whole `load`
/// because each row's `wire` is a `Bytes::slice_ref` into it. The trade-off in
/// shape is one decoded-`Value` allocation per row instead of that one buffer.
///
/// Rows read from a plain path have an empty `wire`; rows from any other
/// source (bytes, inline object) fall through to
/// [`crate::dataset::loader::gzip_jsonl_rows`] and keep whatever `wire` that
/// reader produces. A Parquet source reaches the same reader, which releases
/// `wire` for exactly this reason: a Parquet row has no authored JSON text, so
/// its `wire` was a re-serialization of `value` that no reader here consumes.
/// Every format that reads through this function
/// (`single_turn`, `multi_turn`, `bailian_trace`) composes from `value` and
/// `origin` and never reads `wire`, so retaining the path-read bytes would
/// copy the whole corpus for no reader. The whole-file readers
/// ([`crate::dataset::loader::jsonl_rows`] / `jsonl_rows_lf`) keep authored
/// `wire` zero-copy via `Bytes::slice_ref` for the formats that do read it,
/// which is also why `raw_payload`, `sagemaker`, and `random_pool` use them.
pub(crate) fn streamed_jsonl_rows(
    source: &crate::dataset::loader::DatasetSource,
) -> crate::dataset::error::Result<Vec<crate::dataset::loader::RawRow>> {
    Ok(streamed_jsonl_rows_with_source_digest(source)?.0)
}

/// [`streamed_jsonl_rows`] that also returns the raw-file SHA-256 when the
/// source was streamed from one local JSONL file.
///
/// The digest comes from the same read that parsed the rows
/// ([`crate::dataset::loader::file::JsonlLines::open_digesting`]), so callers
/// that need a whole-file fingerprint do not read the file a second time.
/// `None` when the rows came from inline or in-memory bytes, or from Parquet,
/// whose bytes are not what a separate whole-file read would hash.
pub(crate) fn streamed_jsonl_rows_with_source_digest(
    source: &crate::dataset::loader::DatasetSource,
) -> crate::dataset::error::Result<(Vec<crate::dataset::loader::RawRow>, Option<[u8; 32]>)> {
    use crate::dataset::loader::{DatasetSource, gzip_jsonl_rows, parquet};

    if let DatasetSource::Path(path) = source
        && !parquet::is_parquet_input(path)?
    {
        return streamed_jsonl_rows_from_path(path);
    }
    Ok((gzip_jsonl_rows(source)?, None))
}

/// [`streamed_jsonl_rows`] for one local JSONL file, with no Parquet branch,
/// returning the file's raw-byte SHA-256 from the same read.
///
/// This is the streaming counterpart of
/// [`crate::dataset::loader::jsonl_rows`] on a path source, which never
/// inspects the suffix: formats that do not declare Parquet support keep
/// rejecting a Parquet shard as malformed JSON instead of silently reading it.
fn streamed_jsonl_rows_from_path(
    path: &std::path::Path,
) -> crate::dataset::error::Result<(Vec<crate::dataset::loader::RawRow>, Option<[u8; 32]>)> {
    let (mut lines, digest) = crate::dataset::loader::file::JsonlLines::open_digesting(path)?;
    let mut buffer = Vec::new();
    let mut rows = Vec::new();
    // Every row of this file shares one path; allocate it once instead of once
    // per record.
    let shared_path: std::sync::Arc<std::path::Path> = std::sync::Arc::from(path);
    while let Some(line_number) = lines.next_line(&mut buffer)? {
        rows.push(row_from_line(&buffer, &shared_path, line_number)?);
    }
    Ok((rows, Some(digest.finalize())))
}

/// Build one [`crate::dataset::loader::RawRow`] with the whole-file reader's
/// decoded value, error text, and one-based line-number origin.
///
/// `wire` is left empty: no format reading through
/// [`streamed_jsonl_rows`] reads it, and retaining it would copy every record's
/// authored bytes. See that function's documentation.
fn row_from_line(
    raw: &[u8],
    path: &std::sync::Arc<std::path::Path>,
    line_number: usize,
) -> crate::dataset::error::Result<crate::dataset::loader::RawRow> {
    use crate::dataset::error::DatasetError;
    use crate::dataset::loader::{RawRow, RowOrigin, trim_jsonl_line_utf8};

    // `next_line` already skipped blank records, so this record has content.
    // Decoding through the `&str` entry point keeps the UTF-8 validation this
    // trim performs and stops `serde_json` from re-validating every string it
    // borrows, which is what `from_slice` would do.
    let (text, line) = match trim_jsonl_line_utf8(raw) {
        Ok(text) => (Some(text), text.as_bytes()),
        Err(line) => (None, line),
    };
    let origin = RowOrigin::FileLine {
        path: std::sync::Arc::clone(path),
        line: line_number,
    };
    let value = match text {
        Some(text) => serde_json::from_str(text),
        None => serde_json::from_slice(line),
    }
    .map_err(|error| DatasetError::Validation(format!("{origin}: invalid JSON: {error}")))?;
    Ok(RawRow {
        source_scope: None,
        value,
        wire: None,
        session_id: None,
        group_key: None,
        typed: None,
        origin,
    })
}
