// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Format-owned source acquisition for recorded graph inputs.

use std::fs;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::dataset::huggingface::{load_raw_documents, load_raw_rows};
use crate::dataset::loader::{RawDocument, RawRow, RowOrigin};
use crate::dataset::{DatasetSource, LoadConfig};
use flate2::read::MultiGzDecoder;
use serde::de::DeserializeOwned;
use serde_json::Value;
use serde_json::value::RawValue;

use super::RecordedTraceError;

/// Load WEKA source documents as untouched JSON text.
///
/// The WEKA/Dynamo formats carry cache-block hash ids that exceed `u64::MAX`, so
/// the documents are handed downstream as [`RawValue`]s: the format schemas
/// re-parse the enclosing object into a [`Value`] for ordinary field logic while
/// pulling the wide hash tokens straight from the raw text (see
/// `scalar::hash_i128_from_raw_text`). Decoding to `Value` here would round those
/// hashes through `f64` and lose their low digits without the globally
/// side-effecting `arbitrary_precision` feature. Remote sources keep the same
/// contract through `load_raw_documents`, which frames a line-delimited row's
/// authored bytes without building a `Value` tree this loader would discard
/// (the AgentX loader makes the same choice; see
/// `crate::agentx::hf_dataset::fetch_hf_weka_rows`). A whole-document remote
/// body still goes through the validated container reader, which does build
/// one; only the per-row JSONL framing skips it.
///
/// Each document acquired from a remote source carries the source coordinate
/// the acquisition recorded, so a later schema rejection can name that source
/// and row. A local file, gzip member, or in-memory body carries no coordinate
/// — its acquisition-time errors already name it — and falls back to its
/// corpus position, `WEKA document N`.
pub async fn load_weka_documents(
    config: &LoadConfig,
) -> Result<Vec<SourcedDocument>, RecordedTraceError> {
    match &config.source {
        DatasetSource::Path(path) if path.is_dir() => {
            let paths = json_documents_in_dir(path, "WEKA trace")?;
            Ok(unattributed(
                paths
                    .iter()
                    .map(|candidate| {
                        parse_whole_json_raw(
                            &fs::read(candidate).map_err(|error| source_error(candidate, error))?,
                            &candidate.display().to_string(),
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ))
        }
        DatasetSource::Path(path) => {
            // A WEKA file is either one trace as a whole JSON document or a JSONL
            // corpus with one
            // trace per line (the published `semianalysisai/cc-traces-weka-*`
            // `traces.jsonl` shape).
            let label = path.display().to_string();
            let is_gzip = path
                .extension()
                .and_then(|value| value.to_str())
                .is_some_and(|value| value.eq_ignore_ascii_case("gz"));
            if is_gzip {
                // Compressed bytes can't be whole-parsed in place; stream-decode.
                return Ok(unattributed(read_json_lines_raw(path)?));
            }
            Ok(unattributed(read_weka_file_documents(path, &label)?))
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => Ok(unattributed(
            match parse_whole_json_raw(bytes, "in-memory WEKA trace") {
                Ok(value) => vec![value],
                Err(_) => parse_json_lines_from_slice(bytes, "in-memory WEKA trace")?,
            },
        )),
        DatasetSource::Inline(value) => Ok(unattributed(raws_from_inline(value))),
        DatasetSource::Url(_) | DatasetSource::HuggingFace { .. } => {
            // The raw-document acquisition frames each row's authored text
            // without building a `serde_json::Value` tree, which this loader
            // would discard: the WEKA compiler reads only the raw document (see
            // `load_weka_documents`). The acquisition's framing is weaker than
            // a `Value` decode — lexical where it validates at all, and on the
            // Hugging Face artifact route not even that — and `parse_trace`
            // re-decodes with the normal depth and numeric budget, so a
            // document the framing accepts but the schema rejects still fails
            // closed.
            raw_values_from_documents(load_raw_documents(config).await?)
        }
    }
}

/// One acquired trace document and the source coordinate it came from.
///
/// The coordinate is carried past acquisition so a rejection from the format
/// schema — which happens later, in `parse_trace` — can name the document it
/// refused. Acquisition-time framing errors already name it.
#[derive(Debug)]
pub struct SourcedDocument {
    /// The document's authored JSON text.
    pub raw: Box<RawValue>,
    /// Where the document came from, when the acquisition recorded it.
    pub origin: Option<RowOrigin>,
}

/// Attach no source coordinate to documents whose acquisition already names
/// the file in its own errors (a local path, a gzip member, or an in-memory
/// body).
fn unattributed(documents: Vec<Box<RawValue>>) -> Vec<SourcedDocument> {
    documents
        .into_iter()
        .map(|raw| SourcedDocument { raw, origin: None })
        .collect()
}

/// Load Dynamo request-trace documents as untouched JSON text. See
/// `load_weka_documents` for why the wide-hash formats stay as [`RawValue`]s.
pub async fn load_dynamo_documents(
    config: &LoadConfig,
) -> Result<Vec<Box<RawValue>>, RecordedTraceError> {
    match &config.source {
        DatasetSource::Path(path) => {
            let paths = discover_dynamo_segments(path)?;
            let mut values = Vec::new();
            for segment in paths {
                values.extend(read_json_lines_raw(&segment)?);
            }
            Ok(values)
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            parse_json_lines_raw(bytes, "in-memory Dynamo trace")
        }
        DatasetSource::Inline(value) => Ok(raws_from_inline(value)),
        DatasetSource::Url(_) | DatasetSource::HuggingFace { .. } => {
            raws_from_rows(load_raw_rows(config).await?)
        }
    }
}

pub async fn load_aiperf_documents(config: &LoadConfig) -> Result<Vec<Value>, RecordedTraceError> {
    match &config.source {
        DatasetSource::Path(path) if path.is_dir() => {
            let paths = json_documents_in_dir(path, "aiperf.trace.v1")?;
            let mut values = Vec::new();
            for candidate in &paths {
                let bytes = fs::read(candidate).map_err(|error| source_error(candidate, error))?;
                values.extend(parse_aiperf_documents(
                    &bytes,
                    &candidate.display().to_string(),
                )?);
            }
            Ok(values)
        }
        DatasetSource::Path(path) => {
            let bytes = fs::read(path).map_err(|error| source_error(path, error))?;
            parse_aiperf_documents(&bytes, &path.display().to_string())
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            parse_aiperf_documents(bytes, "in-memory aiperf trace")
        }
        DatasetSource::Inline(value) => values_from_inline(value),
        DatasetSource::Url(_) | DatasetSource::HuggingFace { .. } => load_raw_rows(config)
            .await
            .map(|rows| rows.into_iter().map(|row| row.value).collect())
            .map_err(Into::into),
    }
}

/// One session object, an array of them, or JSONL (one compact object per line).
fn parse_aiperf_documents(bytes: &[u8], label: &str) -> Result<Vec<Value>, RecordedTraceError> {
    match serde_json::from_slice::<Value>(bytes) {
        Ok(Value::Array(values)) => Ok(values),
        Ok(value) => Ok(vec![value]),
        Err(_) => parse_json_lines(bytes, label),
    }
}

fn values_from_inline(value: &Value) -> Result<Vec<Value>, RecordedTraceError> {
    Ok(match value {
        Value::Array(values) => values.clone(),
        value => vec![value.clone()],
    })
}

// Inline values have already passed through serde_json::Value, so converting
// them back to raw tokens preserves every representable hash.
fn raws_from_inline(value: &Value) -> Vec<Box<RawValue>> {
    match value {
        Value::Array(values) => values.iter().map(raw_from_value).collect(),
        value => vec![raw_from_value(value)],
    }
}

/// Re-frame acquired raw documents into the [`RawValue`] tokens the WEKA
/// compiler parses, keeping each document's source coordinate.
///
/// On the Hugging Face artifact route the acquisition performs no validation
/// at all. On the Viewer route the page-envelope gate is lexical, and this
/// re-parse is lexical too: `Box<RawValue>` decodes through
/// `deserialize_raw_value`/`ignore_value`, which never touches the recursion
/// budget or the number range. So neither route meets a full-budget decode
/// here; the consumer's `parse_trace` (`from_str::<RawEntry>`) is the first
/// one on both. This re-parse fails closed with the document's source
/// coordinate rather than dropping or re-encoding a document.
fn raw_values_from_documents(
    documents: Vec<RawDocument>,
) -> Result<Vec<SourcedDocument>, RecordedTraceError> {
    documents
        .into_iter()
        .map(|document| {
            let raw = serde_json::from_slice(document.wire.as_ref()).map_err(|error| {
                RecordedTraceError(format!(
                    "{}: retained wire bytes are not valid JSON: {error}",
                    document.origin
                ))
            })?;
            Ok(SourcedDocument {
                raw,
                origin: Some(document.origin),
            })
        })
        .collect()
}

/// Convert remote-loaded rows into raw documents, preferring each row's exact
/// retained wire bytes over re-serializing its decoded `value` (not
/// byte-exact; see `load_weka_documents`). Rows acquired without authored
/// per-row JSON text (CSV/Parquet) may still carry a re-encoded wire;
/// byte-exactness depends on the acquisition path, not on `Some(wire)`.
fn raws_from_rows(rows: Vec<RawRow>) -> Result<Vec<Box<RawValue>>, RecordedTraceError> {
    rows.into_iter()
        .map(|row| match row.wire {
            Some(wire) => serde_json::from_slice(&wire).map_err(|error| {
                RecordedTraceError(format!(
                    "{}: retained wire bytes are not valid JSON: {error}",
                    row.origin
                ))
            }),
            None => Ok(raw_from_value(&row.value)),
        })
        .collect()
}

/// Re-serialize an in-memory [`Value`] into an opaque raw JSON token.
#[expect(
    clippy::expect_used,
    reason = "invariant: an in-memory `Value` has string keys and always serializes"
)]
fn raw_from_value(value: &Value) -> Box<RawValue> {
    serde_json::value::to_raw_value(value)
        .expect("serializing an in-memory Value into raw JSON cannot fail")
}

fn parse_whole_json_raw(bytes: &[u8], label: &str) -> Result<Box<RawValue>, RecordedTraceError> {
    serde_json::from_slice(bytes)
        .map_err(|error| RecordedTraceError(format!("{label}: invalid JSON: {error}")))
}

fn parse_json_lines(bytes: &[u8], label: &str) -> Result<Vec<Value>, RecordedTraceError> {
    parse_json_lines_from_slice(bytes, label)
}

fn parse_json_lines_raw(
    bytes: &[u8],
    label: &str,
) -> Result<Vec<Box<RawValue>>, RecordedTraceError> {
    parse_json_lines_from_slice(bytes, label)
}

/// Stream one WEKA file into raw documents.
///
/// A WEKA file is either one trace as a whole JSON document (possibly
/// pretty-printed across many lines) or a JSONL corpus with one trace per line.
/// The JSONL shape — the published `semianalysisai/cc-traces-weka-*`
/// `traces.jsonl` is multi-gigabyte — is framed by the same `read_until` +
/// `from_slice` line reader the gzip and Dynamo paths use. That reader frames
/// with `memchr` and scans each line once; a [`serde_json::StreamDeserializer`]
/// over a reader instead routes every byte through `IoRead`, which appends to
/// its raw buffer one byte at a time, and that per-byte path is what made the
/// document acquisition the dominant term of a WEKA graph load.
///
/// Only a whole (possibly pretty-printed) document fails the line reader, so
/// that shape is re-read and parsed as one value. When it also fails, the line
/// diagnostic is the real one. Streaming keeps a corpus-scale source from being
/// held twice: buffering it whole would retain a second copy of the entire
/// corpus alongside the raw documents this function returns.
///
/// Diagnostics match the line-delimited path: a malformed value reports its
/// 1-based line ordinal as `invalid JSON line N`.
fn read_weka_file_documents(
    path: &Path,
    label: &str,
) -> Result<Vec<Box<RawValue>>, RecordedTraceError> {
    let file = File::open(path).map_err(|error| source_error(path, error))?;
    match parse_json_lines_from(BufReader::new(file), label) {
        Ok(values) => Ok(values),
        Err(line_error) => {
            let bytes = fs::read(path).map_err(|error| source_error(path, error))?;
            match serde_json::from_slice::<Box<RawValue>>(&bytes) {
                Ok(value) => Ok(vec![value]),
                Err(_) => Err(line_error),
            }
        }
    }
}

/// Decode one JSONL line, preserving the explicit non-UTF-8 diagnostic.
///
/// The line is decoded from bytes rather than through `str`, so the common path
/// pays no separate whole-line UTF-8 validation pass — `serde_json` validates
/// UTF-8 only where a JSON string actually requires it. A line that fails to
/// decode is re-checked for UTF-8 validity so a non-UTF-8 source keeps its
/// dedicated message instead of a generic syntax error.
fn decode_json_line<T: DeserializeOwned>(
    line: &[u8],
    label: &str,
    number: usize,
) -> Result<T, RecordedTraceError> {
    serde_json::from_slice(line).map_err(|error| match std::str::from_utf8(line) {
        Err(error) => RecordedTraceError(format!("{label}: not valid UTF-8 JSONL: {error}")),
        Ok(_) => RecordedTraceError(format!("{label}: invalid JSON line {number}: {error}")),
    })
}

/// Split an in-memory JSONL buffer into one decoded value per non-empty line.
///
/// JSONL escapes interior newlines, so a raw `\n` split is a safe record
/// boundary. Both in-memory callers (the WEKA/Dynamo `T = Box<RawValue>` paths
/// and the `aiperf_trace` `T = Value` path) use this directly: splitting the
/// existing buffer avoids the per-line copy into a read buffer that
/// [`parse_json_lines_from`] performs for streamed (file/gzip) input. Only
/// [`read_json_lines_raw`] still streams.
fn parse_json_lines_from_slice<T: DeserializeOwned>(
    bytes: &[u8],
    label: &str,
) -> Result<Vec<T>, RecordedTraceError> {
    // A JSONL corpus is never a single record; a modest capacity hint removes
    // the first few reallocations without guessing at a huge over-allocation.
    let mut values = Vec::with_capacity(64);
    for (index, raw_line) in bytes.split(|&byte| byte == b'\n').enumerate() {
        if raw_line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        values.push(decode_json_line(raw_line, label, index + 1)?);
    }
    Ok(values)
}

/// Streaming JSONL line reader deserializing each non-blank line into `T`.
///
/// Only streamed sources (files and gzip members) reach this; in-memory buffers
/// split directly in [`parse_json_lines_from_slice`]. The Dynamo and gzip-WEKA
/// paths use `T = Box<RawValue>` to capture each record as untouched raw JSON
/// text so wide hash tokens survive before any `f64` coercion.
fn parse_json_lines_from<T: DeserializeOwned>(
    mut reader: impl BufRead,
    label: &str,
) -> Result<Vec<T>, RecordedTraceError> {
    let mut values = Vec::with_capacity(64);
    let mut buffer = Vec::with_capacity(256);
    let mut index = 0_usize;
    loop {
        buffer.clear();
        let read = reader.read_until(b'\n', &mut buffer).map_err(|error| {
            RecordedTraceError(format!(
                "{label}: truncated, corrupt, or unreadable JSONL stream: {error}"
            ))
        })?;
        if read == 0 {
            break;
        }
        index += 1;
        if buffer.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let value: T = decode_json_line(&buffer, label, index)?;
        values.push(value);
    }
    Ok(values)
}

fn read_json_lines_raw(path: &Path) -> Result<Vec<Box<RawValue>>, RecordedTraceError> {
    let file = File::open(path).map_err(|error| source_error(path, error))?;
    let label = path.display().to_string();
    if path
        .extension()
        .and_then(|value| value.to_str())
        .is_some_and(|value| value.eq_ignore_ascii_case("gz"))
    {
        return parse_json_lines_from(BufReader::new(MultiGzDecoder::new(file)), &label);
    }
    parse_json_lines_from(BufReader::new(file), &label)
}

/// The ordered `.json` files the WEKA / `aiperf.trace.v1` directory loaders read
/// from `path`, sorted lexicographically (the loaders' own `paths.sort()` order),
/// filtered to case-insensitive `.json` files (non-recursive, matching
/// [`fs::read_dir`]). `kind` names the format for the empty-directory error. This
/// is the single source of truth for the directory read set: both the loaders
/// above and the cross-host shipping enumerator ([`enumerate_recorded_trace_files`])
/// call it, so the shipped file set can never diverge from the read set.
fn json_documents_in_dir(path: &Path, kind: &str) -> Result<Vec<PathBuf>, RecordedTraceError> {
    let mut paths = fs::read_dir(path)
        .map_err(|error| source_error(path, error))?
        .map(|entry| entry.map_err(|error| source_error(path, error)))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|entry| entry.path())
        .filter(|candidate| {
            candidate.is_file()
                && candidate
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|value| value.eq_ignore_ascii_case("json"))
        })
        .collect::<Vec<_>>();
    paths.sort();
    if paths.is_empty() {
        return Err(RecordedTraceError(format!(
            "{}: {kind} directory contains no .json files",
            path.display()
        )));
    }
    Ok(paths)
}

/// The on-disk layout a recorded-trace `path` resolves to. Governs how the
/// cross-host worker group rewrites `datasets/0.path` after reconstructing the shipped
/// files: a [`File`](Self::File) or [`SegmentedPrefix`](Self::SegmentedPrefix)
/// points `path` back at a single (re-globbed) stem, while a
/// [`Directory`](Self::Directory) points it at the reconstructed directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordedTracePathKind {
    /// A single recorded-trace file.
    File,
    /// A directory the loader enumerates (WEKA/aiperf `.json`; Dynamo
    /// `.jsonl`/`.jsonl.gz`).
    Directory,
    /// A segmented-prefix stem (`parent/prefix`) whose `prefix.NNNNNN.jsonl.gz`
    /// shards live beside it (Dynamo only).
    SegmentedPrefix,
}

/// The exact ordered on-disk file set the recorded-trace loader for `format`
/// reads for a `Path` source, plus the layout kind and the original path's file
/// name. This is the shipping counterpart to the loaders in this module; it
/// reuses their own enumeration (`json_documents_in_dir` /
/// `discover_dynamo_segments`), so the set the controller ships is byte-for-byte
/// the set a 1-worker-group run reads (no over/under-ship).
///
/// `format` must be one of the supported graph source formats:
/// - `weka_trace` / `aiperf_trace`: a single file, or a directory of `.json`
///   files (see `load_weka_documents` / `load_aiperf_documents`);
/// - `dynamo_trace`: a single file, a directory of `.jsonl`/`.jsonl.gz`, or a
///   segmented-prefix stem (see `discover_dynamo_segments`);
/// - `dag_jsonl` / `conditional_graph` / `tracelab`: a single file ONLY — their
///   readers consume exactly one path, so a directory/prefix is rejected here.
///
/// Fails closed on a missing path, an empty directory, an unmatched prefix, or an
/// unsupported format — the same errors the loader would raise, surfaced before
/// the run launches worker groups.
pub fn enumerate_recorded_trace_files(
    format: &str,
    path: &Path,
) -> Result<(RecordedTracePathKind, String, Vec<PathBuf>), RecordedTraceError> {
    let base_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or_else(|| {
            RecordedTraceError(format!("{}: trace path has no file name", path.display()))
        })?
        .to_owned();
    match format {
        "weka_trace" | "aiperf_trace" => {
            let kind = if format == "weka_trace" {
                "WEKA trace"
            } else {
                "aiperf.trace.v1"
            };
            if path.is_dir() {
                Ok((
                    RecordedTracePathKind::Directory,
                    base_name,
                    json_documents_in_dir(path, kind)?,
                ))
            } else if path.is_file() {
                Ok((
                    RecordedTracePathKind::File,
                    base_name,
                    vec![path.to_path_buf()],
                ))
            } else {
                Err(RecordedTraceError(format!(
                    "{}: {kind} path is not a file or directory",
                    path.display()
                )))
            }
        }
        "dynamo_trace" => {
            let kind = if path.is_file() {
                RecordedTracePathKind::File
            } else if path.is_dir() {
                RecordedTracePathKind::Directory
            } else {
                RecordedTracePathKind::SegmentedPrefix
            };
            // `discover_dynamo_segments` owns all three shapes and fails closed on
            // a missing path / empty dir / unmatched prefix.
            Ok((kind, base_name, discover_dynamo_segments(path)?))
        }
        "dag_jsonl" | "conditional_graph" | "tracelab" => {
            if path.is_file() {
                Ok((
                    RecordedTracePathKind::File,
                    base_name,
                    vec![path.to_path_buf()],
                ))
            } else {
                Err(RecordedTraceError(format!(
                    "{}: {format} reads a single file; a directory or segmented-prefix path is \
                     not supported",
                    path.display()
                )))
            }
        }
        other => Err(RecordedTraceError(format!(
            "{other:?}: not a directory/prefix-capable recorded graph trace format"
        ))),
    }
}

pub(crate) fn discover_dynamo_segments(path: &Path) -> Result<Vec<PathBuf>, RecordedTraceError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if path.is_dir() {
        let mut paths = fs::read_dir(path)
            .map_err(|error| source_error(path, error))?
            .map(|entry| entry.map_err(|error| source_error(path, error)))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(|entry| entry.path())
            .filter(|candidate| {
                let name = candidate
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or_default();
                candidate.is_file() && (name.ends_with(".jsonl") || name.ends_with(".jsonl.gz"))
            })
            .collect::<Vec<_>>();
        paths.sort_by_key(|candidate| segment_sort_key(candidate));
        if paths.is_empty() {
            return Err(RecordedTraceError(format!(
                "{}: no .jsonl or .jsonl.gz files in directory",
                path.display()
            )));
        }
        return Ok(paths);
    }

    let parent = path
        .parent()
        .filter(|parent| parent.is_dir())
        .ok_or_else(|| {
            RecordedTraceError(format!(
                "{}: not a file or directory, and parent is not a directory",
                path.display()
            ))
        })?;
    let mut prefix = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_string();
    for suffix in [".jsonl.gz", ".jsonl"] {
        if let Some(stripped) = prefix.strip_suffix(suffix) {
            prefix = stripped.to_string();
            break;
        }
    }
    let mut paths = fs::read_dir(parent)
        .map_err(|error| source_error(parent, error))?
        .map(|entry| entry.map_err(|error| source_error(parent, error)))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|entry| entry.path())
        .filter(|candidate| {
            candidate
                .file_name()
                .and_then(|value| value.to_str())
                .and_then(parse_segment_name)
                .is_some_and(|(candidate_prefix, _)| candidate_prefix == prefix)
        })
        .collect::<Vec<_>>();
    paths.sort_by_key(|candidate| {
        candidate
            .file_name()
            .and_then(|value| value.to_str())
            .and_then(parse_segment_name)
            .map(|(_, index)| index)
            .unwrap_or(u64::MAX)
    });
    if paths.is_empty() {
        return Err(RecordedTraceError(format!(
            "{}: no matching segments found ({prefix}.*.jsonl.gz)",
            path.display()
        )));
    }
    Ok(paths)
}

fn segment_sort_key(path: &Path) -> (String, i128) {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_default();
    parse_segment_name(name)
        .map(|(prefix, index)| (prefix.to_string(), i128::from(index)))
        .unwrap_or_else(|| (name.to_string(), -1))
}

fn parse_segment_name(name: &str) -> Option<(&str, u64)> {
    let stem = name.strip_suffix(".jsonl.gz")?;
    let (prefix, index) = stem.rsplit_once('.')?;
    if prefix.is_empty() || index.len() < 6 || !index.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some((prefix, index.parse().ok()?))
}

fn source_error(path: &Path, error: std::io::Error) -> RecordedTraceError {
    RecordedTraceError(format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use crate::dataset::loader::RowOrigin;
    use bytes::Bytes;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use serde_json::json;

    use super::*;

    fn gzip_member(lines: &[Value]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        for line in lines {
            encoder
                .write_all(&serde_json::to_vec(line).unwrap())
                .unwrap();
            encoder.write_all(b"\n").unwrap();
        }
        encoder.finish().unwrap()
    }

    #[test]
    fn segmented_names_sort_numerically_across_width_rollover() {
        let mut paths = [
            PathBuf::from("trace.1000000.jsonl.gz"),
            PathBuf::from("trace.999999.jsonl.gz"),
        ];
        paths.sort_by_key(|path| segment_sort_key(path));
        assert_eq!(paths[0], PathBuf::from("trace.999999.jsonl.gz"));
    }

    #[test]
    fn explicit_gzip_reads_every_concatenated_member_and_sink_envelope() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.JSONL.GZ");
        let first = gzip_member(&[
            json!({"verification": "trace-s3-uploader"}),
            json!({"timestamp": 7, "event": {"schema": "dynamo.request.trace.v1", "event_type": "request_end", "event_time_unix_ms": 1}}),
        ]);
        let second = gzip_member(&[json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": 2
        })]);
        let mut bytes = first;
        bytes.extend(second);
        fs::write(&path, bytes).unwrap();

        let raws = read_json_lines_raw(&path).unwrap();
        let values = raws
            .iter()
            .map(|raw| serde_json::from_str::<Value>(raw.get()).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 3);
        assert_eq!(values[0]["verification"], "trace-s3-uploader");
        assert_eq!(values[1]["event"]["event_time_unix_ms"], 1);
        assert_eq!(values[2]["event_time_unix_ms"], 2);
    }

    #[test]
    fn directory_and_nonexistent_prefix_follow_python_discovery_order() {
        let directory = tempfile::tempdir().unwrap();
        for name in [
            "trace.1000000.jsonl.gz",
            "trace.999999.jsonl.gz",
            "other.jsonl",
            "ignored.JSONL.GZ",
        ] {
            fs::write(directory.path().join(name), b"\n").unwrap();
        }
        let discovered = discover_dynamo_segments(directory.path()).unwrap();
        let names = discovered
            .iter()
            .map(|path| path.file_name().unwrap().to_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                "other.jsonl",
                "trace.999999.jsonl.gz",
                "trace.1000000.jsonl.gz"
            ]
        );

        let prefix = directory.path().join("trace.jsonl.gz");
        let discovered = discover_dynamo_segments(&prefix).unwrap();
        let names = discovered
            .iter()
            .map(|path| path.file_name().unwrap().to_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(names, ["trace.999999.jsonl.gz", "trace.1000000.jsonl.gz"]);
        assert!(parse_segment_name(".000000.jsonl.gz").is_none());
    }

    #[test]
    fn enumerate_single_file_returns_just_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("trace.jsonl");
        fs::write(&file, b"{}\n").unwrap();
        for format in [
            "weka_trace",
            "aiperf_trace",
            "dynamo_trace",
            "dag_jsonl",
            "conditional_graph",
            "tracelab",
        ] {
            let (kind, base, files) = enumerate_recorded_trace_files(format, &file).unwrap();
            assert_eq!(kind, RecordedTracePathKind::File, "{format}");
            assert_eq!(base, "trace.jsonl", "{format}");
            assert_eq!(files, vec![file.clone()], "{format}");
        }
    }

    #[test]
    fn enumerate_weka_directory_matches_loader_json_read_set() {
        let dir = tempfile::tempdir().unwrap();
        // The loader reads only .json (case-insensitive), non-recursive, sorted.
        for name in ["b.json", "a.json", "c.JSON"] {
            fs::write(dir.path().join(name), b"{}").unwrap();
        }
        fs::write(dir.path().join("ignored.txt"), b"x").unwrap();
        let nested = dir.path().join("sub");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("deep.json"), b"{}").unwrap();

        let (kind, _base, files) =
            enumerate_recorded_trace_files("weka_trace", dir.path()).unwrap();
        assert_eq!(kind, RecordedTracePathKind::Directory);
        let names = files
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        // Sorted lexicographically; the nested dir and non-json are excluded (the
        // loader is non-recursive and .json-only) — exactly the loader's read set.
        assert_eq!(names, ["a.json", "b.json", "c.JSON"]);
    }

    #[test]
    fn enumerate_dynamo_directory_and_prefix_match_discovery_order() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "trace.1000000.jsonl.gz",
            "trace.999999.jsonl.gz",
            "other.jsonl",
        ] {
            fs::write(dir.path().join(name), b"\n").unwrap();
        }
        let (dir_kind, _b, dir_files) =
            enumerate_recorded_trace_files("dynamo_trace", dir.path()).unwrap();
        assert_eq!(dir_kind, RecordedTracePathKind::Directory);
        assert_eq!(
            dir_files,
            discover_dynamo_segments(dir.path()).unwrap(),
            "directory enumeration must equal the loader's discovery"
        );

        let prefix = dir.path().join("trace.jsonl.gz");
        let (prefix_kind, base, prefix_files) =
            enumerate_recorded_trace_files("dynamo_trace", &prefix).unwrap();
        assert_eq!(prefix_kind, RecordedTracePathKind::SegmentedPrefix);
        assert_eq!(base, "trace.jsonl.gz");
        let names = prefix_files
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(names, ["trace.999999.jsonl.gz", "trace.1000000.jsonl.gz"]);
    }

    #[test]
    fn enumerate_rejects_single_file_directories_and_missing_paths() {
        let dir = tempfile::tempdir().unwrap();
        for format in ["dag_jsonl", "conditional_graph", "tracelab"] {
            assert!(enumerate_recorded_trace_files(format, dir.path()).is_err());
        }
        // A missing path fails closed for every format.
        let missing = dir.path().join("nope");
        for format in [
            "weka_trace",
            "aiperf_trace",
            "dynamo_trace",
            "dag_jsonl",
            "conditional_graph",
            "tracelab",
        ] {
            assert!(
                enumerate_recorded_trace_files(format, &missing).is_err(),
                "{format} missing path must fail closed"
            );
        }
        // An empty WEKA directory fails closed (no .json files).
        assert!(enumerate_recorded_trace_files("weka_trace", dir.path()).is_err());
    }

    #[test]
    fn corrupt_gzip_fails_with_source_context() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.jsonl.gz");
        fs::write(&path, b"not gzip").unwrap();
        let error = read_json_lines_raw(&path).unwrap_err().to_string();
        assert!(error.contains("trace.jsonl.gz"));
        assert!(error.contains("corrupt") || error.contains("unreadable"));
    }

    /// A hash id above `u64::MAX` whose decimal digits `f64` cannot represent
    /// exactly (the `scalar::hash_i128_from_raw_text` doc example).
    const WIDE_HASH_TEXT: &str = "184467440737095516170";

    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(future)
    }

    fn weka_document(id: &str) -> String {
        format!(
            r#"{{"id":"{id}","models":["m"],"block_size":8,"hash_id_scope":"local","requests":[],"hash_ids":[{WIDE_HASH_TEXT}]}}"#
        )
    }

    /// A corpus-scale WEKA file is streamed, not buffered whole: every JSONL
    /// record is returned, in order, with its exact wide-hash text intact.
    ///
    /// This fails for a loader that treats the file as one whole document
    /// (one returned value) and for one that re-frames a pretty-printed
    /// document as lines.
    #[test]
    fn weka_file_path_streams_every_jsonl_record() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        let ids = ["t0", "t1", "t2", "t3"];
        let body = ids
            .iter()
            .map(|id| weka_document(id))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&path, format!("{body}\n")).unwrap();

        let documents = read_weka_file_documents(&path, "traces.jsonl").unwrap();
        assert_eq!(documents.len(), ids.len());
        for (document, id) in documents.iter().zip(ids) {
            let value: Value = serde_json::from_str(document.get()).unwrap();
            assert_eq!(value["id"], id);
            assert!(
                document.get().contains(WIDE_HASH_TEXT),
                "streamed raw text must keep every wide hash digit: {}",
                document.get()
            );
        }
    }

    /// A single pretty-printed whole document is one record, not one record per
    /// physical line.
    #[test]
    fn weka_file_path_reads_a_pretty_printed_whole_document() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.json");
        let value: Value = serde_json::from_str(&weka_document("solo")).unwrap();
        fs::write(&path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();

        let documents = read_weka_file_documents(&path, "trace.json").unwrap();
        assert_eq!(documents.len(), 1);
        let decoded: Value = serde_json::from_str(documents[0].get()).unwrap();
        assert_eq!(decoded["id"], "solo");
    }

    /// A malformed record keeps the line-numbered diagnostic the line-delimited
    /// path produced, so a corpus failure still names the offending record.
    #[test]
    fn weka_file_path_reports_the_malformed_record_ordinal() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        let body = format!(
            "{}\n{}\n{{\"id\":",
            weka_document("t0"),
            weka_document("t1")
        );
        fs::write(&path, body).unwrap();

        let error = read_weka_file_documents(&path, "traces.jsonl")
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid JSON line 3"), "{error}");
    }

    /// The bytes-first line decoder keeps the explicit non-UTF-8 diagnostic
    /// instead of collapsing it into a generic syntax error.
    #[test]
    fn jsonl_line_decoding_preserves_the_non_utf8_diagnostic() {
        let error = decode_json_line::<Value>(&[0xff, 0xfe, b'{'], "corpus", 2)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not valid UTF-8 JSONL"), "{error}");
    }

    /// A valid-UTF-8 line with broken JSON reports its 1-based line number.
    #[test]
    fn jsonl_line_decoding_reports_the_line_number() {
        let error = decode_json_line::<Value>(br#"{"id":"#, "corpus", 7)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid JSON line 7"), "{error}");
        assert!(!error.contains("not valid UTF-8"), "{error}");
    }

    /// The public file loader reaches the streaming path end to end.
    #[test]
    fn load_weka_documents_streams_a_local_jsonl_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        fs::write(
            &path,
            format!("{}\n{}\n", weka_document("a"), weka_document("b")),
        )
        .unwrap();

        let documents = block_on(load_weka_documents(&LoadConfig::new(DatasetSource::Path(
            path,
        ))))
        .unwrap();
        assert_eq!(documents.len(), 2);
        assert!(documents[0].raw.get().contains(WIDE_HASH_TEXT));
    }

    fn remote_row(authored: &str) -> RawRow {
        RawRow {
            source_scope: None,
            value: serde_json::from_str(authored).unwrap(),
            wire: Some(Bytes::copy_from_slice(authored.as_bytes())),
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index: 0 },
        }
    }

    #[test]
    fn remote_rows_prefer_exact_wide_hash_wire_over_rounded_value() {
        let authored = format!(r#"{{"hash_ids":[{WIDE_HASH_TEXT}]}}"#);
        let row = remote_row(&authored);
        // The decoded value rounds the wide id through f64; the retained wire
        // bytes must win so the raw-text hash parser sees every digit. Pinning
        // the reserialized difference keeps the preference from regressing.
        let reserialized = raw_from_value(&row.value);
        assert!(
            !reserialized.get().contains(WIDE_HASH_TEXT),
            "the f64-rounded value must not be the exact-bytes source: {}",
            reserialized.get()
        );

        let raws = raws_from_rows(vec![row]).unwrap();
        assert_eq!(raws.len(), 1);
        assert_eq!(raws[0].get(), authored);
    }

    #[test]
    fn remote_rows_without_wire_fall_back_to_value_reserialize() {
        let row = RawRow {
            source_scope: None,
            value: json!({"hash_ids": [7]}),
            wire: None,
            ..remote_row(r#"{"hash_ids":[7]}"#)
        };
        let raws = raws_from_rows(vec![row]).unwrap();
        assert_eq!(raws[0].get(), r#"{"hash_ids":[7]}"#);
    }

    #[test]
    fn value_fallback_preserves_exactly_representable_wide_integers() {
        // The fallback is honest, not blanket-lossy: 10^21 exceeds u64::MAX but
        // is exactly representable as f64 and re-expands from "1e21" to the
        // identical integer, so no claim may assert every wide token corrupts.
        let exactly_representable = "1000000000000000000000";
        let value: Value = serde_json::from_str(exactly_representable).unwrap();
        let raw = raw_from_value(&value);
        assert_eq!(
            crate::graph::recorded_trace::scalar::hash_i128_from_raw_text(raw.get()),
            Some(exactly_representable.parse::<i128>().unwrap())
        );
        // The non-representable wide id corrupts through the same path, which
        // is why the wire preference exists.
        let rounded: Value = serde_json::from_str(WIDE_HASH_TEXT).unwrap();
        let rounded_raw = raw_from_value(&rounded);
        assert_ne!(
            crate::graph::recorded_trace::scalar::hash_i128_from_raw_text(rounded_raw.get()),
            Some(WIDE_HASH_TEXT.parse::<i128>().unwrap())
        );
    }

    /// A fetcher that serves one fixed body: the remote row loader under test
    /// (`load_raw_rows`) consumes `config.fetcher` for URL sources.
    struct StaticFetcher {
        body: Bytes,
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for StaticFetcher {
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

    /// The raw-document acquisition produces byte-identical documents to the
    /// row acquisition.
    ///
    /// This is the compiled-graph identity claim at its source: the WEKA
    /// compiler consumes only these tokens, so identical bytes plus the same
    /// compiler is the same graph. The row path builds a `Value` per row and
    /// re-parses the retained wire; the document path keeps the wire directly.
    #[test]
    fn raw_document_acquisition_matches_the_row_acquisition_byte_for_byte() {
        let body = Bytes::from(format!(
            "{{\"id\":\"t0\",\"models\":[\"m\"],\"block_size\":8,\"hash_id_scope\":\"local\",\"requests\":[],\"hash_ids\":[{WIDE_HASH_TEXT}]}}\n\
             {{\"id\":\"t1\",\"models\":[\"m2\"],\"block_size\":16,\"hash_id_scope\":\"global\",\"requests\":[],\"hash_ids\":[1,2]}}\n"
        ));
        let mut config = LoadConfig::new(DatasetSource::Url(
            "https://example.invalid/traces.jsonl".to_owned(),
        ));
        config.fetcher = std::sync::Arc::new(StaticFetcher { body });

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let from_rows = raws_from_rows(runtime.block_on(load_raw_rows(&config)).unwrap()).unwrap();
        let from_documents = runtime.block_on(load_weka_documents(&config)).unwrap();

        assert_eq!(from_rows.len(), from_documents.len());
        for (row, document) in from_rows.iter().zip(&from_documents) {
            assert_eq!(
                row.get(),
                document.raw.get(),
                "the raw-document acquisition must not change a single authored byte"
            );
        }
    }

    /// End-to-end through the remote acquisition arm: a URL-served WEKA JSONL
    /// corpus keeps its exact authored bytes into the raw documents the
    /// compiler parses, wide hash digits included.
    #[test]
    fn remote_url_weka_source_preserves_exact_wide_hash_text() {
        let body = Bytes::from(format!(
            "{{\"id\":\"t1\",\"models\":[\"m\"],\"block_size\":8,\"hash_id_scope\":\"local\",\"requests\":[],\"hash_ids\":[{WIDE_HASH_TEXT}]}}\n"
        ));
        let mut config = LoadConfig::new(DatasetSource::Url(
            "https://example.invalid/traces.jsonl".to_owned(),
        ));
        config.fetcher = std::sync::Arc::new(StaticFetcher { body });

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let documents = runtime.block_on(load_weka_documents(&config)).unwrap();
        assert_eq!(documents.len(), 1);
        assert!(
            documents[0].raw.get().contains(WIDE_HASH_TEXT),
            "remote wire text must keep every wide hash digit: {}",
            documents[0].raw.get()
        );
        // The schema's raw-text hash parser recovers the exact i128 from the
        // preserved bytes, while the decoded `Value` view rounds through f64.
        #[derive(serde::Deserialize)]
        struct RawHashes {
            hash_ids: Vec<Box<RawValue>>,
        }
        let parsed: RawHashes = serde_json::from_str(documents[0].raw.get()).unwrap();
        assert_eq!(
            crate::graph::recorded_trace::scalar::hash_i128_from_raw_text(parsed.hash_ids[0].get()),
            Some(184467440737095516170_i128)
        );
    }

    /// The raw-document acquisition keeps a document a `Value` decode rejects.
    ///
    /// `1e400` is outside `f64` range, so a per-row `Value` decode would fail
    /// the whole load on it; the raw framing validates numbers lexically and
    /// keeps the document. The WEKA schema re-decodes it with the normal budget
    /// and reports the failure, which is what makes the weaker seam sound.
    #[test]
    fn remote_url_weka_source_frames_a_document_the_value_decode_rejects() {
        let body = Bytes::from(
            "{\"id\":\"t1\",\"models\":[\"m\"],\"block_size\":1e400,\
             \"hash_id_scope\":\"local\",\"requests\":[]}\n",
        );
        let mut config = LoadConfig::new(DatasetSource::Url(
            "https://example.invalid/traces.jsonl".to_owned(),
        ));
        config.fetcher = std::sync::Arc::new(StaticFetcher { body });

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let documents = runtime.block_on(load_weka_documents(&config)).unwrap();
        assert_eq!(documents.len(), 1);
        assert!(
            documents[0].raw.get().contains("1e400"),
            "the authored bytes must survive acquisition verbatim: {}",
            documents[0].raw.get()
        );
    }
}
