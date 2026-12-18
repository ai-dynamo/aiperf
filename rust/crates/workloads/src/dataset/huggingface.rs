// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face dataset acquisition, coordinate resolution, and schema detection.

pub mod hf_detect;
pub mod jsonl_source;

use std::collections::VecDeque;

use aiperf_core::tokenizers::hugging_face_offline;
use bytes::Bytes;
use futures::StreamExt;
use parquet::file::reader::{FileReader, SerializedFileReader};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::dataset::error::{DatasetError, DownloadError, Result};
use crate::dataset::loader::file::read_plain_file;
use crate::dataset::loader::{
    AcquisitionPolicy, DatasetSource, HfAcquisitionRoute, JsonlFraming, LoadConfig, RawDocument,
    RawRow, RowCapOutcome, RowOrigin, TypedRowDecoder, WireRetention, jsonl_rows_capped,
    trim_jsonl_line, wire_documents_from_owned_bytes,
};
// Only the typed-decoder tests name this payload type.
#[cfg(test)]
use crate::dataset::loader::TypedRowPayload;

/// Acquire rows that a raw-document consumer replays byte for byte.
///
/// Graph, trace, and DAG sources reconstruct authored JSON from
/// `RawRow::wire`; a `Value` round trip can round a wide id, so this entry
/// point retains each row's authored bytes.
pub async fn load_raw_rows(config: &LoadConfig) -> Result<Vec<RawRow>> {
    config.validate()?;
    load_public_rows_with(
        config,
        WireRetention::Retain,
        None,
        None,
        RowValueDecode::Build,
    )
    .await
}

/// Acquire source documents as exact authored bytes, without decoding a
/// [`Value`] tree per row.
///
/// [`load_raw_rows`] builds a `Value` for every row because a `RawRow` always
/// carries one. A raw-document consumer that replays authored bytes and never
/// reads the decoded value — `dag_jsonl` and the WEKA trace loader are the
/// cases today — pays that decode and then discards it. This entry point keeps
/// the same per-row authored bytes, but not the same source acceptance: the
/// line-delimited framing is deliberately weaker than a `Value` decode (see
/// below), and the Hugging Face Viewer route's per-row depth budget is
/// envelope-relative on [`RowValueDecode::Build`] and standalone on
/// [`RowValueDecode::Skip`]. It frames a
/// line-delimited body straight into [`RawDocument`]s: one syntax check per
/// line, no tree, and a zero-copy slice of the source buffer as each document's
/// wire.
///
/// The line-delimited framing is deliberately weaker than a `Value` decode at
/// this seam: `&RawValue` routes through serde_json's `ignore_value`, which
/// validates numbers lexically and never touches the recursion budget, so an
/// out-of-range number or nesting past the depth limit is accepted here where
/// a `Value` decode rejects it. That is sound only because every consumer
/// re-decodes the members it keeps — `dag_jsonl` validates `messages`, `tools`,
/// `raw_system`, `extra`, `extra_headers` and `request_parameters` through
/// `Value`-equivalent paths except that every duplicate entry in the two
/// string-valued objects must be a string (an overwritten non-string is
/// rejected, unlike `Value`'s last-key-wins acceptance). The WEKA loader's
/// `parse_trace` re-decodes the whole document — so nothing out of domain
/// reaches a program. A future
/// consumer that trusts these documents without re-decoding would be accepting
/// unvalidated input.
///
/// A path follows the row reader's extension dispatch: `.json` is a whole
/// document and keeps the validated container capture, every other path is
/// line-delimited and is framed wire-only. A byte or URL body that decodes
/// whole (a JSON array, a `{"data": [...]}` wrapper, or a single document)
/// still goes through [`rows_from_public_bytes`], whose whole-body `Value`
/// decode owns the container-shape acceptance rules; only the line-delimited
/// fallback skips the tree.
///
/// A Hugging Face source is route-dependent:
///
/// - the Dataset Viewer pager keeps the row text it already captured, and the
///   page-envelope gate (`FusedRowsPage`) applies only the lexical acceptance a
///   `&RawValue` capture has;
/// - the revision artifact reader's JSONL sub-route ([`read_jsonl_head`] with
///   [`RowValueDecode::Skip`]) trims each line and copies it into `wire` with
///   **no** `serde_json` call at all, so that sub-route performs no
///   acquisition-time validation whatsoever;
/// - a whole-document `.json` artifact shard is not streamed
///   ([`streams_through_hf_hub`] reports `false` for a path that is neither
///   JSONL nor Parquet), so it goes through [`rows_from_public_bytes`] and
///   keeps that reader's full `Value` container decode; a `.csv` shard
///   likewise goes through the CSV row reader.
///
/// The consumer's decode is therefore the sole syntax authority only on the
/// Hugging Face line-delimited sub-routes — the Viewer pager and the artifact
/// JSONL reader — exactly as it already is for the line-delimited framing
/// above. Parquet has no authored per-row text, so it keeps the decode and
/// re-encodes each row's projection as the wire.
///
/// Because the artifact JSONL reader makes no `serde_json` call, it also does
/// not produce `invalid_jsonl_line`'s truncated-cache-blob diagnostic (the
/// local cache path, the byte count, and the delete-and-re-run hint). That
/// reader's truncation authority is `verify_cached_size` /
/// `verify_cached_digest`, which refuses a short cached blob before it is
/// read; a truncation that slips past both surfaces as the consumer's syntax
/// error, naming the source coordinate the acquisition recorded.
pub async fn load_raw_documents(config: &LoadConfig) -> Result<Vec<RawDocument>> {
    config.validate()?;
    match &config.source {
        DatasetSource::Url(url) => {
            config.refuse_cache_only_url()?;
            let bytes = config
                .fetcher
                .fetch(url, url, config.bearer_token.as_deref())
                .await?;
            // The fetch must receive the authored URL. Every diagnostic built
            // from the body — the row origin pointer included — names the
            // source, so it takes the redacted label: an origin such as
            // `https://user:password@host/data#/0` would otherwise carry the
            // credentials past the caller's own redacted prefix.
            let label = config.source.redacted_label();
            // A tabular URL has no authored JSONL text; decode it through the
            // row reader, exactly as `rows_from_remote_bytes_with` does.
            if matches!(
                supported_tabular_extension(url),
                Some("parquet") | Some("csv")
            ) {
                return rows_from_remote_bytes_with(
                    bytes,
                    &label,
                    config.max_rows,
                    WireRetention::Retain,
                    None,
                )?
                .into_iter()
                .map(raw_document_from_row)
                .collect();
            }
            raw_documents_from_bytes(&bytes, &label, None, config.max_rows)
        }
        // A raw-document consumer replays each row's authored bytes and never
        // reads `RawRow::value`, so the Hugging Face acquisition skips the
        // per-row `Value` tree instead of building and discarding one. Both
        // acquisition routes are covered: the revision artifact reader trims
        // and copies each JSONL line, and the Dataset Viewer pager keeps the
        // row text it already captured. Neither line-delimited sub-route
        // validates a row at acquisition time — the artifact JSONL reader
        // makes no `serde_json` call at all, and the Viewer's page-envelope
        // gate is lexical — so the consumer's own decode is the sole syntax
        // authority there. A whole-document `.json` artifact shard is not
        // streamed and keeps the container reader's full `Value` decode. Every
        // consumer of this entry point re-decodes the documents it keeps,
        // which is what makes the weaker seam sound.
        DatasetSource::HuggingFace { .. } => load_hugging_face_raw_document_rows(config)
            .await?
            .into_iter()
            .map(raw_document_from_wire_only_row)
            .collect(),
        DatasetSource::Path(path) => {
            // A tabular source has no authored JSONL text; decode it through the
            // row reader and keep each row's rendered wire.
            if matches!(
                supported_tabular_extension(path.to_string_lossy().as_ref()),
                Some("parquet") | Some("csv")
            ) {
                return load_raw_rows(config)
                    .await?
                    .into_iter()
                    .map(raw_document_from_row)
                    .collect::<Result<Vec<_>>>();
            }
            let bytes = Bytes::from(read_plain_file(path)?);
            let label = path.display().to_string();
            // Match the row reader's own dispatch: a `.json` path is a whole
            // document and keeps the validated container capture; every other
            // path is line-delimited and is framed wire-only.
            let documents = if path.extension().and_then(|value| value.to_str()) == Some("json") {
                raw_documents_from_container(&bytes, &label)?
            } else {
                wire_documents_from_owned_bytes(&bytes, Some(path), JsonlFraming::Universal)?
            };
            Ok(truncate_documents(documents, config.max_rows))
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            raw_documents_from_bytes(bytes, "in-memory public dataset", None, config.max_rows)
        }
        DatasetSource::Inline(value) => raw_documents_from_inline(value),
    }
}

/// Acquire a Hugging Face source's rows for a raw-document consumer.
///
/// This is the single place the wire-only decode is chosen, so a test can
/// assert the rows it produces carry no `Value` tree — the observable
/// difference between [`RowValueDecode::Skip`] and [`RowValueDecode::Build`]
/// that `load_raw_documents` itself cannot expose (a [`RawDocument`] has no
/// `value`).
async fn load_hugging_face_raw_document_rows(config: &LoadConfig) -> Result<Vec<RawRow>> {
    load_public_rows_with(
        config,
        WireRetention::Retain,
        config.max_rows,
        None,
        RowValueDecode::Skip,
    )
    .await
}

/// Frame a byte body into raw documents, keeping whole-body container
/// acceptance and skipping the per-row `Value` decode for a JSONL body.
fn raw_documents_from_bytes(
    bytes: &Bytes,
    label: &str,
    path: Option<&std::path::Path>,
    max_rows: Option<usize>,
) -> Result<Vec<RawDocument>> {
    // A JSONL body fails this whole-body decode on its second record, so the
    // probe is cheap and the fallback never builds a tree.
    let documents = if serde_json::from_slice::<Value>(bytes).is_ok() {
        raw_documents_from_container(bytes, label)?
    } else {
        wire_documents_from_owned_bytes(bytes, path, JsonlFraming::Universal)?
    };
    Ok(truncate_documents(documents, max_rows))
}

/// Capture a whole-document body's rows through the validated container reader,
/// which owns the array / `data` wrapper / single-document acceptance rules.
fn raw_documents_from_container(bytes: &Bytes, label: &str) -> Result<Vec<RawDocument>> {
    rows_from_public_bytes(bytes, label, WireRetention::Retain, None)?
        .into_iter()
        .map(raw_document_from_row)
        .collect()
}

fn truncate_documents(documents: Vec<RawDocument>, max_rows: Option<usize>) -> Vec<RawDocument> {
    match max_rows {
        Some(cap) => documents.into_iter().take(cap).collect(),
        None => documents,
    }
}

/// Reuse a decoded row's authored bytes, re-encoding only when the source did
/// not retain them (a value-only row).
fn raw_document_from_row(row: RawRow) -> Result<RawDocument> {
    let wire = match row.wire {
        Some(wire) => wire,
        None => Bytes::from(serde_json::to_vec(&row.value)?),
    };
    Ok(RawDocument {
        wire,
        origin: row.origin,
    })
}

/// Whether an acquisition builds each row's decoded [`Value`].
///
/// A raw-document consumer replays [`RawRow::wire`] and never reads
/// [`RawRow::value`], so a tree built for it is pure overhead. [`Self::Skip`]
/// leaves `value` as [`Value::Null`] and requires the authored bytes, which the
/// consumer's own decoder then re-reads. That re-decode is what makes the
/// weaker framing sound. Where a capture does validate, it does so lexically
/// (`&RawValue` routes through serde_json's `ignore_value`), so a number out of
/// range or nesting past the depth limit is accepted here and rejected by the
/// consumer's full decode. The Hugging Face artifact reader ([`read_jsonl_head`])
/// does not even do that: with [`Self::Skip`] it trims and copies each line
/// with no `serde_json` call at all, so there the consumer's decode is the only
/// syntax check. A consumer that trusted these bytes without re-decoding would
/// be accepting unvalidated input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowValueDecode {
    /// Build the row's `Value` tree — the row reader's contract.
    Build,
    /// Skip the tree; `value` is [`Value::Null`] and `wire` is the row.
    Skip,
}

/// Convert a wire-only row into a raw document, failing closed when the
/// acquisition produced no authored bytes.
///
/// [`RowValueDecode::Skip`] is only meaningful when the row's content is its
/// wire, so a missing wire would otherwise yield a silently empty document.
///
/// Every acquisition path that can reach [`RowValueDecode::Skip`] forces wire
/// retention, so the `None` arm is unreachable today: the artifact reader and
/// the Viewer pager both retain the wire unconditionally under `Skip`, and the
/// whole-body fallback is called with [`WireRetention::Retain`]. It stays as a
/// fail-closed guard rather than an asserted invariant.
fn raw_document_from_wire_only_row(row: RawRow) -> Result<RawDocument> {
    match row.wire {
        Some(wire) => Ok(RawDocument {
            wire,
            origin: row.origin,
        }),
        None => Err(DatasetError::Validation(format!(
            "{}: a wire-only acquisition produced no authored bytes",
            row.origin
        ))),
    }
}

/// Raw documents from an in-memory value, matching the row reader's inline
/// shapes: an array is one document per element, an object carrying a `data`
/// array is one document per element of that array, and anything else is one
/// document.
fn raw_documents_from_inline(value: &Value) -> Result<Vec<RawDocument>> {
    if let Value::Object(object) = value
        && let Some(Value::Array(values)) = object.get("data")
    {
        return values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                Ok(RawDocument {
                    wire: Bytes::from(serde_json::to_vec(value)?),
                    origin: RowOrigin::JsonPointer {
                        path: None,
                        pointer: format!("inline data#/{index}"),
                    },
                })
            })
            .collect();
    }
    match value {
        Value::Array(values) => values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                Ok(RawDocument {
                    wire: Bytes::from(serde_json::to_vec(value)?),
                    origin: RowOrigin::Inline { index },
                })
            })
            .collect(),
        value => Ok(vec![RawDocument {
            wire: Bytes::from(serde_json::to_vec(value)?),
            origin: RowOrigin::Inline { index: 0 },
        }]),
    }
}

/// Acquire physical JSONL files and read boundaries without numeric decoding.
///
/// Revision selection, shared HF caching and fetcher admission use the same
/// owners as `load_raw_rows`. Other source formats and injected fetchers return
/// `None`. Consumers retain original batch bytes for source-sensitive schema and
/// numeric preparation before applying row selection or strict format validation.
pub async fn load_revision_jsonl_source(
    config: &LoadConfig,
) -> Result<Option<jsonl_source::JsonlSource>> {
    config.validate()?;
    let DatasetSource::HuggingFace {
        dataset,
        config: subset,
        split,
        max_rows,
        revision: Some(revision),
    } = &config.source
    else {
        return Ok(None);
    };
    if let Some(hub) = cache_only_hub(config, dataset)? {
        return cached_revision_jsonl_source(
            config, hub, dataset, subset, split, *max_rows, revision,
        )
        .await;
    }
    if !config.fetcher.allows_hf_hub_streaming() {
        return Ok(None);
    }
    let (commit, files, sizes) =
        resolve_hugging_face_revision_files(config, dataset, subset, split, *max_rows, revision)
            .await?;
    if files
        .iter()
        .any(|path| supported_tabular_extension(path) != Some("jsonl"))
    {
        return Ok(None);
    }
    let dataset = dataset.clone();
    let commit = commit.clone();
    let max_rows = *max_rows;
    let labels = files
        .iter()
        .map(|path| format!("hf://{dataset}@{commit}/{path}"))
        .collect::<Vec<_>>();
    // A blocking task publishes no value when it panics or is cancelled, so the
    // shard it had reached is recorded out of band and named in the error.
    let current = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let current_in_task = std::sync::Arc::clone(&current);
    let dataset_in_task = dataset.clone();
    let commit_in_task = commit.clone();
    let endpoint = config.acquisition.hf_endpoint().to_owned();
    tokio::task::spawn_blocking(move || {
        let sources = read_jsonl_shards(
            &endpoint,
            &dataset_in_task,
            &commit_in_task,
            &files,
            &sizes,
            Some(current_in_task.as_ref()),
        )?;
        Ok(Some(jsonl_source::JsonlSource {
            files: sources,
            max_rows,
        }))
    })
    .await
    .map_err(|error| {
        revision_source_task_error(
            &labels,
            current.load(std::sync::atomic::Ordering::SeqCst),
            format!("hf://{dataset}@{commit}"),
            error,
        )
    })?
}

/// Name of the shard-concurrency selector.
///
/// @env type: integer 1..4
/// @env default: const
/// @env description: Caps how many Hugging Face revision shard downloads run concurrently while a revision-pinned JSONL source is acquired as raw documents. `1` acquires shards serially; 2 to 4 lower the bound; an unset variable, a value above 4, or an unparsable value keeps the default of 4. The bound only ever lowers, so a run on metered or rate-limited egress can reduce concurrent requests without a rebuild and without exceeding the documented ceiling. Revision row reads use `AIPERF_DATASET_HF_SHARD_READ_CONCURRENCY` instead.
const SHARD_DOWNLOAD_CONCURRENCY_ENV: &str = "AIPERF_HF_SHARD_DOWNLOAD_CONCURRENCY";
/// Default and maximum shard downloads kept in flight while a revision source
/// is acquired.
///
/// Every shard is an independent network-and-disk download whose framed bytes
/// are retained until the whole source is built, so overlapping them shortens
/// acquisition without changing the retained framed bytes. The default is
/// deliberately small: concurrent shards compete for the same link and the
/// shared Hugging Face cache, and a handful of streams saturates a typical link
/// without multiplying cache contention. This bound owns only the revision JSONL
/// source acquisition ([`read_jsonl_shards`]); revision row reads use
/// `AIPERF_DATASET_HF_SHARD_READ_CONCURRENCY` instead.
/// `AIPERF_HF_SHARD_DOWNLOAD_CONCURRENCY` may lower it — `1` makes acquisition
/// serial — but never raise it.
const DEFAULT_HF_SHARD_DOWNLOAD_CONCURRENCY: usize = 4;

/// Shard downloads to keep in flight, from `AIPERF_HF_SHARD_DOWNLOAD_CONCURRENCY`.
///
/// Its only consumer is [`read_jsonl_shards`]: shard downloads dominate a
/// revision-pinned JSONL source and are independent, so a small window overlaps
/// them. The bound stays small because each in-flight shard pins a whole cached
/// file and competes for the same link and cache.
fn shard_download_concurrency() -> usize {
    match aiperf_core::env::read_raw(SHARD_DOWNLOAD_CONCURRENCY_ENV) {
        Ok(raw) => shard_download_concurrency_from(raw.as_deref()),
        Err(_) => DEFAULT_HF_SHARD_DOWNLOAD_CONCURRENCY,
    }
}

/// Resolve a selector value against the documented ceiling.
///
/// Only `1..=DEFAULT_HF_SHARD_DOWNLOAD_CONCURRENCY` is honoured; zero, a larger
/// value, and anything unparsable keep the default rather than silently
/// exceeding the documented bound or stalling acquisition.
fn shard_download_concurrency_from(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|concurrency| (1..=DEFAULT_HF_SHARD_DOWNLOAD_CONCURRENCY).contains(concurrency))
        .unwrap_or(DEFAULT_HF_SHARD_DOWNLOAD_CONCURRENCY)
}

/// Download and frame every shard, preserving resolved shard order.
///
/// Workers claim the next unclaimed index from a shared counter and publish the
/// framed file into that index's slot, so completion order never reaches the
/// output. The slots are collected in index order, which also makes the first
/// failing shard in source order the error the caller sees.
fn read_jsonl_shards(
    endpoint: &str,
    dataset: &str,
    commit: &str,
    files: &[String],
    sizes: &std::collections::BTreeMap<String, u64>,
    current: Option<&std::sync::atomic::AtomicUsize>,
) -> Result<Vec<jsonl_source::JsonlFile>> {
    let concurrency = files.len().clamp(1, shard_download_concurrency());
    // Only the concurrent path suppresses hf-hub's bar: a single shard and an
    // explicit serial selector both keep its progress.
    let progress = concurrency == 1;
    read_jsonl_shards_with(dataset, commit, files, concurrency, current, |path| {
        download_dataset_file_checked(
            endpoint,
            dataset,
            commit,
            path,
            sizes.get(path).copied(),
            progress,
        )
    })
}

/// [`read_jsonl_shards`] with the download step injected, so ordering,
/// concurrency, and error precedence are testable without a Hub.
fn read_jsonl_shards_with(
    dataset: &str,
    commit: &str,
    files: &[String],
    concurrency: usize,
    current: Option<&std::sync::atomic::AtomicUsize>,
    download: impl Fn(&str) -> Result<std::path::PathBuf> + Sync,
) -> Result<Vec<jsonl_source::JsonlFile>> {
    let shard_count = files.len();
    // One shard has nothing to overlap, and spawning a worker for it costs more
    // than the download it would run. Keep the single-shard acquisition on the
    // calling thread so it stays byte-for-byte the serial loop.
    if shard_count <= 1 {
        let mut framed = Vec::with_capacity(shard_count);
        for (index, path) in files.iter().enumerate() {
            if let Some(current) = current {
                current.store(index, std::sync::atomic::Ordering::SeqCst);
            }
            let label = format!("hf://{dataset}@{commit}/{path}");
            let local = download(path)?;
            let reader = std::io::BufReader::new(std::fs::File::open(local)?);
            framed.push(jsonl_source::JsonlFile::read(reader, label, index)?);
        }
        return Ok(framed);
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let first_failure = std::sync::atomic::AtomicUsize::new(shard_count);
    let slots: std::sync::Mutex<Vec<Option<Result<jsonl_source::JsonlFile>>>> =
        std::sync::Mutex::new((0..shard_count).map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..concurrency {
            scope.spawn(|| {
                loop {
                    // A failed shard stops new work; indices are claimed in
                    // increasing order, so every shard before the failure was
                    // already claimed and the first error in source order still
                    // wins.
                    if stop.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if index >= shard_count {
                        break;
                    }
                    if let Some(current) = current {
                        current.fetch_max(index, std::sync::atomic::Ordering::SeqCst);
                    }
                    let path = &files[index];
                    let label = format!("hf://{dataset}@{commit}/{path}");
                    let framed = (|| {
                        let local = download(path)?;
                        frame_jsonl_shard_if_needed(local, label, index, &first_failure)
                    })();
                    let framed = match framed {
                        Ok(Some(file)) => Ok(file),
                        Ok(None) => break,
                        Err(error) => {
                            first_failure.fetch_min(index, std::sync::atomic::Ordering::Release);
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                            Err(error)
                        }
                    };
                    slots.lock().unwrap_or_else(|poison| poison.into_inner())[index] = Some(framed);
                }
            });
        }
    });
    let slots = slots
        .into_inner()
        .unwrap_or_else(|poison| poison.into_inner());
    slots
        .into_iter()
        .map(|slot| {
            slot.unwrap_or_else(|| {
                Err(DatasetError::Cancelled(
                    aiperf_core::clock::cancellation::RunCancellationError(
                        "Hugging Face shard acquisition stopped before publication (internal AIPerf failure)",
                    ),
                ))
            })
        })
        .collect()
}

/// Skip framing a downloaded suffix once an earlier failure is known. Lower
/// indices must still be read so their own content errors retain precedence.
/// Scoped workers still join in-flight downloads; they cannot interrupt them.
fn frame_jsonl_shard_if_needed(
    local: std::path::PathBuf,
    label: String,
    index: usize,
    first_failure: &std::sync::atomic::AtomicUsize,
) -> Result<Option<jsonl_source::JsonlFile>> {
    if index > first_failure.load(std::sync::atomic::Ordering::Acquire) {
        return Ok(None);
    }
    let reader = std::io::BufReader::new(std::fs::File::open(local)?);
    Ok(Some(jsonl_source::JsonlFile::read(reader, label, index)?))
}

/// [`load_revision_jsonl_source`] served from the verified cache alone.
///
/// A revision with a non-JSONL shard returns `None`, exactly like the online
/// route; the caller's row fallback then reads it cache-only as well.
async fn cached_revision_jsonl_source(
    config: &LoadConfig,
    hub: &std::path::Path,
    dataset: &str,
    subset: &str,
    split: &str,
    max_rows: Option<usize>,
    revision: &str,
) -> Result<Option<jsonl_source::JsonlSource>> {
    let source = DatasetSource::HuggingFace {
        dataset: dataset.to_owned(),
        config: subset.to_owned(),
        split: split.to_owned(),
        max_rows,
        revision: Some(revision.to_owned()),
    };
    let hub = hub.to_path_buf();
    let fetcher = config.fetcher.clone();
    let endpoint = config.acquisition.hf_endpoint().to_owned();
    let dataset = dataset.to_owned();
    tokio::task::spawn_blocking(move || {
        let opened = cached_revision_plan(&endpoint, &hub, fetcher.as_ref(), &source)?;
        let cached = opened.revision;
        if cached
            .shards
            .iter()
            .any(|shard| supported_tabular_extension(&shard.path) != Some("jsonl"))
        {
            return Ok(None);
        }
        let mut sources = Vec::new();
        for (shard_index, (shard, length)) in
            cached.shards.into_iter().zip(opened.lengths).enumerate()
        {
            let label = format!("hf://{dataset}@{}/{}", cached.commit, shard.path);
            let file = open_cached_shard(
                &shard,
                length,
                &format!("{}: artifact {label}", opened.label),
            )?;
            let reader = std::io::BufReader::new(std::io::Read::take(file, length));
            sources.push(jsonl_source::JsonlFile::read(reader, label, shard_index)?);
        }
        Ok(Some(jsonl_source::JsonlSource {
            files: sources,
            max_rows,
        }))
    })
    .await
    .map_err(|error| {
        DatasetError::Validation(format!("cached dataset read task failed: {error}"))
    })?
}

/// Acquire rows for a public dataset format's composer.
///
/// Every public-format composer (sharegpt, accuracy, the benchmarks, the
/// `hf_*` family, exgentic, SPEED-Bench, `h_cua_perf`) reads only
/// `RawRow::value`, so this entry point releases each row's authored bytes. A
/// whole-file reader can then drop its source buffer when it returns instead of
/// pinning the whole corpus for the entire build. Consumers that replay the
/// authored bytes use [`load_raw_rows`] instead.
pub async fn load_public_rows(config: &LoadConfig) -> Result<Vec<RawRow>> {
    load_public_rows_with(
        config,
        WireRetention::Release,
        None,
        None,
        RowValueDecode::Build,
    )
    .await
}

/// [`load_public_rows`] that stops decoding at [`LoadConfig::max_rows`].
///
/// The registry truncates a loader's returned rows at the same cap before
/// composition, so for a loader that returns the source's rows unmodified this
/// is exactly that truncation with the tail never decoded.
///
/// A loader that *drops* rows before returning (the ASR loader skips absent or
/// over-long audio) must not treat the cap as a fixed bound on its input: a cap
/// applied once would change which rows survive the skip, not just how many.
/// Such a loader may still use this as a *growing window* — start at the cap,
/// re-read with a doubled cap, and skip the rows an earlier window already
/// classified, until the cap is met or the source is exhausted. The rows it
/// retains are then the same first-N survivors the uncapped read produces —
/// provided the source does not move between windows: an unpinned Dataset
/// Viewer `/rows` source serves the branch head, so a dataset updated mid-read
/// can change the prefix. Pages are cached keyed by the dataset revision the
/// first page reports (see [`rows_page_cache_key`]), which keeps a walk on one
/// revision but does not make a dataset that moves between two loads immutable.
/// Session-planned loaders never receive a cap.
///
/// The cap reaches the sources that currently decode the whole corpus and
/// truncate afterwards — a local Parquet/CSV/JSONL/JSON path and a remote URL.
/// A Hugging Face source applies the smaller of this cap and its own
/// `DatasetSource::HuggingFace` row cap.
pub async fn load_public_rows_capped(config: &LoadConfig) -> Result<Vec<RawRow>> {
    load_public_rows_with(
        config,
        WireRetention::Release,
        config.max_rows,
        None,
        RowValueDecode::Build,
    )
    .await
}

/// [`load_public_rows`] with a format's per-row typed decoder applied.
///
/// Every source branch — a URL body, a Hugging Face `/rows` page, a
/// revision-pinned file download, and a local JSONL/whole-document read —
/// offers each row's authored bytes to `decoder` before building a
/// `serde_json::Value` tree. A row the decoder declines keeps the generic
/// `Value` row, so a format's diagnostics are unchanged for every row its
/// typed shape cannot represent.
///
/// This is the entry point a public-format loader uses on its catalog path:
/// the catalog resolves to a `Url` or `HuggingFace` source, neither of which
/// reaches the format's own local-file reader.
pub async fn load_public_rows_typed(
    config: &LoadConfig,
    decoder: TypedRowDecoder,
) -> Result<Vec<RawRow>> {
    load_public_rows_with(
        config,
        WireRetention::Release,
        None,
        Some(decoder),
        RowValueDecode::Build,
    )
    .await
}

/// [`load_public_rows_typed`] that also stops decoding at
/// [`LoadConfig::max_rows`].
///
/// Composes the typed decoder with the row cap: sources that can honour the cap
/// without reading the whole body stop at it, and whole-document sources are
/// truncated after the full parse. The retained rows are the same prefix the
/// uncapped typed reader would produce.
pub async fn load_public_rows_capped_typed(
    config: &LoadConfig,
    decoder: TypedRowDecoder,
) -> Result<Vec<RawRow>> {
    load_public_rows_with(
        config,
        WireRetention::Release,
        config.max_rows,
        Some(decoder),
        RowValueDecode::Build,
    )
    .await
}

/// The effective acquisition bound when both the loader and source carry a cap.
fn combined_row_cap(loader: Option<usize>, source: Option<usize>) -> Option<usize> {
    match (loader, source) {
        (Some(loader), Some(source)) => Some(loader.min(source)),
        (loader, source) => loader.or(source),
    }
}

async fn load_public_rows_with(
    config: &LoadConfig,
    wire: WireRetention,
    max_rows: Option<usize>,
    decoder: Option<TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    let decoder = decoder.as_ref();
    // Both URL arms below (the capped prefix read and the whole fetch) reach
    // the network, so a cache-only load refuses the source before either.
    config.refuse_cache_only_url()?;
    match &config.source {
        DatasetSource::Url(url) => match max_rows {
            // A whole-document `.json` source under a row cap reads only the
            // prefix the cap needs. Every other URL body (`.jsonl`, unlabeled)
            // and the uncapped path are fetched whole, exactly as before.
            Some(cap) if is_whole_document_json_url(url) => {
                load_url_prefix_rows(config, url, cap, wire, decoder).await
            }
            max_rows => {
                let bytes = config
                    .fetcher
                    .fetch(url, url, config.bearer_token.as_deref())
                    .await?;
                // The fetch keeps the authored URL; the row origins and any
                // diagnostic built from them name the redacted source.
                let label = config.source.redacted_label();
                rows_from_remote_bytes_with(bytes, &label, max_rows, wire, decoder)
            }
        },
        DatasetSource::HuggingFace {
            dataset,
            config: subset,
            split,
            max_rows: source_max_rows,
            revision,
        } => {
            let max_rows = combined_row_cap(max_rows, *source_max_rows);
            match config.resolve_hf_acquisition_route(
                dataset,
                subset,
                split,
                revision.as_deref(),
            )? {
                HfAcquisitionRoute::Artifact { revision } => {
                    load_hugging_face_revision_rows(
                        config, dataset, subset, split, max_rows, revision, wire, decoder, decode,
                    )
                    .await
                }
                HfAcquisitionRoute::Viewer => {
                    let (subset, split) =
                        resolve_hf_coordinates(config, dataset, subset, split).await?;
                    load_hugging_face_rows(
                        config, dataset, &subset, &split, max_rows, wire, decoder, decode,
                    )
                    .await
                }
            }
        }
        // Every non-Hugging-Face source builds its rows' `Value` trees: the
        // wire-only decode exists for the recorded-trace acquisition, whose
        // entry point (`load_raw_documents`) handles those sources itself and
        // never routes them here.
        source => jsonl_or_json_rows(source, wire, max_rows, decoder),
    }
}

/// Cursor state for windowed HuggingFace loading.
#[derive(Debug)]
pub enum HfLoadCursor {
    /// REST `/rows` paging: next offset to request.
    ///
    /// `total` is absent when the `num_rows_total` probe failed. The cursor then
    /// pages until a short page, rather than treating the first page as the
    /// whole split (which would truncate a capped run to one page).
    Rest {
        dataset: String,
        subset: String,
        split: String,
        offset: usize,
        total: Option<usize>,
        /// The revision the walk is pinned to, learned from the first page.
        /// `None` until a page supplied one; the cursor then keeps fetching
        /// fresh.
        revision: Option<String>,
        /// Whether this walk's pages may be cached. `false` once a page is seen
        /// to embed presigned asset URLs.
        cache_safe: bool,
    },
    /// The source has no further window. This state is sticky for REST walks
    /// as well as whole-source artifact reads: only an explicit cursor reset
    /// starts a new build, never another call after end-of-source.
    Exhausted,
}

/// Windowed HuggingFace load: read at most `window_size` rows, advancing the
/// cursor. First call resolves coordinates and opens a REST cursor; subsequent
/// calls page from the cursor.
///
/// The artifact route has no cursor. It returns the whole split in one
/// unbounded batch — bounded by the source's own `max_rows` and then truncated
/// to [`LoadConfig::max_rows`], not by `window_size` — and then reports
/// [`HfLoadCursor::Exhausted`].
pub async fn load_public_rows_windowed(
    cursor: &std::sync::Mutex<Option<HfLoadCursor>>,
    config: &LoadConfig,
    window_size: usize,
) -> Result<Vec<RawRow>> {
    // Extract cursor state under lock, then drop before any .await.
    let cursor_state = {
        let mut guard = cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.take()
    };
    if matches!(cursor_state, Some(HfLoadCursor::Exhausted)) {
        *cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(HfLoadCursor::Exhausted);
        return Ok(Vec::new());
    }
    match &config.source {
        DatasetSource::HuggingFace {
            dataset,
            config: subset,
            split,
            revision,
            max_rows: source_max_rows,
        } => {
            let row_cap = combined_row_cap(config.max_rows, *source_max_rows);
            // The Viewer cursor is the only windowed route. A pinned revision
            // and an artifact-selecting `AIPERF_DATASET_HF_ROUTE` both read the
            // repository artifacts, which have no `/rows` cursor: they are one
            // bounded full load, returned in a single call and then marked
            // exhausted so a windowed composer terminates instead of re-reading
            // the same rows.
            if !matches!(
                config.resolve_hf_acquisition_route(dataset, subset, split, revision.as_deref(),)?,
                HfAcquisitionRoute::Viewer
            ) {
                let rows = load_public_rows(config).await?;
                let rows = match config.max_rows {
                    Some(max_rows) => rows.into_iter().take(max_rows).collect(),
                    None => rows,
                };
                let mut guard = cursor
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *guard = Some(HfLoadCursor::Exhausted);
                return Ok(rows);
            }
            // REST /rows path
            match cursor_state {
                Some(HfLoadCursor::Rest {
                    dataset: d,
                    subset: s,
                    split: sp,
                    offset,
                    total,
                    revision,
                    cache_safe,
                }) if d == *dataset
                    && (subset.is_empty() || s == *subset)
                    && (split.is_empty() || sp == *split) =>
                {
                    // The cursor retains the resolved coordinates even when
                    // the authored source left them for /info to resolve.
                    let subset = &s;
                    let split = &sp;
                    // Only the split total bounds the page; an absent total (the
                    // probe failed) leaves the window in force. The row caps do
                    // not bound a Viewer walk: the consumer of this cursor
                    // (`build_dataset_streaming_conversations`) bounds its own
                    // output by *conversations* and keeps paging to refill rows
                    // its composer drops, so a raw-row cap here would silently
                    // shorten the corpus. Both `hf` and `mooncake_hf` drive this
                    // cursor. A cap sizes the first request (in the first-window
                    // arm below) and bounds the first-page artifact fallback,
                    // which cannot refill.
                    let remaining = total.map_or(window_size, |total| total.saturating_sub(offset));
                    if remaining == 0 {
                        *cursor
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                            Some(HfLoadCursor::Exhausted);
                        return Ok(Vec::new());
                    }
                    let length = remaining.min(window_size).min(100);
                    // This branch is unpinned only: a pinned revision routes to
                    // the repository artifacts, never to `/rows`. The cursor
                    // carries the revision the first page taught it.
                    let mut learned_revision = revision;
                    let page = fetch_rest_page(
                        config,
                        dataset,
                        subset,
                        split,
                        learned_revision.as_deref(),
                        total,
                        cache_safe,
                        offset,
                        length,
                    )
                    .await?;
                    learn_or_verify_revision(
                        &mut learned_revision,
                        page.revision.as_deref(),
                        page.from_cache,
                        dataset,
                        subset,
                        split,
                    )?;
                    // A page that reports a different split size is from another
                    // conversion of the same dataset revision. The cursor's total
                    // bounds the walk and keys the cache, so a mismatch must be
                    // refused before the page is persisted under the old total.
                    if let (Some(cursor_total), Some(page_total)) = (total, page.num_rows_total)
                        && cursor_total != page_total
                    {
                        return Err(split_size_changed_error(
                            dataset,
                            subset,
                            split,
                            cursor_total,
                            page_total,
                        ));
                    }
                    // The Viewer reports `num_rows_total` on every `/rows`
                    // response, so a page that carries one bounds the split even
                    // when the cursor's own total is unknown (page 0 omitted it
                    // and the probe failed). Without this, an empty page mid-split
                    // reads as end-of-source and silently truncates the corpus.
                    // It also bounds `more` below. An empty page cannot loop on
                    // it: with a bound present the empty-page refusal below
                    // fires first, and without one `more` is false because the
                    // page returned no rows. That refusal stops silent
                    // truncation, rather than preventing a loop.
                    let page_total_bound = page.num_rows_total;
                    let rows = page.rows;
                    let next = offset + rows.len();
                    if let Some(bound) = total.or(page_total_bound)
                        && next > bound
                    {
                        return Err(rows_page_past_total_error(
                            dataset, subset, split, next, bound,
                        ));
                    }
                    if rows.is_empty()
                        && let Some(bound) = total.or(page_total_bound)
                        && next < bound
                    {
                        return Err(empty_rows_page_error(dataset, subset, split, next, bound));
                    }
                    // Persist only after the revision matched and the page was
                    // accepted; a non-final empty page never reaches disk.
                    if let Some(key) = page.cache_key.as_deref()
                        && !page.from_cache
                        && page_is_cacheable(&page.bytes)
                    {
                        persist_rows_page_cache(config, key, &page.bytes).await?;
                    }
                    // Stop at a known total. When the cursor has none, the
                    // page's own `num_rows_total` is still evidence: a short
                    // NON-empty page that reports more rows must continue, or
                    // the walk silently truncates. A page that reports nothing
                    // leaves the short page as the only end-of-split signal.
                    // An empty page cannot loop: with a known bound it is
                    // refused above, and without one `more` is already false
                    // because `length >= 1` and the page returned nothing.
                    let more = match total.or(page_total_bound) {
                        Some(bound) => next < bound,
                        None => rows.len() == length,
                    };
                    if more && !rows.is_empty() {
                        let mut guard = cursor
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        *guard = Some(HfLoadCursor::Rest {
                            dataset: dataset.clone(),
                            subset: subset.clone(),
                            split: split.clone(),
                            offset: next,
                            // Adopt the page's total when the walk has none of
                            // its own. Without this an unknown-total walk keeps
                            // requesting full windows, and the split-size
                            // refusal above never runs on the next page, so two
                            // conversions could be mixed silently.
                            total: total.or(page_total_bound),
                            revision: learned_revision,
                            cache_safe,
                        });
                    } else {
                        *cursor
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                            Some(HfLoadCursor::Exhausted);
                    }
                    Ok(rows)
                }
                _ => {
                    // First windowed call: resolve coordinates and start REST cursor
                    if row_cap == Some(0) {
                        *cursor
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                            Some(HfLoadCursor::Exhausted);
                        return Ok(Vec::new());
                    }
                    let (resolved_subset, resolved_split) =
                        resolve_hf_coordinates(config, dataset, subset, split).await?;
                    // A configured cap sizes this first request, so a small cap
                    // does not pull a full page it will discard. It never ends
                    // the walk: these consumers bound their own output by
                    // conversations and keep paging to refill dropped rows, so
                    // terminating at the cap would silently shorten the corpus.
                    // `row_cap == Some(0)` returned above.
                    let length = row_cap
                        .map_or(window_size, |cap| cap.max(1).min(window_size))
                        .min(100);
                    let page = match fetch_rest_page(
                        config,
                        dataset,
                        &resolved_subset,
                        &resolved_split,
                        None,
                        None,
                        true,
                        0,
                        length,
                    )
                    .await
                    {
                        Ok(page) => page,
                        Err(rows_error) => {
                            // A throttle says the Viewer is up and wants less
                            // traffic, not that it is unavailable; substituting
                            // a whole-shard download would change the artifact
                            // and add load, so it is surfaced instead. A
                            // revision-change refusal is retryable for the same
                            // reason: the fallback changes the artifact.
                            if is_viewer_throttle(&rows_error) {
                                return Err(viewer_throttle_error(
                                    dataset,
                                    &resolved_subset,
                                    &resolved_split,
                                    &rows_error,
                                ));
                            }
                            if is_viewer_retryable(&rows_error) {
                                return Err(rows_error);
                            }
                            // The full read falls back to the repository's
                            // Parquet/JSON artifacts when the Dataset Viewer is
                            // unavailable (`load_hugging_face_rows`); the
                            // windowed path must not turn that recoverable
                            // condition into a failure. The fallback reads the
                            // split directly, so it returns in one (bounded)
                            // call and leaves the cursor exhausted.
                            warn_dataset_viewer_fallback(
                                dataset,
                                &resolved_subset,
                                &resolved_split,
                                &rows_error,
                            );
                            // That single bounded read cannot refill: a caller
                            // that bounds by conversations (the streaming
                            // conversation build) gets this batch as its whole
                            // source, so the cap below is a row bound and a row
                            // the composer drops shortens the corpus. Announce
                            // the bound and the row count so a short corpus is
                            // not silent.
                            let rows = load_viewer_fallback_rows(
                                config,
                                dataset,
                                &resolved_subset,
                                &resolved_split,
                                row_cap,
                                WireRetention::Release,
                                None,
                                RowValueDecode::Build,
                                &rows_error,
                            )
                            .await?;
                            *cursor
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                                Some(HfLoadCursor::Exhausted);
                            return Ok(rows);
                        }
                    };
                    // The first page is always fetched fresh, so it teaches the
                    // walk its revision. A load that cannot learn one keeps
                    // fetching fresh rather than caching under a guess.
                    let mut learned_revision = None;
                    learn_or_verify_revision(
                        &mut learned_revision,
                        page.revision.as_deref(),
                        page.from_cache,
                        dataset,
                        &resolved_subset,
                        &resolved_split,
                    )?;
                    // The first page decides whether the walk may be cached.
                    // Page 0 itself is never keyed (its total is unknown at
                    // fetch time), so nothing is persisted for it.
                    let cache_safe = page_is_cacheable(&page.bytes);
                    let rows = page.rows;
                    let next_offset = rows.len();
                    // The first page's own `/rows` response already carries
                    // `num_rows_total`, so the windowed start needs no separate
                    // probe request: one round trip answers both the rows and
                    // the split's total. Only a page that omits the member
                    // falls back to the probe, which preserves the existing
                    // "unknown total -> page until a short page" behaviour
                    // rather than assuming a single page and silently
                    // truncating a capped run to the first window.
                    let total = match page.num_rows_total {
                        Some(total) => Some(total),
                        None => {
                            match fetch_rest_probe(
                                config,
                                dataset,
                                &resolved_subset,
                                &resolved_split,
                            )
                            .await
                            {
                                Ok(total) => Some(total),
                                Err(error) => {
                                    tracing::debug!(
                                        dataset = %dataset,
                                        subset = %resolved_subset,
                                        split = %resolved_split,
                                        %error,
                                        "Hugging Face num_rows_total probe failed; paging until a \
                                         short page instead of assuming a single page"
                                    );
                                    None
                                }
                            }
                        }
                    };
                    if let Some(total) = total
                        && next_offset > total
                    {
                        return Err(rows_page_past_total_error(
                            dataset,
                            &resolved_subset,
                            &resolved_split,
                            next_offset,
                            total,
                        ));
                    }
                    if rows.is_empty()
                        && let Some(total) = total
                        && next_offset < total
                    {
                        return Err(empty_rows_page_error(
                            dataset,
                            &resolved_subset,
                            &resolved_split,
                            next_offset,
                            total,
                        ));
                    }
                    let more = match total {
                        Some(total) => next_offset < total,
                        None => rows.len() == length,
                    };
                    if more && !rows.is_empty() {
                        let mut guard = cursor
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        *guard = Some(HfLoadCursor::Rest {
                            dataset: dataset.clone(),
                            subset: resolved_subset,
                            split: resolved_split,
                            offset: next_offset,
                            total,
                            revision: learned_revision,
                            cache_safe,
                        });
                    } else {
                        *cursor
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                            Some(HfLoadCursor::Exhausted);
                    }
                    Ok(rows)
                }
            }
        }
        _ => {
            // Non-HF sources: full load, no cursor
            load_public_rows(config).await
        }
    }
}

/// One Dataset Viewer `/rows` page: its rows and the split's total row count.
///
/// `num_rows_total` is the member the Viewer returns on every `/rows` response.
/// Carrying it out of the page lets a windowed start learn the split size from
/// the page it already downloaded, instead of spending a second round trip on
/// [`fetch_rest_probe`]. It is `None` only when the response omits or
/// mis-types the member, which keeps the probe fallback reachable.
struct RestRowsPage {
    rows: Vec<RawRow>,
    num_rows_total: Option<usize>,
    /// The origin's `x-revision` when this page came from the network, so the
    /// windowed cursor can pin the rest of the walk to it.
    revision: Option<String>,
    /// Whether the bytes came from the local cache.
    from_cache: bool,
    /// The key this page would be persisted under, when the walk is cacheable.
    cache_key: Option<String>,
    /// The raw response bytes, retained so the caller can persist them only
    /// after it has accepted the page.
    bytes: Bytes,
}

/// The stable content identity shared by every page in one Viewer walk.
#[derive(Clone, Copy)]
struct RowsPageCacheIdentity<'a> {
    endpoint: &'a str,
    dataset: &'a str,
    subset: &'a str,
    split: &'a str,
    revision: Option<&'a str>,
    num_rows_total: Option<usize>,
}

/// The persistent-cache key for one Dataset Viewer `/rows` page.
///
/// The key names the dataset revision and the split's row count the page was
/// served under.
///
/// An unpinned source has no revision until its first page is fetched: the
/// paging loop always fetches that page fresh, learns the origin's `x-revision`
/// and `num_rows_total`, and only then keys the remaining pages. `None`
/// therefore means "no stable identity yet", and the fetch bypasses the cache
/// entirely rather than pinning an entry that would serve stale rows after the
/// dataset moved.
///
/// `num_rows_total` is in the key because `x-revision` is the **dataset**
/// revision, not a conversion identity: a Viewer-side re-conversion of the same
/// revision keeps `x-revision` identical while the rows change. Folding the
/// split's row count into the key invalidates the cache when a re-conversion
/// changes it. A re-conversion that preserves the row count is not detectable
/// client-side.
fn rows_page_cache_key(
    identity: RowsPageCacheIdentity<'_>,
    offset: usize,
    length: usize,
) -> Option<String> {
    let revision = identity.revision?;
    let num_rows_total = identity.num_rows_total?;
    let endpoint = hf_endpoint_cache_component(identity.endpoint);
    let RowsPageCacheIdentity {
        dataset,
        subset,
        split,
        ..
    } = identity;
    Some(format!(
        "hf-rows:{endpoint}:{dataset}:{revision}:{subset}:{split}:{num_rows_total}:{offset}:{length}"
    ))
}

/// Cache storage is optional: an I/O failure must not change acquisition routes
/// or discard accepted rows. Other failures (including cancellation) propagate.
async fn persist_rows_page_cache(config: &LoadConfig, key: &str, bytes: &[u8]) -> Result<()> {
    match config.fetcher.persist_cache_entry(key, bytes).await {
        Err(DatasetError::Io(error)) => {
            // Do not print the key, path, or raw I/O error: they may carry
            // authored values. The class is enough to diagnose cache storage.
            tracing::warn!(
                error_kind = ?error.kind(),
                "Hugging Face /rows page cache write failed; continuing with accepted rows"
            );
            Ok(())
        }
        result => result,
    }
}

/// The refusal for a page served from a different dataset revision than the one
/// the walk is pinned to.
///
/// Typed [`DatasetError::Transient`] so the caller surfaces it instead of
/// substituting the repository-artifact fallback: that fallback changes the
/// artifact (media columns become inline base64), which a transient revision
/// change must not do silently. A retry re-learns the revision from page 1.
fn revision_changed_error(
    dataset: &str,
    subset: &str,
    split: &str,
    pinned: &str,
    served: &str,
) -> DatasetError {
    DatasetError::Transient(format!(
        "Hugging Face Dataset Viewer changed revision mid-walk for dataset {dataset:?} \
         (config {subset:?}, split {split:?}): the walk is pinned to {pinned:?} but a page was \
         served from {served:?}. Refusing to mix rows from two revisions; retry the load."
    ))
}

/// The refusal for a network page that reports no revision while the walk is
/// already pinned to one.
///
/// A page that cannot name its revision cannot be shown to belong to the walk,
/// so accepting it could mix revisions. Typed [`DatasetError::Transient`] for
/// the same reason as [`revision_changed_error`].
fn unverifiable_revision_error(
    dataset: &str,
    subset: &str,
    split: &str,
    pinned: &str,
) -> DatasetError {
    DatasetError::Transient(format!(
        "Hugging Face Dataset Viewer served a page with no x-revision while the walk for \
         dataset {dataset:?} (config {subset:?}, split {split:?}) is pinned to {pinned:?}. \
         Refusing to mix an unverifiable page into the walk; retry the load."
    ))
}

/// The refusal for a page whose split size differs from the walk's bound.
///
/// `x-revision` is the dataset revision, so a Viewer-side re-conversion of the
/// same revision keeps it while the row count changes. The walk bound is fixed
/// by the first page; a later page that reports a different total is from
/// another conversion and is refused rather than silently truncating or
/// extending the walk. Typed [`DatasetError::Transient`] for the same reason as
/// [`revision_changed_error`].
fn split_size_changed_error(
    dataset: &str,
    subset: &str,
    split: &str,
    pinned: usize,
    served: usize,
) -> DatasetError {
    DatasetError::Transient(format!(
        "Hugging Face Dataset Viewer changed the split size mid-walk for dataset {dataset:?} \
         (config {subset:?}, split {split:?}): the walk is pinned to {pinned} rows but a page \
         reported {served}. The dataset revision is unchanged, so this is a re-conversion; \
         refusing to mix two conversions. Retry the load."
    ))
}

/// Learn the walk's revision from the first network page, or refuse a page that
/// contradicts it.
///
/// `observed` is the origin's `x-revision` on a network response, or `None` on a
/// cache hit and when the origin sent no header. `from_cache` distinguishes
/// those two: a cache hit is already keyed by the revision that produced it, so
/// it cannot contradict the walk; a network page with no header cannot be shown
/// to belong to the walk once one is pinned, so it is refused.
///
/// The first observed revision pins the walk. A later observation that differs
/// means the dataset head moved while this load was paging it; accepting the
/// page would mix rows from two revisions.
fn learn_or_verify_revision(
    learned: &mut Option<String>,
    observed: Option<&str>,
    from_cache: bool,
    dataset: &str,
    subset: &str,
    split: &str,
) -> Result<()> {
    match (observed, from_cache) {
        (Some(observed), _) => match learned.as_deref() {
            None => {
                *learned = Some(observed.to_owned());
                Ok(())
            }
            Some(pinned) if pinned == observed => Ok(()),
            Some(pinned) => Err(revision_changed_error(
                dataset, subset, split, pinned, observed,
            )),
        },
        // A cache hit is keyed by the pinned revision; there is nothing to learn.
        (None, true) => Ok(()),
        // A network page with no revision: the first page may legitimately have
        // none (the walk then never caches), but once pinned the page cannot be
        // verified.
        (None, false) => match learned.as_deref() {
            None => {
                tracing::debug!(
                    reason = "missing_x_revision",
                    "Hugging Face /rows page cache unavailable: no revision learned"
                );
                Ok(())
            }
            Some(pinned) => Err(unverifiable_revision_error(dataset, subset, split, pinned)),
        },
    }
}

/// Whether a `/rows` page body may be cached.
///
/// The Viewer serves media columns as presigned asset URLs (`...?Expires=<unix
/// seconds>&Signature=...`) signed for about an hour. A cached page replays
/// those URLs on a later run, and every consumer then gets `403`. The page cache
/// lives on disk across processes while the media resolver's URL cache is
/// in-memory only, so a warm page cache with a cold asset cache is the failure
/// mode. Until the page cache honours the embedded asset lifetime, a page that
/// embeds a signed asset URL is not cached at all: text-only pages (the dominant
/// `/rows` keys) still benefit.
///
/// The scan looks for `Expires=` in query-parameter position (`?Expires=` or
/// `&Expires=`), which excludes a duration parameter such as
/// `X-Amz-Expires=60`. Even an empty or unreadable value disables caching: it
/// cannot establish a usable asset lifetime. This may also bypass caching for
/// ordinary text that quotes such a URL. It is a byte search, not a JSON decode.
/// HTML/percent-encoded parameter names and other signer formats are outside
/// this detector's contract. Both readers reject excluded cache hits and fetch
/// them again without a cache key. Both writers also apply this check after
/// page acceptance.
fn page_is_cacheable(body: &[u8]) -> bool {
    const NEEDLE: &[u8] = b"Expires=";
    let mut search_from = 0usize;
    while let Some(relative) = body[search_from..]
        .windows(NEEDLE.len())
        .position(|window| window == NEEDLE)
    {
        let at = search_from + relative;
        search_from = at + NEEDLE.len();
        if at == 0 || !matches!(body[at - 1], b'?' | b'&') {
            continue;
        }
        // The parameter's presence is enough: an unreadable deadline is not
        // evidence that the embedded URL can safely be replayed on a later run.
        tracing::debug!(
            reason = "expiry_query_marker",
            "Hugging Face /rows page cache disabled for expiry-like content (including text)"
        );
        return false;
    }
    true
}

/// The refusal for a page whose Viewer conversion is still in progress.
fn partial_conversion_error() -> DatasetError {
    DatasetError::Validation(
        "Hugging Face Dataset Viewer reports a partial conversion (partial=true); the split \
         is not fully converted and cannot be loaded as a complete dataset"
            .into(),
    )
}

/// Refuse a decoded `/rows` page whose conversion is still in progress.
///
/// The streaming `/rows` source refuses `partial: true` in finite mode
/// (`hf_rows.rs::read_inventory`); the loader must not silently accept it as a
/// whole dataset. An absent flag is treated as complete: the Viewer sends
/// `partial` on every response.
fn refuse_partial_rows_page(response: &Value) -> Result<()> {
    match response.get("partial") {
        Some(Value::Bool(true)) => Err(partial_conversion_error()),
        Some(Value::Bool(false)) | None => Ok(()),
        Some(_) => Err(DatasetError::Validation(
            "Hugging Face rows response has a non-boolean partial field".into(),
        )),
    }
}

/// Refuse a raw-captured `/rows` page whose conversion is still in progress.
fn refuse_partial_rows_page_raw(partial: Option<&RawValue>) -> Result<()> {
    let partial: Option<bool> = match partial {
        Some(raw) => serde_json::from_str(raw.get()).map_err(|error| {
            DatasetError::Validation(format!("Hugging Face rows response is invalid: {error}"))
        })?,
        None => None,
    };
    if partial == Some(true) {
        Err(partial_conversion_error())
    } else {
        Ok(())
    }
}

/// Re-fetch an excluded cache hit rather than replaying a signature written by
/// an older cache policy. Leave the old entry in place: cache ownership may be
/// shared, and future lookups apply this same check before exposing its bytes.
async fn refetch_excluded_cached_page(
    config: &LoadConfig,
    url: &str,
    outcome: crate::dataset::fetch::FetchOutcome,
    quiet_wait: Option<std::time::Duration>,
) -> Result<crate::dataset::fetch::FetchOutcome> {
    if outcome.from_cache
        && outcome
            .bytes
            .as_deref()
            .is_some_and(|body| !page_is_cacheable(body))
    {
        tracing::debug!("cached Viewer page contains an asset expiry; fetching fresh bytes");
        // Concurrent batches own their quiet wait; do not introduce one while
        // sibling requests are still in flight.
        return match quiet_wait {
            Some(wait) => fetch_viewer_page_outcome_with_quiet_wait(config, url, None, wait).await,
            None => {
                config
                    .fetcher
                    .fetch_retrying_revisioned(url, None, config.bearer_token.as_deref())
                    .await
            }
        };
    }
    Ok(outcome)
}

/// The error for an unconditional request that answered `304 Not Modified`.
fn unconditional_304_error() -> DatasetError {
    DatasetError::Validation(
        "dataset download answered an unconditional request with 304 Not Modified".to_owned(),
    )
}

/// Fetch one REST page from the Dataset Viewer and return its rows, total, and
/// the revision it was served from.
///
/// `revision` and `num_rows_total` are the values to key the page cache on.
/// `None` for either means the walk has not learned it yet: the page is fetched
/// fresh and its [`RestRowsPage::revision`] is the origin's answer, which the
/// windowed cursor carries into the next page. `cache_safe` is `false` for a
/// walk whose pages embed presigned asset URLs.
///
/// The page is decoded here and **never persisted here**: the caller validates
/// the revision and the decode before it persists.
#[allow(clippy::too_many_arguments)]
async fn fetch_rest_page(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    revision: Option<&str>,
    num_rows_total: Option<usize>,
    cache_safe: bool,
    offset: usize,
    length: usize,
) -> Result<RestRowsPage> {
    let mut url = dataset_viewer_url_for_endpoint(config.acquisition.hf_endpoint(), "rows")?;
    url.query_pairs_mut()
        .append_pair("dataset", dataset)
        .append_pair("config", subset)
        .append_pair("split", split)
        .append_pair("offset", &offset.to_string())
        .append_pair("length", &length.to_string());
    let cache_key = if cache_safe {
        rows_page_cache_key(
            RowsPageCacheIdentity {
                endpoint: config.acquisition.hf_endpoint(),
                dataset,
                subset,
                split,
                revision,
                num_rows_total,
            },
            offset,
            length,
        )
    } else {
        None
    };
    let outcome = fetch_viewer_page_outcome_with_quiet_wait(
        config,
        url.as_str(),
        cache_key.as_deref(),
        VIEWER_THROTTLE_QUIET_WAIT,
    )
    .await?;
    let outcome = refetch_excluded_cached_page(
        config,
        url.as_str(),
        outcome,
        Some(VIEWER_THROTTLE_QUIET_WAIT),
    )
    .await?;
    let revision = outcome.revision;
    let from_cache = outcome.from_cache;
    let bytes = outcome.bytes.ok_or_else(unconditional_304_error)?;
    let response: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| {
        DatasetError::Validation(format!("Hugging Face rows response is invalid: {error}"))
    })?;
    refuse_partial_rows_page(&response)?;
    let num_rows_total = response
        .get("num_rows_total")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok());
    let rows = response
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            DatasetError::Validation("Hugging Face rows response has no rows array".into())
        })?;
    if rows.is_empty() {
        return Ok(RestRowsPage {
            rows: Vec::new(),
            num_rows_total,
            revision,
            from_cache,
            cache_key,
            bytes,
        });
    }
    let rows = rows
        .iter()
        .enumerate()
        .map(|(i, row)| -> Result<RawRow> {
            let value = row.get("row").cloned().ok_or_else(|| {
                DatasetError::Validation("Hugging Face row has no row object".into())
            })?;
            Ok(RawRow {
                source_scope: None,
                value,
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline { index: offset + i },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RestRowsPage {
        rows,
        num_rows_total,
        revision,
        from_cache,
        cache_key,
        bytes,
    })
}

/// Probe the Dataset Viewer for `num_rows_total` without downloading rows.
///
/// This deliberately does not take the
/// [`fetch_viewer_page_outcome_with_quiet_wait`] quiet wait. Its only caller
/// treats a failed probe as an unknown total and pages until a short page,
/// which is lossless: the probe never bounds a row cap, and every page it then
/// needs goes through [`fetch_rest_page`], which does carry the wait. A `429`
/// here still goes through `fetch_retrying`: up to three requests and 1 s + 2 s
/// of backoff that themselves sustain the block — a slower paging decision, not rows.
async fn fetch_rest_probe(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
) -> Result<usize> {
    let mut url = dataset_viewer_url_for_endpoint(config.acquisition.hf_endpoint(), "rows")?;
    url.query_pairs_mut()
        .append_pair("dataset", dataset)
        .append_pair("config", subset)
        .append_pair("split", split)
        .append_pair("offset", "0")
        .append_pair("length", "1");
    // The probe reads the branch head, so it has no stable identity and is
    // never cached.
    let bytes = config
        .fetcher
        .fetch_retrying(url.as_str(), None, config.bearer_token.as_deref(), None)
        .await?;
    let response: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| {
        DatasetError::Validation(format!("Hugging Face rows response is invalid: {error}"))
    })?;
    refuse_partial_rows_page(&response)?;
    response
        .get("num_rows_total")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| {
            DatasetError::Validation("Hugging Face rows response has no num_rows_total".into())
        })
}

/// Pick concrete (config, split) from a parsed `/info` `dataset_info` map,
/// resolving empty user inputs. Config: explicit if present (else `default`, else
/// first key). Split: explicit if present (else train > test > validation > first).
pub fn pick_hf_coordinates(
    dataset_info: &serde_json::Map<String, Value>,
    want_subset: &str,
    want_split: &str,
) -> Result<(String, String)> {
    let config = if !want_subset.is_empty() {
        if !dataset_info.contains_key(want_subset) {
            return Err(DatasetError::Validation(format!(
                "config {want_subset:?} not found; available: {}",
                dataset_info.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        }
        want_subset.to_string()
    } else if dataset_info.contains_key("default") {
        "default".to_string()
    } else {
        dataset_info
            .keys()
            .next()
            .cloned()
            .ok_or_else(|| DatasetError::Validation("dataset has no configs".into()))?
    };

    let splits = dataset_info
        .get(&config)
        .and_then(|c| c.get("splits"))
        .and_then(Value::as_object);
    let split = if !want_split.is_empty() {
        if let Some(s) = splits
            && !s.contains_key(want_split)
        {
            return Err(DatasetError::Validation(format!(
                "split {want_split:?} not found in config {config:?}; available: {}",
                s.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        }
        want_split.to_string()
    } else if let Some(s) = splits {
        ["train", "test", "validation"]
            .iter()
            .find(|p| s.contains_key(**p))
            .map(|p| (*p).to_string())
            .or_else(|| s.keys().next().cloned())
            .unwrap_or_else(|| "train".to_string())
    } else {
        "train".to_string()
    };
    Ok((config, split))
}

/// Build a Dataset Viewer URL from the Hub endpoint using the
/// `datasets` 5.0.1 `_dataset_viewer.py` hostname convention (huggingface/datasets @ 921c2a7c0c).
///
/// Only the host gains the `datasets-server.` label: userinfo, port and path
/// of a credential-bearing mirror endpoint are preserved rather than
/// prefixing whatever follows `://`.
fn dataset_viewer_url_for_endpoint(endpoint: &str, path: &str) -> Result<url::Url> {
    let mut base = url::Url::parse(endpoint.trim_end_matches('/')).map_err(|error| {
        DatasetError::Validation(format!("HF_ENDPOINT is not a valid base URL: {error}"))
    })?;
    // The endpoint is a valid URL here, so a failure below is about deriving a
    // Viewer host from it (for example an IP-literal host has no
    // `datasets-server.` sibling), not about the endpoint itself.
    let underivable = |detail: String| {
        DatasetError::Validation(format!(
            "the Dataset Viewer host cannot be derived from HF_ENDPOINT: {detail}"
        ))
    };
    let host = base
        .host_str()
        .map(|host| format!("datasets-server.{host}"))
        .ok_or_else(|| underivable("the endpoint has no host".to_owned()))?;
    base.set_host(Some(&host))
        .map_err(|error| underivable(error.to_string()))?;
    url::Url::parse(&format!("{}/{path}", base.as_str().trim_end_matches('/')))
        .map_err(|error| underivable(error.to_string()))
}

fn dataset_viewer_info_url(endpoint: &str, dataset: &str) -> Result<url::Url> {
    let mut info_url = dataset_viewer_url_for_endpoint(endpoint, "info")?;
    info_url.query_pairs_mut().append_pair("dataset", dataset);
    Ok(info_url)
}

/// Resolve HF coordinates, calling the Dataset Viewer `/info` endpoint only when
/// subset or split is empty. Pinned revisions never reach this path.
///
/// The oracle performs a fresh GET on every load, so this response is deliberately
/// uncached: a permanent entry would keep selecting coordinates from an outdated
/// dataset conversion and would alias different `HF_ENDPOINT` authorities.
async fn resolve_hf_coordinates(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
) -> Result<(String, String)> {
    if !subset.is_empty() && !split.is_empty() {
        return Ok((subset.to_string(), split.to_string()));
    }
    let info_url = dataset_viewer_info_url(config.acquisition.hf_endpoint(), dataset)?;
    let bytes = config
        .fetcher
        .fetch_uncached(info_url.as_str(), config.bearer_token.as_deref(), None)
        .await?;
    let info: Value = serde_json::from_slice(&bytes)
        .map_err(|e| DatasetError::Validation(format!("HF /info for {dataset} is invalid: {e}")))?;
    let dataset_info = info
        .get("dataset_info")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "HF /info for {dataset} has no dataset_info (missing/gated?)"
            ))
        })?;
    pick_hf_coordinates(dataset_info, subset, split)
}

/// The revision a source with no configured pin reads: the moving default
/// branch. `LoadConfig::resolve_hf_acquisition_route` fabricates it on the
/// `auto` artifact route, and the two Viewer→artifact fallbacks pass it.
const UNPINNED_REVISION: &str = "main";

/// Name the acquisition coordinates on a failure.
///
/// The artifact path fails with the origin's reply
/// (`dataset download returned HTTP 404`), which on its own carries neither the
/// repository nor the revision, so the key the user typed never appears in the
/// message. Prefixing the coordinates keeps the variant — and therefore the
/// caller's `401`/`403`/`404`/transient classification — while making the
/// failure attributable to one acquisition and repairable with `--hf-revision`.
///
/// The word "pinned" is asserted only when a pin exists. The Viewer→artifact
/// fallback reads `UNPINNED_REVISION` because the source configured no
/// revision at all; reporting `pinned revision {repo}@main` there would claim a
/// pin the user never set, so that case says `unpinned` instead.
fn with_revision_coordinates(error: DatasetError, dataset: &str, revision: &str) -> DatasetError {
    let coordinates = if revision == UNPINNED_REVISION {
        format!("unpinned revision {dataset}@{revision}")
    } else {
        format!("pinned revision {dataset}@{revision}")
    };
    match error {
        DatasetError::HttpStatus {
            status,
            message,
            error_code,
            error_type,
            public_message,
        } if message.is_empty() => DatasetError::HttpStatus {
            status,
            message: coordinates,
            error_code,
            error_type,
            public_message,
        },
        DatasetError::HttpStatus {
            status,
            message,
            error_code,
            error_type,
            public_message,
        } => DatasetError::HttpStatus {
            status,
            message: format!("{coordinates}: {message}"),
            error_code,
            error_type,
            public_message,
        },
        DatasetError::Transient(message) => {
            DatasetError::Transient(format!("{coordinates}: {message}"))
        }
        other => other,
    }
}

/// One file in a Hugging Face repository snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RevisionFile {
    /// Repository-relative path.
    pub path: String,
    /// Hub-reported content length, when the snapshot supplied one.
    pub size: Option<u64>,
}

/// The immutable identity and complete recursive file inventory of one revision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RevisionMetadata {
    /// The revision's immutable commit SHA.
    pub commit: String,
    /// Every repository file, sorted by path for deterministic layout selection.
    pub files: Vec<RevisionFile>,
}

/// Resolve a branch, tag, or commit once and retain that exact snapshot's files.
///
/// Remote `--input-file` resolution uses the returned commit for every manifest
/// and data read, so a moving branch cannot mix two repository generations.
pub async fn dataset_revision_metadata(
    endpoint: &str,
    dataset: &str,
    revision: &str,
    fetcher: &dyn crate::dataset::fetch::DatasetFetcher,
    bearer_token: Option<&str>,
) -> Result<RevisionMetadata> {
    let info =
        revision_metadata_value(endpoint, dataset, revision, fetcher, bearer_token, false).await?;
    revision_metadata_from_value(&info, dataset, revision)
}

async fn revision_metadata_value(
    endpoint: &str,
    dataset: &str,
    revision: &str,
    fetcher: &dyn crate::dataset::fetch::DatasetFetcher,
    bearer_token: Option<&str>,
    retry: bool,
) -> Result<Value> {
    if revision.is_empty() {
        return Err(DatasetError::Validation(
            "Hugging Face revision cannot be empty".into(),
        ));
    }
    let mut info_url = hugging_face_url_for_endpoint(
        endpoint,
        &["api", "datasets", dataset, "revision", revision],
    )?;
    info_url.query_pairs_mut().append_pair("blobs", "true");
    let cache_key = revision_cache_key(endpoint, dataset, revision);
    let body = if retry {
        fetcher
            .fetch_retrying(
                info_url.as_str(),
                cache_key.as_deref(),
                bearer_token,
                Some(16 * 1024 * 1024),
            )
            .await
    } else {
        fetcher
            .fetch_uncached(info_url.as_str(), bearer_token, Some(16 * 1024 * 1024))
            .await
    }
    .map_err(|error| with_revision_coordinates(error, dataset, revision))?;
    if body.len() > 16 * 1024 * 1024 {
        return Err(DatasetError::Validation(format!(
            "Hugging Face revision metadata for {dataset}@{revision} exceeds the 16 MiB bound"
        )));
    }
    serde_json::from_slice(&body).map_err(|error| {
        DatasetError::Validation(format!(
            "Hugging Face revision metadata for {dataset}@{revision} is invalid: {error}"
        ))
    })
}

/// Validate one Hub repo-info payload into its immutable commit and file inventory.
pub fn revision_metadata_from_value(
    info: &Value,
    dataset: &str,
    revision: &str,
) -> Result<RevisionMetadata> {
    let commit = info
        .get("sha")
        .and_then(Value::as_str)
        .filter(|sha| is_commit_hash(sha))
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "Hugging Face revision metadata for {dataset}@{revision} has no valid commit sha"
            ))
        })?
        .to_owned();
    let siblings = info
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "Hugging Face revision metadata for {dataset}@{revision} has no siblings"
            ))
        })?;
    let mut files = Vec::with_capacity(siblings.len());
    for sibling in siblings {
        let path = sibling
            .get("rfilename")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                DatasetError::Validation(format!(
                    "Hugging Face revision metadata for {dataset}@{revision} has a sibling without a path"
                ))
            })?;
        check_hub_file_path(path)?;
        let size = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("size"))
            .or_else(|| sibling.get("size"))
            .and_then(Value::as_u64)
            .filter(|size| *size > 0);
        files.push(RevisionFile {
            path: path.to_owned(),
            size,
        });
    }
    files.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(RevisionMetadata { commit, files })
}

async fn resolve_hugging_face_revision_files(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    max_rows: Option<usize>,
    revision: &str,
) -> Result<(String, Vec<String>, std::collections::BTreeMap<String, u64>)> {
    validate_hugging_face_coordinates(dataset, subset, split, max_rows)?;
    let body = revision_metadata_value(
        config.acquisition.hf_endpoint(),
        dataset,
        revision,
        config.fetcher.as_ref(),
        config.bearer_token.as_deref(),
        true,
    )
    .await?;
    revision_files_from_metadata_value(&body, dataset, subset, split, revision)
}

fn revision_files_from_metadata(
    body: &[u8],
    dataset: &str,
    subset: &str,
    split: &str,
    revision: &str,
) -> Result<(String, Vec<String>, std::collections::BTreeMap<String, u64>)> {
    let info: Value = serde_json::from_slice(body).map_err(|error| {
        DatasetError::Validation(format!(
            "Hugging Face revision metadata for {dataset}@{revision} is invalid: {error}"
        ))
    })?;
    revision_files_from_metadata_value(&info, dataset, subset, split, revision)
}

fn revision_files_from_metadata_value(
    info: &Value,
    dataset: &str,
    subset: &str,
    split: &str,
    revision: &str,
) -> Result<(String, Vec<String>, std::collections::BTreeMap<String, u64>)> {
    let commit = info.get("sha").and_then(Value::as_str).ok_or_else(|| {
        DatasetError::Validation(format!(
            "Hugging Face revision metadata for {dataset}@{revision} has no commit sha"
        ))
    })?;
    if commit.len() != 40 || !commit.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(DatasetError::Validation(format!(
            "Hugging Face returned invalid commit sha {commit:?} for {dataset}@{revision}"
        )));
    }
    let siblings = info
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "Hugging Face revision metadata for {dataset}@{revision} has no siblings"
            ))
        })?;
    // Prefer the dataset's declared `cardData.configs[].data_files` mapping: it maps
    // (config, split) -> file path directly, so files not named after the split
    // (e.g. a single root `traces.jsonl` mapped to split `train`) resolve. Fall
    // back to matching the split by file name for datasets that omit the mapping.
    let mut files = card_data_files(info, subset, split);
    if files.is_empty() {
        files = siblings
            .iter()
            .filter_map(|sibling| sibling.get("rfilename").and_then(Value::as_str))
            .filter(|path| supported_tabular_extension(path).is_some())
            .filter(|path| path_matches_split(path, split))
            .map(str::to_string)
            .collect::<Vec<_>>();
        if subset != "default" {
            let subset_files = files
                .iter()
                .filter(|path| path_matches_subset(path, subset))
                .cloned()
                .collect::<Vec<_>>();
            if !subset_files.is_empty() {
                files = subset_files;
            }
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(DatasetError::Validation(format!(
            "Hugging Face revision {dataset}@{commit} contains no supported Parquet/JSON/JSONL/CSV files for config {subset:?}, split {split:?}"
        )));
    }

    Ok((commit.to_owned(), files, sibling_file_sizes(info)))
}

/// One shard of a revision proven present in the verified Hugging Face cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedShard {
    /// The shard's path inside the repository, as the revision metadata names
    /// it. Its extension, not the cached blob's, selects the row reader.
    pub path: String,
    /// The canonical cached blob holding the shard's bytes. Hub blobs are
    /// content-addressed and usually carry no extension.
    pub local: std::path::PathBuf,
}

/// Every selected shard of one revision, resolved from verified caches only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedRevision {
    /// The immutable commit the revision resolved to.
    pub commit: String,
    /// The subset/split's shards, in the online route's order.
    pub shards: Vec<CachedShard>,
}

/// Resolve every shard of a revisioned HF source from verified caches only.
///
/// Uses the online acquisition route's metadata key and subset/split selector.
/// A repository directory is not evidence of cached artifacts. Unpinned Viewer
/// sources, unresolved refs, missing metadata and incomplete shards fail closed.
/// `hub_cache` is the HF hub directory; `fetcher` owns the separate HTTP metadata
/// cache, read through [`DatasetFetcher::cached_entry`](crate::dataset::fetch::DatasetFetcher::cached_entry).
/// This function never starts a transport or changes process environment.
///
/// It is the one cache-only resolver: the embedding seam's offline precheck
/// and the cache-only load route ([`AcquisitionPolicy::CacheOnly`](crate::dataset::loader::AcquisitionPolicy::CacheOnly))
/// both call it, so the load reads exactly the shards the precheck verified.
pub fn cached_revision_files(
    endpoint: &str,
    hub_cache: &std::path::Path,
    fetcher: &dyn crate::dataset::fetch::DatasetFetcher,
    source: &DatasetSource,
) -> Result<CachedRevision> {
    Ok(cached_revision_plan(endpoint, hub_cache, fetcher, source)?.revision)
}

/// Resolved names and metadata lengths. Consumers verify each opened handle
/// immediately before reading it, so descriptor use stays constant per shard.
struct CachedRevisionPlan {
    label: String,
    revision: CachedRevision,
    lengths: Vec<u64>,
}

fn cached_revision_plan(
    endpoint: &str,
    hub_cache: &std::path::Path,
    fetcher: &dyn crate::dataset::fetch::DatasetFetcher,
    source: &DatasetSource,
) -> Result<CachedRevisionPlan> {
    let DatasetSource::HuggingFace {
        dataset,
        config,
        split,
        revision,
        max_rows,
    } = source
    else {
        return Err(DatasetError::Validation(
            "offline HF acquisition requires a Hugging Face source".into(),
        ));
    };
    let label = format!(
        "dataset {dataset:?} (revision {:?}, subset {config:?}, split {split:?})",
        revision.as_deref().unwrap_or("unpinned")
    );
    let miss = |detail: &str| DatasetError::Validation(format!("offline mode: {label}: {detail}"));
    validate_hugging_face_coordinates(dataset, config, split, *max_rows)
        .map_err(|_| miss("cannot identify repository/subset/split"))?;
    // These authored identities become cache paths; reject rather than normalize.
    if dataset.split('/').any(|part| {
        part == "."
            || part == ".."
            || !part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    }) {
        return Err(miss("invalid repository identity"));
    }
    let revision = revision.as_deref().ok_or_else(|| miss("unpinned Viewer source has no immutable artifact identity; pin a revision or use a local file"))?;
    check_hub_file_path(revision).map_err(|_| miss("invalid revision identity"))?;
    if revision
        .split('/')
        .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(miss("invalid revision identity"));
    }
    let root = hub_cache.join(format!("datasets--{}", dataset.replace('/', "--")));
    let commit = if is_commit_hash(revision) {
        revision.to_owned()
    } else {
        let bytes = aiperf_core::fsio::artifact_file::read_no_follow_bounded(
            &root.join("refs").join(revision),
            128,
        )
        .map_err(|_| miss("revision ref is not present in the cache"))?;
        let commit = std::str::from_utf8(&bytes)
            .map_err(|_| miss("invalid cached revision ref"))?
            .trim();
        if !is_commit_hash(commit) {
            return Err(miss("invalid cached revision ref"));
        }
        commit.to_owned()
    };
    let key = revision_cache_key(endpoint, dataset, &commit)
        .ok_or_else(|| miss("invalid immutable revision"))?;
    let body = fetcher
        .cached_entry(&key, 16 * 1024 * 1024)
        .ok_or_else(|| {
            miss("revision metadata is not present in the verified acquisition cache")
        })?;
    let (metadata_commit, files, sizes) =
        revision_files_from_metadata(&body, dataset, config, split, &commit)
            .map_err(|error| miss(&error.to_string()))?;
    if metadata_commit != commit {
        return Err(miss("cached metadata names a different revision"));
    }
    let canonical_root =
        std::fs::canonicalize(&root).map_err(|_| miss("repository cache is absent"))?;
    let mut shards = Vec::with_capacity(files.len());
    let mut lengths = Vec::with_capacity(files.len());
    for path in files {
        check_hub_file_path(&path).map_err(|error| miss(&error.to_string()))?;
        let artifact = format!("hf://{dataset}@{commit}/{path}");
        let local = std::fs::canonicalize(root.join("snapshots").join(&commit).join(&path))
            .map_err(|_| miss(&format!("artifact {artifact} is not present")))?;
        if !local.starts_with(&canonical_root) {
            return Err(miss(&format!(
                "artifact {artifact} escapes the repository cache"
            )));
        }
        let expected = sizes
            .get(&path)
            .ok_or_else(|| miss(&format!("artifact {artifact} has no recorded size")))?;
        let shard = CachedShard { path, local };
        // Validate every selected shard even when a row cap later stops early.
        // Readers recheck the handle they consume rather than trusting this name.
        open_cached_shard(&shard, *expected, &format!("{label}: artifact {artifact}"))?;
        lengths.push(*expected);
        shards.push(shard);
    }
    Ok(CachedRevisionPlan {
        label,
        revision: CachedRevision { commit, shards },
        lengths,
    })
}

/// The handle whose regularity, length, and content digest are checked is the
/// handle consumed by the reader; no validated name is reopened afterwards.
fn open_cached_shard(shard: &CachedShard, expected: u64, label: &str) -> Result<std::fs::File> {
    let miss = |detail: &str| DatasetError::Validation(format!("offline mode: {label}: {detail}"));
    let mut file = aiperf_core::fsio::artifact_file::open_no_follow(&shard.local)
        .map_err(|_| miss("not a readable regular file"))?;
    let actual = file
        .metadata()
        .map_err(|_| miss("cannot inspect cached artifact"))?
        .len();
    if actual != expected {
        return Err(miss(&format!(
            "incomplete: expected {expected} bytes, found {actual}"
        )));
    }
    let verification = file
        .try_clone()
        .map_err(|_| miss("cannot retain the cached artifact for digest verification"))?;
    aiperf_core::hf_cache::verify_cached_blob_handle(&shard.local, verification)
        .map_err(|error| miss(&error.to_string()))?;
    // A cloned File shares its offset with the original. Rewind the handle the
    // row reader consumes after the digest pass reaches EOF.
    std::io::Seek::rewind(&mut file).map_err(|_| miss("cannot rewind cached artifact"))?;
    Ok(file)
}

/// Read only the verified length plus one byte to detect in-place growth.
/// Reading the held file avoids resolving a substituted cache name.
fn read_cached_body(file: std::fs::File, length: u64, label: &str) -> Result<Bytes> {
    use std::io::Read;
    let limit = length.checked_add(1).ok_or_else(|| {
        DatasetError::Validation(format!("cached artifact {label} has an unsupported size"))
    })?;
    let mut body = Vec::new();
    file.take(limit).read_to_end(&mut body)?;
    if body.len() as u64 != length {
        return Err(DatasetError::Validation(format!(
            "cached artifact {label} changed size after verification: expected {length} bytes"
        )));
    }
    Ok(Bytes::from(body))
}

/// The hub cache a cache-only load resolves against, or `None` when the load
/// may use the network.
///
/// A cache-only policy with no hub cache fails closed here rather than
/// falling back to the ambient `HF_HOME`.
fn cache_only_hub<'a>(
    config: &'a LoadConfig,
    dataset: &str,
) -> Result<Option<&'a std::path::Path>> {
    match &config.acquisition {
        AcquisitionPolicy::Network { .. } => Ok(None),
        AcquisitionPolicy::CacheOnly {
            hf_hub_cache: Some(hub),
            ..
        } => Ok(Some(hub.as_path())),
        AcquisitionPolicy::CacheOnly {
            hf_hub_cache: None, ..
        } => Err(DatasetError::Validation(format!(
            "offline mode: dataset {dataset:?} has no resolvable Hugging Face cache"
        ))),
    }
}

/// Read a pinned revision's rows from the verified cache alone.
///
/// Resolution goes through [`cached_revision_files`], so no revision metadata
/// request, `hf-hub` download or ambient-cache lookup happens. Each shard is
/// read from its canonical blob, but its reader is selected by the shard's
/// repository path: the blob name carries no extension.
#[allow(clippy::too_many_arguments)]
async fn load_cached_revision_rows(
    config: &LoadConfig,
    hub: &std::path::Path,
    dataset: &str,
    subset: &str,
    split: &str,
    max_rows: Option<usize>,
    revision: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    let source = DatasetSource::HuggingFace {
        dataset: dataset.to_owned(),
        config: subset.to_owned(),
        split: split.to_owned(),
        max_rows,
        revision: Some(revision.to_owned()),
    };
    let hub = hub.to_path_buf();
    let fetcher = config.fetcher.clone();
    let endpoint = config.acquisition.hf_endpoint().to_owned();
    let dataset = dataset.to_owned();
    let decoder = decoder.cloned();
    tokio::task::spawn_blocking(move || -> Result<Vec<RawRow>> {
        let opened = cached_revision_plan(&endpoint, &hub, fetcher.as_ref(), &source)?;
        let cached = opened.revision;
        let mut rows = Vec::new();
        for (shard, length) in cached.shards.into_iter().zip(opened.lengths) {
            if max_rows.is_some_and(|cap| rows.len() >= cap) {
                break;
            }
            let remaining = max_rows.map(|cap| cap.saturating_sub(rows.len()));
            let label = format!("hf://{dataset}@{}/{}", cached.commit, shard.path);
            let file = open_cached_shard(
                &shard,
                length,
                &format!("{}: artifact {label}", opened.label),
            )?;
            match supported_tabular_extension(&shard.path) {
                Some("jsonl") => rows.extend(read_jsonl_reader_head(
                    std::io::BufReader::new(std::io::Read::take(file, length)),
                    &shard.local,
                    remaining,
                    &label,
                    wire,
                    decoder.as_ref(),
                    decode,
                )?),
                Some("parquet") => rows.extend(read_parquet_file_head(
                    file,
                    remaining,
                    &label,
                    wire,
                    decoder.as_ref(),
                )?),
                _ => {
                    // Whole-document shards (`.json`, `.csv`) take the same
                    // label-dispatched reader as the online whole-body path.
                    let body = read_cached_body(file, length, &label)?;
                    let mut whole = rows_from_remote_bytes_with(
                        body,
                        &label,
                        remaining,
                        wire,
                        decoder.as_ref(),
                    )?;
                    if decode == RowValueDecode::Skip {
                        for row in &mut whole {
                            row.value = Value::Null;
                        }
                    }
                    rows.extend(whole);
                }
            }
        }
        if let Some(cap) = max_rows {
            rows.truncate(cap);
        }
        Ok(rows)
    })
    .await
    .map_err(|error| {
        DatasetError::Validation(format!("cached dataset read task failed: {error}"))
    })?
}

/// The Hub-reported content length for every sibling, keyed by path.
///
/// The repo-info payload carries `size` per sibling, and LFS content also
/// carries `lfs.size`; both are the downloaded content's length. That is the
/// identity a truncated cache blob violates, and it rides along with the
/// revision resolution this module already performs — so verifying it costs no
/// extra request. A sibling that omits a size is left out rather than guessed:
/// an absent size must not turn into a false mismatch.
fn sibling_file_sizes(info: &Value) -> std::collections::BTreeMap<String, u64> {
    let mut sizes = std::collections::BTreeMap::new();
    let Some(siblings) = info.get("siblings").and_then(Value::as_array) else {
        return sizes;
    };
    for sibling in siblings {
        let Some(name) = sibling.get("rfilename").and_then(Value::as_str) else {
            continue;
        };
        let size = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("size"))
            .or_else(|| sibling.get("size"))
            .and_then(Value::as_u64)
            .filter(|size| *size > 0);
        if let Some(size) = size {
            sizes.insert(name.to_owned(), size);
        }
    }
    sizes
}

// The acquisition coordinates, the wire/decoder policy, and the row bound are
// independent axes; bundling them would only move the argument list behind a
// struct that every caller then has to build.
#[allow(clippy::too_many_arguments)]
async fn load_hugging_face_revision_rows(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    max_rows: Option<usize>,
    revision: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    let read = read_hugging_face_revision_rows(
        config, dataset, subset, split, max_rows, revision, wire, decoder, decode, false,
    )
    .await?;
    Ok(read.rows)
}

/// A revision read's rows and, when it probed one row past its cap, what that
/// probe established.
struct RevisionRead {
    /// The requested rows, plus the probe row when the probe read one.
    rows: Vec<RawRow>,
    /// Why the row past the cap could not be read. Only a read that probed and
    /// had already read every requested row sets it.
    probe_failure: Option<String>,
}

/// [`load_hugging_face_revision_rows`], optionally probing one row past
/// `max_rows`.
///
/// The probe is best effort and never costs the requested rows. Every
/// requested row is read, decoded and integrity-checked exactly as an unprobed
/// read does, and any failure there fails the load. A failure that only the
/// probe row reached — row `max_rows + 1` failing to decode, or a shard read
/// solely for the probe failing to download or decode — is returned as
/// [`RevisionRead::probe_failure`] alongside the requested rows instead.
#[allow(clippy::too_many_arguments)]
async fn read_hugging_face_revision_rows(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    max_rows: Option<usize>,
    revision: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
    probe_past_cap: bool,
) -> Result<RevisionRead> {
    // The cap the probe looks past; `None` when this read does not probe.
    let probed_cap = max_rows.filter(|_| probe_past_cap);
    // Cache-only acquisition resolves through the verified cache before any
    // revision metadata request or `hf-hub` download can be issued.
    if let Some(hub) = cache_only_hub(config, dataset)? {
        let rows = load_cached_revision_rows(
            config, hub, dataset, subset, split, max_rows, revision, wire, decoder, decode,
        )
        .await?;
        // The cached read stops at the requested rows and never looks past
        // them, so a filled cap is reported as unprobed rather than guessed.
        let probe_failure = probed_cap
            .filter(|cap| rows.len() >= *cap)
            .map(|_| "cache-only acquisition does not read past the requested rows".to_owned());
        return Ok(RevisionRead {
            rows,
            probe_failure,
        });
    }
    let (commit, files, sizes) =
        resolve_hugging_face_revision_files(config, dataset, subset, split, max_rows, revision)
            .await?;
    // Every uncapped multi-shard load uses the bounded read window, whether the
    // fetcher streams through `hf-hub` or returns whole bodies:
    // `RevisionShardPlan::read` makes the same per-shard route choice as the
    // serial loop below, so the window, its concurrency selector, its abort
    // guard, and its panic classification are one contract for both.
    if max_rows.is_none() && files.len() > 1 {
        let rows = read_uncapped_revision_rows(
            config, dataset, &commit, &files, &sizes, wire, decoder, decode,
        )
        .await
        .map_err(|error| with_revision_coordinates(error, dataset, revision))?;
        return Ok(RevisionRead {
            rows,
            probe_failure: None,
        });
    }
    // A row cap carries a running budget from one shard to the next: the read
    // can stop inside any shard, and a shard whose download started before the
    // cap was known may never be read. Capped runs and single-shard splits
    // therefore read serially on the calling task, downloading each shard only
    // after the previous shard's cap check, so they download exactly the shards
    // they read. A probing read budgets one row more than the cap.
    let read_cap = max_rows.map(|cap| match probed_cap {
        Some(_) => cap.saturating_add(1),
        None => cap,
    });
    let mut rows = Vec::new();
    let mut probe_failure = None;
    for path in &files {
        if read_cap.is_some_and(|cap| rows.len() >= cap) {
            break;
        }
        // Once the cap is filled, the only row left in budget is the probe,
        // so this shard holds no requested row and its failure is the probe's.
        let probe_only = probed_cap.is_some_and(|cap| rows.len() >= cap);
        let source = match shard_plan(config, dataset, &commit, path, &sizes)
            .download()
            .await
        {
            Ok(source) => source,
            Err(error) if probe_only && is_probe_tolerable(&error) => {
                probe_failure =
                    Some(with_revision_coordinates(error, dataset, revision).to_string());
                break;
            }
            Err(error) => return Err(with_revision_coordinates(error, dataset, revision)),
        };
        let remaining = read_cap.map(|cap| cap.saturating_sub(rows.len()));
        let label = format!("hf://{dataset}@{commit}/{path}");
        // `ShardDownload` is a path or a reference-counted body, so keeping
        // one for the requested-rows re-read below copies no shard bytes.
        let retained = probed_cap.map(|_| source.clone());
        match read_revision_shard(source, path, remaining, &label, wire, decoder, decode).await {
            Ok(shard_rows) => rows.extend(shard_rows),
            Err(error) if probe_only && is_probe_tolerable(&error) => {
                probe_failure =
                    Some(with_revision_coordinates(error, dataset, revision).to_string());
                break;
            }
            Err(probe_error) => {
                let (Some(cap), Some(source)) = (probed_cap, retained) else {
                    return Err(with_revision_coordinates(probe_error, dataset, revision));
                };
                if !is_probe_tolerable(&probe_error) {
                    return Err(with_revision_coordinates(probe_error, dataset, revision));
                }
                // This shard holds requested rows as well as, possibly, the
                // probe row. Re-read only the requested rows with the same
                // reader: a failure there belongs to them and fails the load.
                let requested = cap.saturating_sub(rows.len());
                let shard_rows = read_revision_shard(
                    source,
                    path,
                    Some(requested),
                    &label,
                    wire,
                    decoder,
                    decode,
                )
                .await
                .map_err(|error| with_revision_coordinates(error, dataset, revision))?;
                let filled = shard_rows.len() >= requested;
                rows.extend(shard_rows);
                if filled {
                    // Every requested row read cleanly, so only the probe row
                    // can have failed.
                    probe_failure =
                        Some(with_revision_coordinates(probe_error, dataset, revision).to_string());
                    break;
                }
                // The requested rows read cleanly and the shard ended before
                // the cap, so the probe row was never in it: continue as an
                // unprobed read would.
            }
        }
    }
    if let Some(cap) = read_cap {
        rows.truncate(cap);
    }
    Ok(RevisionRead {
        rows,
        probe_failure,
    })
}

/// Whether a failure confined to the probe row may be tolerated.
///
/// A cancellation or task panic belongs to the run, not to the probe row, so
/// either always propagates.
fn is_probe_tolerable(error: &DatasetError) -> bool {
    match error {
        DatasetError::Cancelled(_) => false,
        DatasetError::TaskFailed { reason, .. }
            if matches!(*reason, "task was cancelled" | "task panicked") =>
        {
            false
        }
        _ => true,
    }
}

const MAX_HF_SHARD_READ_CONCURRENCY: usize = 64;
/// @env type: usize (1..=64)
/// @env default: const
/// @env description: Maximum overlapping shard reads for an uncapped, multi-shard Hugging Face revision-artifact load. Unset or empty uses 8. Set 1 to disable overlap without changing the loaded rows or their order; values through 64 are accepted. Non-Unicode, unparseable, zero, and greater-than-64 values fail that load with an error naming the variable. Read per load, never cached. This bounds read count, not bytes or peak RSS; completed shard vectors can remain buffered behind an earlier shard. Capped and single-shard loads do not consult it. Set it uniformly across every process in a distributed run.
const HF_SHARD_READ_CONCURRENCY_ENV: &str = "AIPERF_DATASET_HF_SHARD_READ_CONCURRENCY";
/// Default shard reads kept in flight while an uncapped revision split is read.
///
/// Independent downloads and decodes may overlap, but neither a wall-time
/// improvement nor a peak-RSS improvement is established. This modest count
/// bounds concurrent reads, not total bytes: completed shard vectors can remain
/// resident behind an earlier shard until they are consumed.
const DEFAULT_HF_SHARD_READ_CONCURRENCY: usize = 8;

fn parse_hf_shard_read_concurrency(
    raw: Option<&str>,
) -> std::result::Result<usize, aiperf_core::env::EnvError> {
    let Some(raw) = raw.filter(|raw| !raw.is_empty()) else {
        return Ok(DEFAULT_HF_SHARD_READ_CONCURRENCY);
    };
    raw.parse::<usize>()
        .ok()
        .filter(|value| {
            (1..=MAX_HF_SHARD_READ_CONCURRENCY).contains(value)
                && raw.bytes().all(|byte| byte.is_ascii_digit())
        })
        .ok_or_else(|| {
            aiperf_core::env::EnvError::new(
                HF_SHARD_READ_CONCURRENCY_ENV,
                "expected a decimal integer in 1..=64 (1 disables shard-read overlap)",
            )
        })
}

fn configured_hf_shard_read_concurrency() -> Result<usize> {
    let raw = aiperf_core::env::read_raw(HF_SHARD_READ_CONCURRENCY_ENV)?;
    parse_hf_shard_read_concurrency(raw.as_deref()).map_err(DatasetError::from)
}

/// Everything one revision shard read needs, owned so it can run on its own
/// task.
struct RevisionShardPlan {
    endpoint: String,
    dataset: String,
    commit: String,
    path: String,
    expected_size: Option<u64>,
    streams: bool,
    progress: bool,
    fetcher: std::sync::Arc<dyn crate::dataset::DatasetFetcher>,
    bearer_token: Option<String>,
    wire: WireRetention,
    decoder: Option<TypedRowDecoder>,
    decode: RowValueDecode,
}

impl RevisionShardPlan {
    /// Read this shard's rows exactly as the serial loop does: through
    /// `hf-hub` when the fetcher streams, otherwise through the injected
    /// fetcher's whole-body fetch.
    async fn read(self) -> Result<Vec<RawRow>> {
        let label = format!("hf://{}@{}/{}", self.dataset, self.commit, self.path);
        if self.streams {
            // `load_hf_file_streaming` returns `None` for formats it does not
            // stream (`json`, `csv`), which fall through to the whole-body
            // fetch below — the same decision the serial loop makes.
            if let Some(rows) = load_hf_file_streaming(
                &self.endpoint,
                &self.dataset,
                &self.commit,
                &self.path,
                self.expected_size,
                self.progress,
                None,
                &label,
                self.wire,
                self.decoder.as_ref(),
                self.decode,
            )
            .await?
            {
                return Ok(rows);
            }
        }
        let url = dataset_file_url(&self.endpoint, &self.dataset, &self.commit, &self.path)?;
        let key = hf_file_cache_key(&self.endpoint, &self.dataset, &self.commit, &self.path);
        let body = self
            .fetcher
            .fetch(url.as_str(), &key, self.bearer_token.as_deref())
            .await?;
        let mut rows =
            rows_from_remote_bytes_with(body, &label, None, self.wire, self.decoder.as_ref())?;
        if self.decode == RowValueDecode::Skip {
            for row in &mut rows {
                row.value = Value::Null;
            }
        }
        Ok(rows)
    }
}

/// Read every shard of an uncapped revision split with a bounded read window.
///
/// `files` is sorted, so shard order is the resolved order. Shards are
/// consumed in that order, which makes the row sequence and every per-shard
/// row index exactly the serial read's, and makes the first failing shard in
/// read order the error the caller sees. The configured window contains eight
/// shards by default and can be reduced to one, bounding concurrent descriptors
/// and resident shard buffers without changing the row sequence. A read that
/// fails, by returning an error or by panicking, stops the window from starting
/// any further shard, even while earlier shards are still being consumed.
#[allow(clippy::too_many_arguments)]
async fn read_uncapped_revision_rows(
    config: &LoadConfig,
    dataset: &str,
    commit: &str,
    files: &[String],
    sizes: &std::collections::BTreeMap<String, u64>,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    read_revision_window(
        config, dataset, commit, files, sizes, wire, decoder, decode, stop,
    )
    .await
}

/// [`read_uncapped_revision_rows`] over a caller-owned stop flag.
///
/// A raised flag stops the window from starting any further shard, including
/// during the initial fill. The window never reports success with shards left
/// unread: a raised flag always leaves its failing read queued, so an empty
/// queue with shards unread breaks that invariant and fails closed.
#[allow(clippy::too_many_arguments)]
async fn read_revision_window(
    config: &LoadConfig,
    dataset: &str,
    commit: &str,
    files: &[String],
    sizes: &std::collections::BTreeMap<String, u64>,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<Vec<RawRow>> {
    let window = configured_hf_shard_read_concurrency()?.min(files.len());
    let progress = window == 1;
    let plan = |path: &str| RevisionShardPlan {
        endpoint: config.acquisition.hf_endpoint().to_owned(),
        dataset: dataset.to_owned(),
        commit: commit.to_owned(),
        path: path.to_owned(),
        expected_size: sizes.get(path).copied(),
        streams: config.fetcher.allows_hf_hub_streaming(),
        progress,
        fetcher: std::sync::Arc::clone(&config.fetcher),
        bearer_token: config.bearer_token.clone(),
        wire,
        decoder: decoder.cloned(),
        decode,
    };
    // Owned by a guard so every exit path — both error returns below and the
    // success path — aborts the shard reads still queued. Dropping a
    // `JoinHandle` detaches rather than cancels its task, so the abort has to
    // be structural; see [`PendingShardReads`].
    let mut pending = PendingShardReads::with_capacity(window);
    // A spawned read publishes its failure as soon as it fails or panics, even
    // while an earlier shard is still being consumed. Consumption keeps
    // awaiting the in-order prefix so the first failing shard in read order
    // still wins, but a known failure stops the window from starting any
    // further shard, including during the initial fill.
    let spawn_read = |path: &str| {
        let read = plan(path).read();
        let mut failure = StopOnFailure(Some(std::sync::Arc::clone(&stop)));
        tokio::spawn(async move {
            let result = read.await;
            if result.is_ok() {
                failure.disarm();
            }
            result
        })
    };
    let mut next = 0usize;
    let mut rows = Vec::new();
    while pending.len() < window
        && next < files.len()
        && !stop.load(std::sync::atomic::Ordering::Acquire)
    {
        pending.push_back((next, spawn_read(&files[next])));
        next += 1;
    }
    while let Some((index, handle)) = pending.queue.front_mut() {
        let index = *index;
        // Retain the awaited handle in the guard until it completes, so
        // dropping the load future also aborts this read rather than detaching it.
        let result = handle.await;
        pending.queue.pop_front();
        let shard_rows = match result {
            Ok(Ok(shard_rows)) => shard_rows,
            // Consumption is in shard order, so this is the first shard error
            // in read order. Stop starting new shards.
            Ok(Err(error)) => return Err(error),
            Err(join_error) => {
                let label = format!("hf://{dataset}@{commit}/{}", files[index]);
                return Err(shard_task_error(label, join_error));
            }
        };
        rows.extend(shard_rows);
        if next < files.len() && !stop.load(std::sync::atomic::Ordering::Acquire) {
            pending.push_back((next, spawn_read(&files[next])));
            next += 1;
        }
    }
    // A drained queue with shards unread means the stop flag was raised
    // without a queued failure to report. Fail closed instead of returning a
    // split with missing shards as success.
    if let Some(unread) = files.get(next) {
        return Err(DatasetError::TaskFailed {
            task: format!("hf://{dataset}@{commit}/{unread}"),
            reason: "read window stopped before reading this shard",
        });
    }
    Ok(rows)
}

fn shard_task_error(task: String, error: tokio::task::JoinError) -> DatasetError {
    DatasetError::TaskFailed {
        task,
        reason: if error.is_panic() {
            "task panicked"
        } else {
            "task was cancelled"
        },
    }
}

/// Name the shard a failed serial revision read was working on.
///
/// The blocking task in [`load_revision_jsonl_source`] returns no value when it
/// panics or is cancelled, so the shard it had reached is recorded out of band.
/// `labels` is indexed by that record; a task that failed before starting any
/// shard falls back to the repository coordinate.
fn revision_source_task_error(
    labels: &[String],
    current: usize,
    repository: String,
    error: tokio::task::JoinError,
) -> DatasetError {
    shard_task_error(labels.get(current).cloned().unwrap_or(repository), error)
}

/// The shard-read queue, aborting every still-running async task on drop.
///
/// Dropping a [`tokio::task::JoinHandle`] detaches its task instead of
/// cancelling it, so an early return would leave the remaining shard reads
/// downloading and decoding behind the caller's back. The consume loop returns
/// through two error paths and the success path, each of which can leave
/// entries queued; owning the queue in a `Drop` guard makes the abort
/// structural on all of them instead of repeating it at each exit. The awaited
/// handle remains in the queue, so dropping the load future also aborts it.
/// `Drop` runs on a panic as well, and `abort` is non-blocking.
///
/// `abort` cancels an async shard read at its next await point. It cannot
/// cancel the work underneath a streaming shard: `load_hf_file_streaming` runs
/// the `hf-hub` download and the decode on `spawn_blocking`, and Tokio cannot
/// abort a blocking task that has already started. Aborting the outer task
/// drops that join handle, which detaches the blocking download; it runs to
/// completion and may still
/// populate the shared Hugging Face cache after the load has failed.
///
/// That is bounded and idempotent rather than a correctness hazard: at most the
/// configured window minus one prefetched blocking reads can outlive a failed
/// load (the failed read is removed before returning), and each writes
/// only the content-addressed cache entry for
/// a `(dataset, commit, path)` triple that revision resolution already fixed.
/// Dropping the load future can leave a full window of blocking reads running,
/// including the one being awaited; abort does not promise blocking I/O stops.
/// The write cannot corrupt the cache or change the failed run's artifact, and
/// it does not delay the load's return because nothing awaits the detached
/// read.
struct PendingShardReads {
    queue: VecDeque<(usize, tokio::task::JoinHandle<Result<Vec<RawRow>>>)>,
}

impl PendingShardReads {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            queue: VecDeque::with_capacity(capacity),
        }
    }

    fn len(&self) -> usize {
        self.queue.len()
    }

    fn push_back(&mut self, entry: (usize, tokio::task::JoinHandle<Result<Vec<RawRow>>>)) {
        self.queue.push_back(entry);
    }
}

impl Drop for PendingShardReads {
    fn drop(&mut self) {
        for (_, handle) in self.queue.drain(..) {
            handle.abort();
        }
    }
}

/// Raises the read window's stop flag unless its read succeeded.
///
/// A spawned read can fail by returning an error or by panicking; a panic
/// unwinds through the task without returning, so the flag is raised on drop
/// rather than after the await. The read disarms it only on success.
struct StopOnFailure(Option<std::sync::Arc<std::sync::atomic::AtomicBool>>);

impl StopOnFailure {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for StopOnFailure {
    fn drop(&mut self) {
        if let Some(stop) = self.0.take() {
            stop.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

// Load an unpinned Hugging Face dataset through the Dataset Viewer, falling
// back to revision artifacts at main when the viewer is unavailable.
#[allow(clippy::too_many_arguments)]
async fn load_hugging_face_rows(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    max_rows: Option<usize>,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    match load_datasets_server_rows(
        config, dataset, subset, split, None, max_rows, wire, decoder, decode,
    )
    .await
    {
        Ok(rows) => Ok(rows),
        Err(rows_error) => {
            // A `429` is a transient throttle of a Viewer that is still up, and
            // a revision-change refusal is a transient condition that a retry
            // re-learns. The repository-artifact fallback is a different
            // acquisition — whole Parquet/JSONL shards instead of 100-row pages,
            // with stored column values instead of the Viewer's asset
            // references — so taking it on either would both change the artifact
            // and (for a throttle) increase load against a service that just
            // asked for less. Surface them instead; bounded retry of the
            // throttled request belongs to the fetch layer.
            if is_viewer_throttle(&rows_error) {
                return Err(viewer_throttle_error(dataset, subset, split, &rows_error));
            }
            if is_viewer_retryable(&rows_error) {
                return Err(rows_error);
            }
            warn_dataset_viewer_fallback(dataset, subset, split, &rows_error);
            load_viewer_fallback_rows(
                config,
                dataset,
                subset,
                split,
                max_rows,
                wire,
                decoder,
                decode,
                &rows_error,
            )
            .await
        }
    }
}

/// Read the Viewer-unavailable fallback's one bounded batch from the
/// repository artifacts at main, and record what its row cap did.
///
/// The read takes ONE row past the cap. The Viewer page that would have
/// carried `num_rows_total` has already failed, so this extra row is the only
/// way to prove the cap actually discarded something: an exact-fit source
/// returns exactly `cap` rows, and recording that as truncation would tell the
/// author to raise a cap that discarded nothing. The probe row is dropped
/// before the batch is returned.
///
/// The probe never costs the requested rows: a failure that only the probe
/// reached returns the requested rows and records the outcome as
/// [`RowCapOutcome::Unknown`], with a warning naming the failure. Any failure
/// in the requested rows fails the load, exactly as an unprobed read would.
#[allow(clippy::too_many_arguments)]
async fn load_viewer_fallback_rows(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    row_cap: Option<usize>,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
    rows_error: &DatasetError,
) -> Result<Vec<RawRow>> {
    let RevisionRead {
        mut rows,
        probe_failure,
    } = read_hugging_face_revision_rows(
        config,
        dataset,
        subset,
        split,
        row_cap,
        UNPINNED_REVISION,
        wire,
        decoder,
        decode,
        true,
    )
    .await
    .map_err(|parquet_error| {
        DatasetError::Validation(format!(
            "Hugging Face dataset {dataset:?} (config {subset:?}, split {split:?}) \
             failed via the /rows API ({rows_error}) and the Parquet fallback \
             ({parquet_error})"
        ))
    })?;
    let outcome = if probe_failure.is_some() {
        RowCapOutcome::Unknown
    } else if row_cap.is_some_and(|cap| rows.len() > cap) {
        RowCapOutcome::Truncated
    } else {
        RowCapOutcome::Exhausted
    };
    if let Some(cap) = row_cap {
        rows.truncate(cap);
    }
    warn_viewer_fallback_row_cap(
        dataset,
        subset,
        split,
        row_cap,
        rows.len(),
        outcome == RowCapOutcome::Truncated,
        probe_failure.as_deref(),
    );
    if let Some(cell) = &config.row_cap_bounded_source_cell {
        match outcome {
            RowCapOutcome::Truncated => cell.record_truncated(),
            RowCapOutcome::Exhausted => cell.record_exhausted(),
            RowCapOutcome::Unknown => cell.record_unknown(),
        }
    }
    Ok(rows)
}

/// Whether a Dataset Viewer `/rows` failure is a transient throttle rather than
/// the Viewer being unavailable.
///
/// A `429` means the Viewer is up and asking this client to slow down. The
/// repository-artifact fallback is not a substitute for it: it downloads whole
/// Parquet/JSONL shards instead of 100-row pages and reads stored column values
/// (media arrives as inline base64 rather than an asset URL), so the artifact
/// differs in shape and size. Escalating to that path on a throttle would both
/// change the artifact and increase load against a service that just asked for
/// less, so a throttle is surfaced instead of falling back.
fn is_viewer_throttle(error: &DatasetError) -> bool {
    matches!(error, DatasetError::HttpStatus { status: 429, .. })
}

/// Whether a `/rows` failure is a transient condition the repository-artifact
/// fallback must not substitute for.
///
/// A throttle (`429`) and a revision-change refusal are both retryable: the same
/// run may succeed later, and the fallback changes the artifact (media columns
/// become inline base64), so neither may silently take it. Every other error —
/// a `404`, a gated `403`, malformed JSON — is a definite answer the fallback
/// may still serve.
fn is_viewer_retryable(error: &DatasetError) -> bool {
    is_viewer_throttle(error) || matches!(error, DatasetError::Transient(_))
}

/// The error surfaced when the Dataset Viewer throttles a `/rows` request.
///
/// A throttle is transient, so the error is [`DatasetError::Transient`] rather
/// than a validation failure: the same run may succeed later. It names the
/// acquisition path AIPerf refused to substitute so the operator does not
/// mistake the failure for a missing or malformed dataset.
fn viewer_throttle_error(
    dataset: &str,
    subset: &str,
    split: &str,
    rows_error: &DatasetError,
) -> DatasetError {
    DatasetError::Transient(format!(
        "Hugging Face Dataset Viewer throttled the /rows request for dataset {dataset:?} \
         (config {subset:?}, split {split:?}) ({rows_error}). AIPerf does not substitute the \
         repository-artifact fallback for a throttle: that path downloads whole Parquet/JSONL \
         shards and reads stored column values, producing a different artifact. Retry the run \
         later, or pin a revision to read the repository files deliberately."
    ))
}

/// Disclose a Dataset Viewer → repository-artifact fallback.
///
/// The fallback is not a drop-in substitute for the Viewer. It reads the stored
/// column values, so a media column arrives as inline `bytes` and is framed as a
/// base64 `data:` URL, while the Viewer serves an asset URL reference. The same
/// corpus therefore yields a byte-different, far larger `inputs.json` and
/// request payload on this path. A transient Viewer error must not change the
/// artifact silently, so every fallback site names the representation change
/// before any artifact is written.
fn warn_dataset_viewer_fallback(
    dataset: &str,
    subset: &str,
    split: &str,
    rows_error: &DatasetError,
) {
    tracing::warn!(
        dataset,
        config = subset,
        split,
        rows_error = %rows_error,
        "Hugging Face Dataset Viewer /rows failed; falling back to the repository \
         artifacts at main. The fallback reads stored column values, so media \
         columns are inlined as base64 data: URLs instead of the Viewer's asset \
         URL references; inputs.json and the request payloads differ in shape and \
         size from the Viewer path."
    );
}

/// Disclose the effective `max_rows` bound and outcome of a Viewer fallback.
///
/// Both whole-load and windowed fallbacks return one bounded artifact batch.
/// The streaming conversation build normally refills a dropped row by reading
/// the next window, but it cannot refill this batch after the cursor exhausts.
/// Every dropped row therefore shortens the corpus. The warning reports the
/// row count and whether the cap actually discarded a probe row, rather than
/// leaving that cause to the representation-change warning.
///
/// `probe_failure` is why the row past the bound could not be read; it makes
/// the end of the split unknown, so neither the truncated nor the exhausted
/// wording applies.
fn warn_viewer_fallback_row_cap(
    dataset: &str,
    subset: &str,
    split: &str,
    row_cap: Option<usize>,
    read_rows: usize,
    truncated: bool,
    probe_failure: Option<&str>,
) {
    match (row_cap, probe_failure) {
        // The requested rows were read and verified, but the probe row past
        // them was not, so whether the bound discarded anything is unknown.
        // Claiming either outcome here would contradict the shortfall
        // diagnostic, which reports this case as unknown too.
        (Some(cap), Some(probe_failure)) => tracing::warn!(
            dataset,
            config = subset,
            split,
            row_cap = cap,
            read_rows,
            probe_failure,
            "Hugging Face Dataset Viewer fallback returned {read_rows} rows under its \
             {cap}-row bound in one batch, but reading one row past the bound failed, so \
             whether further rows exist is unknown. The returned rows were read and \
             decoded under the same checks as an unprobed read. The bound is a row bound, \
             not a conversation bound: a request that caps conversations cannot refill \
             rows the composer drops, so the build can compose fewer conversations than \
             requested."
        ),
        // The probe row proved the split holds more than the bound allowed, so
        // this batch stopped short of the end. Saying it "exhausted the split"
        // here would contradict the shortfall diagnostic, which reports the cap
        // as the cause precisely because a row was discarded.
        (Some(cap), None) if truncated => tracing::warn!(
            dataset,
            config = subset,
            split,
            row_cap = cap,
            read_rows,
            "Hugging Face Dataset Viewer fallback returned {read_rows} rows under its \
             {cap}-row bound in one batch and stopped before the end of the split. The \
             bound is a row bound, not a conversation bound: a request that caps \
             conversations cannot refill rows the composer drops, so the build can \
             compose fewer conversations than requested."
        ),
        (Some(cap), None) => tracing::warn!(
            dataset,
            config = subset,
            split,
            row_cap = cap,
            read_rows,
            "Hugging Face Dataset Viewer fallback returned all {read_rows} rows of the \
             split under its {cap}-row bound in one batch and exhausted it. The bound is \
             a row bound, not a conversation bound: a request that caps conversations \
             cannot refill rows the composer drops, so the build can compose fewer \
             conversations than requested."
        ),
        (None, _) => tracing::warn!(
            dataset,
            config = subset,
            split,
            read_rows,
            "Hugging Face Dataset Viewer fallback returned all {read_rows} rows of the \
             split in one batch and exhausted it. A request that caps conversations \
             cannot refill rows the composer drops, so the build can compose fewer \
             conversations than requested."
        ),
    }
}

/// Whole-envelope acceptance gate for a Dataset Viewer `/rows` page.
///
/// Raw capture skips ignored members without numeric or depth checks, so the
/// page is walked once under the rules a whole-page `Value` decode enforced:
/// every member — overwritten duplicates and ignored siblings included — must
/// parse and satisfy the numeric-range and recursion-limit budget. This visitor
/// runs that identical `deserialize_any` walk (same parser, same
/// `remaining_depth` accounting, same `number out of range` refusal; the
/// `deserialize_any`-based error parity is the property
/// `raw_json_validation_matches_value_errors_without_retaining_a_tree` pins)
/// and keeps no whole-page tree. It is not allocation-free:
/// `serde_json` still allocates scratch while decoding escaped strings and map
/// keys, but no per-page structure survives the check.
struct EnvelopeGate;

impl<'de> serde::Deserialize<'de> for EnvelopeGate {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct EnvelopeGateVisitor;
        impl<'de> serde::de::Visitor<'de> for EnvelopeGateVisitor {
            type Value = EnvelopeGate;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("any valid JSON value")
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(EnvelopeGate)
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(EnvelopeGate)
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(EnvelopeGate)
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(EnvelopeGate)
            }
            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(EnvelopeGate)
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(EnvelopeGate)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut values: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while values.next_element::<EnvelopeGate>()?.is_some() {}
                Ok(EnvelopeGate)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut values: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while values
                    .next_entry::<serde::de::IgnoredAny, EnvelopeGate>()?
                    .is_some()
                {}
                Ok(EnvelopeGate)
            }
        }
        deserializer.deserialize_any(EnvelopeGateVisitor)
    }
}

/// One Dataset Viewer `/rows` page: the SELECTED (last) occurrences of the
/// `num_rows_total`, `partial`, and `rows` members as exact raw texts. Capture
/// is syntax-only — the whole-page [`EnvelopeGate`] ahead of it already applied
/// numeric/depth validation to every member, and structural/type validation
/// is deferred to the caller's reads of the selected members. Selection is
/// last-wins on duplicates, the same selection a whole-page `Value` map makes
/// (a derive would hard-reject them), and an overwritten earlier member is
/// never typed.
struct RowsPage {
    num_rows_total: Option<Box<RawValue>>,
    partial: Option<Box<RawValue>>,
    rows: Option<Box<RawValue>>,
}

impl<'de> serde::Deserialize<'de> for RowsPage {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RowsPageVisitor;
        impl<'de> serde::de::Visitor<'de> for RowsPageVisitor {
            type Value = RowsPage;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a Hugging Face /rows page object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<RowsPage, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut num_rows_total = None;
                let mut partial = None;
                let mut rows = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "num_rows_total" => {
                            num_rows_total = Some(map.next_value::<Box<RawValue>>()?);
                        }
                        "partial" => partial = Some(map.next_value::<Box<RawValue>>()?),
                        "rows" => rows = Some(map.next_value::<Box<RawValue>>()?),
                        _ => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(RowsPage {
                    num_rows_total,
                    partial,
                    rows,
                })
            }
        }
        deserializer.deserialize_map(RowsPageVisitor)
    }
}

/// One `/rows` entry; `row` is the row object's exact served JSON text.
/// Duplicate members keep their LAST occurrence, matching the acceptance
/// gate's map semantics. The member's presence is tri-state: outer `None`
/// is an absent `row` (the caller's per-field error), inner `None` is a
/// present JSON `null` (a served null row), and `Some(Some(raw))` is the
/// row's exact served text.
///
/// A non-object entry is read as an absent `row` rather than a decode error so
/// the entry list decodes in one pass: the caller's per-field refusal is the
/// acceptance rule for every non-object entry, and the page-envelope gate has
/// already rejected a malformed `rows` member. Decoding the entries as raw
/// texts first and re-parsing each one only to reach the same refusal cost a
/// full copy and a second parse of every entry.
///
/// Unknown entry members are discarded with [`EnvelopeGate`], the visitor the
/// page gate applied: `IgnoredAny` would skip strings without validating UTF-8
/// and numbers without a range check, and the gate's lexical key handling is
/// what the three-pass walk accepted, so using the gate here keeps both decoders
/// on the same acceptance set.
struct RowsPageEntry {
    row: Option<Option<Box<RawValue>>>,
}

impl<'de> serde::Deserialize<'de> for RowsPageEntry {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RowsPageEntryVisitor;
        impl<'de> serde::de::Visitor<'de> for RowsPageEntryVisitor {
            type Value = RowsPageEntry;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a Hugging Face /rows entry object")
            }

            // Every non-container is an entry with no `row` member; see the
            // type's documentation. `deserialize_any` reaches the same
            // `visit_map` for an object that `deserialize_map` did.
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<RowsPageEntry, E> {
                Ok(RowsPageEntry { row: None })
            }
            fn visit_i64<E: serde::de::Error>(
                self,
                _: i64,
            ) -> std::result::Result<RowsPageEntry, E> {
                Ok(RowsPageEntry { row: None })
            }
            fn visit_u64<E: serde::de::Error>(
                self,
                _: u64,
            ) -> std::result::Result<RowsPageEntry, E> {
                Ok(RowsPageEntry { row: None })
            }
            fn visit_f64<E: serde::de::Error>(
                self,
                _: f64,
            ) -> std::result::Result<RowsPageEntry, E> {
                Ok(RowsPageEntry { row: None })
            }
            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<RowsPageEntry, E> {
                Ok(RowsPageEntry { row: None })
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<RowsPageEntry, E> {
                Ok(RowsPageEntry { row: None })
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut values: A,
            ) -> std::result::Result<RowsPageEntry, A::Error> {
                while values.next_element::<EnvelopeGate>()?.is_some() {}
                Ok(RowsPageEntry { row: None })
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<RowsPageEntry, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut row = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "row" {
                        let selected = map.next_value::<Option<Box<RawValue>>>()?;
                        // An overwritten `row` is discarded but must still be
                        // validated; only the last occurrence is used.
                        if let Some(discarded) = row.replace(selected) {
                            validate_discarded_row(Some(discarded))
                                .map_err(serde::de::Error::custom)?;
                        }
                    } else {
                        map.next_value::<EnvelopeGate>()?;
                    }
                }
                Ok(RowsPageEntry { row })
            }
        }
        deserializer.deserialize_any(RowsPageEntryVisitor)
    }
}

/// One `/rows` page decoded in a single validating walk.
///
/// This visitor selects `num_rows_total` as a `Value` and the `rows` entries
/// with each row's exact served text while applying whole-page acceptance
/// rules in the same walk:
///
/// - every unselected member is discarded with [`EnvelopeGate`], the same
///   visitor the three-pass walk ran over the whole page, so the acceptance set
///   is identical rather than merely stricter: values are validated (numeric
///   range, UTF-8, nesting depth) and keys are skipped lexically, exactly as
///   before;
/// - the selected `num_rows_total` is captured as raw text and typed to `Value`
///   once at the end, so an earlier occurrence is validated by the gate rather
///   than by `Value` (a `Value` read of an overwritten member would reject a
///   raw-value sentinel the gate accepted);
/// - the selected `rows` array is walked here, capturing each entry's `row`
///   text once; each captured row is validated by [`parse_served_row`], which
///   reproduces the page decoder's envelope-relative recursion budget;
/// - a member that is overwritten by a later duplicate is validated before it
///   is dropped, so an earlier `1e999`, an over-depth value, or a lone
///   surrogate is still rejected even though only the last occurrence is used.
struct FusedRowsPage {
    num_rows_total: Option<Box<RawValue>>,
    partial: Option<Box<RawValue>>,
    rows: Option<FusedRows>,
}

/// The selected `rows` member: an entry list, or a validated marker for any
/// non-array value (the caller keeps its per-field "no rows array" refusal).
enum FusedRows {
    NotAnArray,
    Entries(Vec<RowsPageEntry>),
}

impl<'de> serde::Deserialize<'de> for FusedRowsPage {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct FusedRowsPageVisitor;
        impl<'de> serde::de::Visitor<'de> for FusedRowsPageVisitor {
            type Value = FusedRowsPage;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a Hugging Face /rows page object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<FusedRowsPage, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut num_rows_total: Option<Box<RawValue>> = None;
                let mut partial: Option<Box<RawValue>> = None;
                let mut rows: Option<FusedRows> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        // Captured as raw text and typed once at the end, so
                        // only the selected occurrence is read as a `Value`:
                        // the three-pass walk validated the rest with the gate.
                        "num_rows_total" => {
                            let selected: Box<RawValue> = map.next_value()?;
                            if let Some(discarded) = num_rows_total.replace(selected) {
                                serde_json::from_str::<EnvelopeGate>(discarded.get())
                                    .map_err(serde::de::Error::custom)?;
                            }
                        }
                        // Captured as raw text: the caller's refusal types it,
                        // so a non-boolean flag keeps that per-field error.
                        "partial" => {
                            let selected: Box<RawValue> = map.next_value()?;
                            if let Some(discarded) = partial.replace(selected) {
                                serde_json::from_str::<EnvelopeGate>(discarded.get())
                                    .map_err(serde::de::Error::custom)?;
                            }
                        }
                        "rows" => {
                            let selected = map.next_value::<FusedRows>()?;
                            if let Some(discarded) = rows.replace(selected) {
                                validate_discarded_rows(discarded)
                                    .map_err(serde::de::Error::custom)?;
                            }
                        }
                        _ => {
                            // The same gate the three-pass walk ran over the
                            // whole page: values are validated and keys are
                            // skipped lexically, so an unselected member keeps
                            // exactly the acceptance it had before.
                            map.next_value::<EnvelopeGate>()?;
                        }
                    }
                }
                Ok(FusedRowsPage {
                    num_rows_total,
                    partial,
                    rows,
                })
            }
        }
        // `deserialize_map` keeps `RowsPage`'s refusal for a non-object page;
        // the gate accepted any top-level value and this type does not.
        deserializer.deserialize_map(FusedRowsPageVisitor)
    }
}

impl<'de> serde::Deserialize<'de> for FusedRows {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct FusedRowsVisitor;
        impl<'de> serde::de::Visitor<'de> for FusedRowsVisitor {
            type Value = FusedRows;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON value")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<FusedRows, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut entries = Vec::new();
                while let Some(entry) = seq.next_element::<RowsPageEntry>()? {
                    entries.push(entry);
                }
                Ok(FusedRows::Entries(entries))
            }

            // Any non-array is already parsed and validated by
            // `deserialize_any`; a container still has to be drained so its
            // members are validated too, with the gate's own key handling.
            fn visit_map<A>(self, mut map: A) -> std::result::Result<FusedRows, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                while map
                    .next_entry::<serde::de::IgnoredAny, EnvelopeGate>()?
                    .is_some()
                {}
                Ok(FusedRows::NotAnArray)
            }

            fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<FusedRows, E> {
                Ok(FusedRows::NotAnArray)
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<FusedRows, E> {
                Ok(FusedRows::NotAnArray)
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<FusedRows, E> {
                Ok(FusedRows::NotAnArray)
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<FusedRows, E> {
                Ok(FusedRows::NotAnArray)
            }
            fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<FusedRows, E> {
                Ok(FusedRows::NotAnArray)
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<FusedRows, E> {
                Ok(FusedRows::NotAnArray)
            }
        }
        deserializer.deserialize_any(FusedRowsVisitor)
    }
}

/// Validate a `rows` member that a later duplicate overwrote.
fn validate_discarded_rows(rows: FusedRows) -> std::result::Result<(), serde_json::Error> {
    if let FusedRows::Entries(entries) = rows {
        for entry in entries {
            validate_discarded_row(entry.row)?;
        }
    }
    Ok(())
}

/// Validate a `row` value that a later duplicate overwrote.
///
/// The three-pass walk never typed a discarded row: the whole-page gate
/// validated it and dropped it. So it is validated here with the gate's own
/// rules, at the gate's own depth, rather than typed as a `Value` — a `Value`
/// read would reject a raw-value sentinel the gate accepted.
fn validate_discarded_row(
    row: Option<Option<Box<RawValue>>>,
) -> std::result::Result<(), serde_json::Error> {
    match row {
        Some(Some(raw)) => validate_served_row(raw.get()),
        Some(None) | None => Ok(()),
    }
}

/// Validate one served row value under the page decoder's recursion budget.
///
/// The wrapper reproduces the three levels the whole-page gate spends before it
/// reaches a row, so a discarded row is validated at the depth it actually
/// occupied in the page instead of restarting serde_json's budget.
fn validate_served_row(raw: &str) -> std::result::Result<(), serde_json::Error> {
    const PREFIX: &str = r#"{"rows":[{"row":"#;
    const SUFFIX: &str = r#"}]}"#;

    let mut wrapped = String::with_capacity(PREFIX.len() + raw.len() + SUFFIX.len());
    wrapped.push_str(PREFIX);
    wrapped.push_str(raw);
    wrapped.push_str(SUFFIX);
    serde_json::from_str::<EnvelopeGate>(&wrapped).map(|_| ())
}

/// Decode one served row value under the page decoder's recursion budget.
///
/// A row is the value of `row` in an entry object inside the `rows` array of
/// the page object, so the whole-page decoder spends three recursion levels
/// before it reaches the row. A standalone decode starts serde_json's
/// 128-level budget fresh and accepts a row nested up to 127 containers
/// (`check_recursion` decrements before it tests for zero, serde_json 1.0.151
/// `de.rs:1372-1378`); under the envelope the same row is capped at 124.
/// Wrapping it in the same three containers reproduces that accounting exactly
/// together with the parser's numeric-range, UTF-8 and surrogate validation.
/// The wrapper is the only added work, and it is three tokens around bytes the
/// caller already holds.
fn parse_served_row(raw: &str) -> std::result::Result<Value, serde_json::Error> {
    const PREFIX: &str = r#"{"rows":[{"row":"#;
    const SUFFIX: &str = r#"}]}"#;

    #[derive(serde::Deserialize)]
    struct Envelope {
        rows: [Slot; 1],
    }
    #[derive(serde::Deserialize)]
    struct Slot {
        row: Value,
    }

    let mut wrapped = String::with_capacity(PREFIX.len() + raw.len() + SUFFIX.len());
    wrapped.push_str(PREFIX);
    wrapped.push_str(raw);
    wrapped.push_str(SUFFIX);
    let Envelope { rows: [slot] } = serde_json::from_str(&wrapped)?;
    Ok(slot.row)
}

/// The facts the pager needs from one `/rows` page.
struct DecodedRowsPage {
    num_rows_total: Option<Value>,
    /// `None` is an absent, null, or non-array selected `rows` member; the
    /// caller keeps its "no rows array" refusal for all three.
    entries: Option<Vec<RowsPageEntry>>,
}

fn invalid_rows_response(error: serde_json::Error) -> DatasetError {
    DatasetError::Validation(format!("Hugging Face rows response is invalid: {error}"))
}

/// Three-pass decode: whole-page gate, raw capture, then entry parse.
fn decode_rows_page_legacy(bytes: &[u8]) -> Result<DecodedRowsPage> {
    serde_json::from_slice::<EnvelopeGate>(bytes).map_err(invalid_rows_response)?;
    let response: RowsPage = serde_json::from_slice(bytes).map_err(invalid_rows_response)?;
    // A partial conversion is not a complete split: refuse it before any row is
    // accepted, matching the streaming source's finite-mode gate.
    refuse_partial_rows_page_raw(response.partial.as_deref())?;
    let num_rows_total = response
        .num_rows_total
        .as_ref()
        .map(|raw| serde_json::from_str::<Value>(raw.get()))
        .transpose()
        .map_err(invalid_rows_response)?;
    let entries = response.rows.and_then(|raw| {
        serde_json::from_str::<Option<Vec<RowsPageEntry>>>(raw.get())
            .ok()
            .flatten()
    });
    Ok(DecodedRowsPage {
        num_rows_total,
        entries,
    })
}

/// Single-pass decode: one validating walk produces both facts.
fn decode_rows_page_fused(bytes: &[u8]) -> Result<DecodedRowsPage> {
    let page: FusedRowsPage = serde_json::from_slice(bytes).map_err(invalid_rows_response)?;
    // A partial conversion is not a complete split, so neither decoder
    // accepts rows from it.
    refuse_partial_rows_page_raw(page.partial.as_deref())?;
    // Only the selected occurrence is typed, exactly as the three-pass decode
    // types it; the gate already validated the ones it overwrote.
    let num_rows_total = page
        .num_rows_total
        .as_ref()
        .map(|raw| serde_json::from_str::<Value>(raw.get()))
        .transpose()
        .map_err(invalid_rows_response)?;
    let entries = match page.rows {
        Some(FusedRows::Entries(entries)) => Some(entries),
        Some(FusedRows::NotAnArray) | None => None,
    };
    Ok(DecodedRowsPage {
        num_rows_total,
        entries,
    })
}

/// Which walk decodes one `/rows` page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowsPageDecode {
    /// One validating walk produces both page facts.
    Fused,
    /// Whole-page gate, raw capture, then per-entry parse.
    ThreePass,
}

/// How one `/rows` paging run decodes its pages and retains their rows.
///
/// The knobs travel together because all are fixed for the whole run and none
/// is meaningful alone: the decoder decides what is validated, the retention
/// decides whether the captured wire outlives acquisition, and the value decode
/// decides whether each row's `Value` tree is built at all.
#[derive(Clone, Copy, Debug)]
struct RowsPagePolicy {
    decode: RowsPageDecode,
    retention: WireRetention,
    value_decode: RowValueDecode,
}

/// Which walk the `/rows` page is decoded with.
///
/// `AIPERF_HF_ROWS_FUSION=legacy` (or `0`) selects the three-pass decode; any
/// other value, or an unset variable, selects the fused walk. Both paths are
/// kept so the same binary can run either decoder without a rebuild.
fn rows_page_decode() -> RowsPageDecode {
    match aiperf_core::env::read_raw(ROWS_FUSION_ENV) {
        Ok(Some(value)) if matches!(value.as_str(), "legacy" | "0") => RowsPageDecode::ThreePass,
        _ => RowsPageDecode::Fused,
    }
}

/// Name of the `/rows` decode-path selector.
///
/// @env type: string (\"fused\" | \"legacy\" | \"0\")
/// @env default: fused
/// @env description: Selects the Hugging Face Dataset Viewer `/rows` page decoder. `legacy` (or `0`) runs the three-pass decode (whole-page validation gate, raw capture, per-row parse); any other value, or an unset variable, runs the fused single validating walk. Both paths produce the same rows.
const ROWS_FUSION_ENV: &str = "AIPERF_HF_ROWS_FUSION";

/// Silent wait before the single `/rows` page retry.
///
/// The Dataset Viewer throttle is a rate limit that lifts only after a stretch
/// of *zero* requests, and it is applied with a delay. Three measured trials on
/// a single egress address (with `ss` confirming no other
/// Hugging Face connection during every quiet window) each ended a burst,
/// waited 45 s with zero requests and probed once: all three probes still
/// answered `429`. After a further 60 s of zero requests a second probe
/// answered `200` in all three. One trial served 400 consecutive `200`s during
/// its burst and then answered `429` on the first request 45 s later, so the
/// block can be applied *after* the burst rather than during it. The three
/// bursts were 25 requests (all `429`), 400 (all `200`) and 75 (`200`, `500`
/// and `429`); those are burst sizes, not trigger counts. The separate, earlier
/// campaign recorded on [`ROWS_PAGE_CONCURRENCY`] saw the limit trip at 75 and
/// 300 requests but not at 400. Neither campaign shows a fixed trigger, and the
/// origin's own `500`/`502` responses perturb it.
///
/// The `429` is a CloudFront error (`server: CloudFront`,
/// `x-cache: Error from cloudfront`) carrying no `Retry-After` and no
/// `ratelimit-*` header, so there is no advertised deadline to honour; the
/// hub's `500 requests / 300 s` policy does not apply to `/rows`. A backoff
/// schedule cannot span the block regardless — each retry is itself a request
/// and sustains it — so the recovery is one silent wait followed by exactly one
/// retry. Pages are normally fetched concurrently up to
/// [`ROWS_PAGE_CONCURRENCY`], but a `429` latches the load back to one page at a
/// time and the wait runs only after the whole in-flight batch has settled, so
/// no concurrent request from this load sustains the block the wait clears.
///
/// Recovery was first observed 105 s after the burst ended. That is elapsed
/// time, not unbroken quiet: the 45 s probe was itself a request, and the
/// unbroken quiet before the recovering probe was 60 s. Nothing was probed
/// between 45 s and 105 s, so the shortest sufficient wait is unknown. 120 s
/// exceeds the 105 s observation and is twice the 60 s of unbroken quiet; the
/// margin covers that unprobed gap, the variance in the trigger and the
/// origin's health.
///
/// The wait is paid only on a `429`, at most once per throttled page on the
/// serial and windowed routes and once per throttled batch on the concurrent
/// route; a page whose one retry is still throttled fails the load instead of
/// waiting again. It is not bounded per load: a load that keeps being
/// throttled after a successful retry pays it again on each throttled page.
/// The alternative to waiting is not a different artifact: a `429` that
/// survives the wait is surfaced as a transient error and never takes the
/// repository-artifact fallback (`load_hugging_face_rows`), so the trade is a
/// 120 s stall against a failed run.
const VIEWER_THROTTLE_QUIET_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Whether a `/rows` page failure is the Viewer's rate limit.
///
/// Only `429` is the throttle. A `5xx` is a different transient failure whose
/// recovery is not established by the quiet-wait measurement, and a definite
/// answer such as `404` or a gated `403` must reach the revision fallback
/// without a wait.
fn is_viewer_page_throttled(error: &DatasetError) -> bool {
    matches!(error, DatasetError::HttpStatus { status: 429, .. })
}

/// Fetch one `/rows` page, waiting out the Viewer's rate limit once, and report
/// the revision it was served from.
///
/// Without the quiet wait, a single throttled page aborts the whole Viewer load
/// with a transient error. `load_hugging_face_rows` deliberately does not take
/// the repository-artifact fallback for a `429` — that fallback inlines media
/// columns as base64 `data:` URLs and would change `inputs.json` — so the wait is
/// what lets a throttled load finish instead of failing.
///
/// Both attempts go through the fetcher's retrying entry point, so the
/// transport's own bounded retry still applies and an unpinned page (`None`
/// cache key) still bypasses the cache; the quiet wait is layered on top for
/// the one failure that retry policy cannot span.
///
/// The paging loop uses the reported revision to learn it from the first page
/// and to verify that a later network fetch still serves that same revision. A
/// cache hit reports `revision: None`, because the entry was keyed by the
/// revision that produced it. The wait is a parameter so a test can exercise the
/// policy without a real 120 s pause.
async fn fetch_viewer_page_outcome_with_quiet_wait(
    config: &LoadConfig,
    url: &str,
    cache_key: Option<&str>,
    quiet_wait: std::time::Duration,
) -> Result<crate::dataset::fetch::FetchOutcome> {
    match config
        .fetcher
        .fetch_retrying_revisioned(url, cache_key, config.bearer_token.as_deref())
        .await
    {
        Ok(outcome) => Ok(outcome),
        Err(error) if is_viewer_page_throttled(&error) => {
            tracing::warn!(
                quiet_wait_secs = quiet_wait.as_secs(),
                error = %error,
                "Hugging Face Dataset Viewer throttled the page fetch; waiting quietly before \
                 one retry"
            );
            tokio::time::sleep(quiet_wait).await;
            config
                .fetcher
                .fetch_retrying_revisioned(url, cache_key, config.bearer_token.as_deref())
                .await
        }
        Err(error) => Err(error),
    }
}

/// Load an unpinned split through the Dataset Viewer `/rows` endpoint.
///
/// `revision` is the pinned revision when one is supplied. Every current caller
/// passes `None` (a pinned revision routes to the repository artifacts), but the
/// parameter keeps the page cache identity honest if that routing changes.
#[allow(clippy::too_many_arguments)]
async fn load_datasets_server_rows(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    revision: Option<&str>,
    max_rows: Option<usize>,
    retention: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    value_decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    load_datasets_server_rows_with(
        config,
        dataset,
        subset,
        split,
        revision,
        max_rows,
        RowsPagePolicy {
            decode: rows_page_decode(),
            retention,
            value_decode,
        },
        decoder,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn load_datasets_server_rows_with(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    revision: Option<&str>,
    max_rows: Option<usize>,
    policy: RowsPagePolicy,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    load_datasets_server_rows_paged(
        config,
        dataset,
        subset,
        split,
        revision,
        max_rows,
        policy,
        decoder,
        VIEWER_THROTTLE_QUIET_WAIT,
    )
    .await
}

/// [`load_datasets_server_rows_with`] with an explicit throttle quiet wait, so
/// a test can exercise the `429` policy without a real 120 s pause.
#[allow(clippy::too_many_arguments)]
async fn load_datasets_server_rows_paged(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    revision: Option<&str>,
    max_rows: Option<usize>,
    policy: RowsPagePolicy,
    decoder: Option<&TypedRowDecoder>,
    quiet_wait: std::time::Duration,
) -> Result<Vec<RawRow>> {
    let fused = policy.decode == RowsPageDecode::Fused;
    validate_hugging_face_coordinates(dataset, subset, split, max_rows)?;
    // Rows are appended straight into the output vector instead of collecting
    // `(Value, Bytes)` pairs and copying them into a second vector.
    let mut rows: Vec<RawRow> = Vec::new();
    let mut offset = 0_usize;
    let mut total = usize::MAX;
    // Set once the Viewer throttles. From then on pages are fetched one at a
    // time through the quiet-wait policy, exactly as the serial loop did: a
    // concurrent request issued during the silent wait would sustain the block
    // that the wait exists to clear.
    let mut serial = false;
    // The revision the walk is pinned to. Only a commit sha is immutable enough
    // to trust before the first page: a branch or tag can move, so it is never
    // seeded here and the walk learns the served revision from page 1 instead.
    // `None` means "no stable identity yet": every page is fetched fresh.
    let mut learned_revision: Option<String> = revision
        .filter(|revision| is_commit_hash(revision))
        .map(str::to_owned);
    // Whether this walk's pages may be cached. Decided from the first page: a
    // page that embeds presigned asset URLs is never cached, because a warm page
    // cache with a cold asset cache replays URLs that now answer `403`.
    let mut cache_safe = true;
    'pages: while offset < total && max_rows.is_none_or(|cap| offset < cap) {
        // The first page is fetched alone: `num_rows_total` — the only source
        // of `total` — is learned from a page, so the page count is not known
        // before one has arrived. After that the pages are independent requests
        // and are fetched concurrently, bounded by `ROWS_PAGE_CONCURRENCY`.
        let batch = if serial || total == usize::MAX {
            1
        } else {
            ROWS_PAGE_CONCURRENCY
        };
        let plan = plan_rows_pages(offset, total, max_rows, batch);
        if plan.is_empty() {
            break;
        }
        let fetch = if serial {
            RowsPageFetch::QuietWait(quiet_wait)
        } else {
            RowsPageFetch::Retrying
        };
        // The total is part of the cache key: a re-conversion of the same
        // dataset revision keeps `x-revision` but may change the row count, and
        // folding it into the key makes that a miss. It is unknown until page 1
        // arrives, so page 1 is never keyed.
        let num_rows_total = (total != usize::MAX).then_some(total);
        let results = fetch_rows_batch(
            config,
            dataset,
            subset,
            split,
            learned_revision.as_deref(),
            num_rows_total,
            cache_safe,
            &plan,
            fused,
            fetch,
        )
        .await;
        // A throttle is a property of the settled batch, not of the result the
        // consumption loop happens to reach. A `Resized` short page breaks out
        // of the loop below, so a `429` reported by a later speculative page
        // would otherwise be discarded and the next batch would re-enter
        // concurrency without the quiet wait. Latch the serial policy from the
        // whole batch before consuming it.
        let batch_throttled = results
            .iter()
            .any(|result| matches!(result, Err(error) if is_viewer_page_throttled(error)));
        if batch_throttled {
            serial = true;
        }
        // The quiet wait runs once per throttled batch: inline by the branch
        // below when the throttled page is consumed, or after the batch when a
        // short page abandoned it.
        let mut waited_for_throttle = false;
        // `plan` is in offset order and the batch yields in that order, so the
        // first failure reported here is the page the serial loop would have
        // failed on. Every request in the batch has settled by the time this
        // loop runs, which is what keeps a throttle's quiet wait silent.
        for ((page_offset, length), result) in plan.into_iter().zip(results) {
            let fetched = match result {
                Ok(fetched) => fetched,
                Err(error) if is_viewer_page_throttled(&error) => {
                    // A `QuietWait` fetch has already applied the whole policy:
                    // it waited quietly and retried once, so a `429` that
                    // survives it is exhausted. Re-handling it here would add a
                    // second quiet wait to a page that already had its one.
                    if matches!(fetch, RowsPageFetch::QuietWait(_)) {
                        return Err(error);
                    }
                    // The bounded retry already ran inside the batch fetch, so
                    // only the quiet wait and its one retry remain — the same
                    // tail `fetch_viewer_page_outcome_with_quiet_wait` applies to
                    // a serial page.
                    serial = true;
                    waited_for_throttle = true;
                    let retried = fetch_rows_page(
                        config,
                        dataset,
                        subset,
                        split,
                        learned_revision.as_deref(),
                        num_rows_total,
                        cache_safe,
                        page_offset,
                        length,
                        fused,
                        RowsPageFetch::AfterThrottle(quiet_wait),
                    )
                    .await?;
                    // A throttled page is still a network page, so it can carry
                    // the origin's revision: learn it, or refuse a mid-walk
                    // change, before the rows are accepted.
                    learn_or_verify_revision(
                        &mut learned_revision,
                        retried.revision.as_deref(),
                        retried.from_cache,
                        dataset,
                        subset,
                        split,
                    )?;
                    // The rest of this batch was requested while the limit was
                    // active; drop it and replan serially from this page.
                    // Persist after `append_rows_page` accepts the rows, as the
                    // concurrent branch does.
                    let persist_key = retried.cache_key.clone();
                    let persist_bytes = retried.bytes.clone();
                    let should_persist = !retried.from_cache && page_is_cacheable(&retried.bytes);
                    let outcome = append_rows_page(
                        retried,
                        dataset,
                        subset,
                        split,
                        fused,
                        policy,
                        decoder,
                        &mut rows,
                        &mut offset,
                        &mut total,
                    )?;
                    if should_persist && let Some(key) = persist_key.as_deref() {
                        persist_rows_page_cache(config, key, &persist_bytes).await?;
                    }
                    match outcome {
                        PageOutcome::End => break 'pages,
                        PageOutcome::Full | PageOutcome::Resized => break,
                    }
                }
                Err(error) => return Err(error),
            };
            // Learn the revision from the first network page, or refuse a page
            // that contradicts it, before any of its rows are accepted.
            let is_first_page = total == usize::MAX;
            let page_cacheable = page_is_cacheable(&fetched.bytes);
            learn_or_verify_revision(
                &mut learned_revision,
                fetched.revision.as_deref(),
                fetched.from_cache,
                dataset,
                subset,
                split,
            )?;
            if is_first_page {
                // The first page decides whether the walk may be cached at all.
                cache_safe = page_cacheable;
            }
            // Persist only after `append_rows_page` has accepted the page's
            // rows: `decode_rows_page_fused` validates the envelope's syntax
            // only, while the row-level Value checks (an out-of-range number, a
            // non-object entry, a missing `row`) and the split-size check live
            // in `append_rows_page`. Persisting first would write a page the
            // caller then refuses, poisoning that key until the revision or
            // total changes.
            let persist_key = fetched.cache_key.clone();
            let persist_bytes = fetched.bytes.clone();
            let should_persist = !fetched.from_cache && page_cacheable;
            let outcome = append_rows_page(
                fetched,
                dataset,
                subset,
                split,
                fused,
                policy,
                decoder,
                &mut rows,
                &mut offset,
                &mut total,
            )?;
            if should_persist && let Some(key) = persist_key.as_deref() {
                persist_rows_page_cache(config, key, &persist_bytes).await?;
            }
            match outcome {
                PageOutcome::Full => {}
                // The page returned a different number of rows than it was
                // asked for, so the plan's next offset is stale: replan from
                // the offset this page actually ended at.
                PageOutcome::Resized => break,
                PageOutcome::End => break 'pages,
            }
            if !(offset < total && max_rows.is_none_or(|cap| offset < cap)) {
                break;
            }
        }
        // The batch is settled, so the quiet wait is silent here. A short page
        // may have abandoned the throttled page before it was consumed; run the
        // wait now, before the next request, and let the latched serial policy
        // fetch the rest one page at a time.
        if batch_throttled
            && !waited_for_throttle
            && offset < total
            && max_rows.is_none_or(|cap| offset < cap)
        {
            tracing::warn!(
                quiet_wait_secs = quiet_wait.as_secs(),
                "Hugging Face Dataset Viewer throttled a page in the settled batch; waiting \
                 quietly before the next page"
            );
            tokio::time::sleep(quiet_wait).await;
        }
    }
    if let Some(cap) = max_rows {
        rows.truncate(cap);
    }
    Ok(rows)
}

/// How many `/rows` pages the bulk loader keeps in flight.
///
/// `datasets-server.huggingface.co/rows` publishes no rate-limit policy: a `429`
/// from it is a CloudFront error with no `Retry-After`, and the request count
/// that trips it is variable — measured at 75, 300 and (not at) 400 requests on
/// one shared egress, and sensitive to ambient origin health. The Hub's
/// `500 requests / 300 s` header governs `huggingface.co/api`, not this host, so
/// there is no documented budget to size against.
///
/// Four is therefore the smallest width that still collapses the round trips:
/// a 20-page / 2000-row load goes from 20 serial round trips to six. A load
/// issues exactly one request per page under either width, so this changes the
/// burst shape, not the request count, and the first `429` drops the whole load
/// back to the serial quiet-wait policy below.
const ROWS_PAGE_CONCURRENCY: usize = 4;

/// The length the paging loop asks a page at `offset` for.
fn rows_page_length(max_rows: Option<usize>, offset: usize) -> usize {
    max_rows
        .map(|cap| cap.saturating_sub(offset).min(100))
        .unwrap_or(100)
}

/// The next `limit` pages the serial loop would request from `offset`.
///
/// Each step assumes the page yields exactly the rows it asked for, which is
/// the Viewer's contract for a page that ends before the split's last row. A
/// page that yields a different count is reported as [`PageOutcome::Resized`]
/// and the caller replans from the offset it actually reached, so a short or
/// over-long page never shifts the rows that follow it.
fn plan_rows_pages(
    offset: usize,
    total: usize,
    max_rows: Option<usize>,
    limit: usize,
) -> Vec<(usize, usize)> {
    let mut plan = Vec::with_capacity(limit);
    let mut planned = offset;
    while planned < total && max_rows.is_none_or(|cap| planned < cap) && plan.len() < limit {
        let length = rows_page_length(max_rows, planned);
        if length == 0 {
            break;
        }
        plan.push((planned, length));
        planned += length;
    }
    plan
}

/// How one page's fetch applies the Viewer throttle policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowsPageFetch {
    /// Bounded transport retry only. The concurrent path uses this: a quiet
    /// wait is silent only when nothing else is in flight, so the batch owns
    /// the wait instead of each page.
    Retrying,
    /// The serial path's policy: bounded retry, then one silent wait and one
    /// more bounded retry. A `429` that survives it is exhausted — the caller
    /// must not re-enter [`Self::AfterThrottle`] for the same page, or the page
    /// would wait twice. The wait is carried rather than read from
    /// [`VIEWER_THROTTLE_QUIET_WAIT`] so a test can exercise the policy without
    /// a real 120 s pause; the paged loader passes the production constant.
    QuietWait(std::time::Duration),
    /// The throttle was already observed for this page, so only the silent wait
    /// and its one retry remain. The wait is carried rather than read from
    /// [`VIEWER_THROTTLE_QUIET_WAIT`] so a test can exercise the policy without
    /// a real 120 s pause. Only the concurrent batch's [`Self::Retrying`] path
    /// reaches this: a [`Self::QuietWait`] page already waited inside its own
    /// fetch.
    AfterThrottle(std::time::Duration),
}

/// One `/rows` page fetched and decoded, tagged with the request that produced
/// it.
struct FetchedRowsPage {
    offset: usize,
    length: usize,
    page: DecodedRowsPage,
    /// The origin's `x-revision`, when this page came from the network. `None`
    /// on a cache hit (the entry was keyed by the revision that produced it) and
    /// when the origin sent no header.
    revision: Option<String>,
    /// Whether the bytes came from the local cache.
    from_cache: bool,
    /// The key this page would be persisted under, when the walk is cacheable.
    /// `None` for the first page (always fetched fresh), for a walk with no
    /// revision, and for a media-bearing walk.
    cache_key: Option<String>,
    /// The raw response bytes, retained so the caller can persist them only
    /// after it has accepted the page.
    bytes: Bytes,
}

/// Fetch and decode one `/rows` page.
///
/// `revision` and `num_rows_total` are the values to key the page cache on.
/// `None` for either means the walk has not learned it yet: the page is fetched
/// fresh (never from cache) and its [`FetchedRowsPage::revision`] is the
/// origin's answer, which the caller uses to pin the rest of the walk.
///
/// `cache_safe` is `false` for a walk whose pages embed presigned asset URLs;
/// such a page is never cached (see [`page_is_cacheable`]).
///
/// The page is decoded here and **never persisted here**: the caller validates
/// the revision and the decode before it calls
/// [`crate::dataset::DatasetFetcher::persist_cache_entry`]. A page the decoder
/// refuses is therefore never written.
#[allow(clippy::too_many_arguments)]
async fn fetch_rows_page(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    revision: Option<&str>,
    num_rows_total: Option<usize>,
    cache_safe: bool,
    offset: usize,
    length: usize,
    fused: bool,
    fetch: RowsPageFetch,
) -> Result<FetchedRowsPage> {
    let mut url = dataset_viewer_url_for_endpoint(config.acquisition.hf_endpoint(), "rows")?;
    url.query_pairs_mut()
        .append_pair("dataset", dataset)
        .append_pair("config", subset)
        .append_pair("split", split)
        .append_pair("offset", &offset.to_string())
        .append_pair("length", &length.to_string());
    let cache_key = if cache_safe {
        rows_page_cache_key(
            RowsPageCacheIdentity {
                endpoint: config.acquisition.hf_endpoint(),
                dataset,
                subset,
                split,
                revision,
                num_rows_total,
            },
            offset,
            length,
        )
    } else {
        None
    };
    let outcome = match fetch {
        RowsPageFetch::Retrying => {
            config
                .fetcher
                .fetch_retrying_revisioned(
                    url.as_str(),
                    cache_key.as_deref(),
                    config.bearer_token.as_deref(),
                )
                .await?
        }
        RowsPageFetch::QuietWait(quiet_wait) => {
            fetch_viewer_page_outcome_with_quiet_wait(
                config,
                url.as_str(),
                cache_key.as_deref(),
                quiet_wait,
            )
            .await?
        }
        RowsPageFetch::AfterThrottle(quiet_wait) => {
            // The batch fetch reports the throttle without waiting, so the
            // quiet wait and its one retry happen here. Logged like the serial
            // policy's wait so every quiet wait is observable.
            tracing::warn!(
                quiet_wait_secs = quiet_wait.as_secs(),
                page_offset = offset,
                "Hugging Face Dataset Viewer throttled the page fetch; waiting quietly before \
                 one retry"
            );
            tokio::time::sleep(quiet_wait).await;
            config
                .fetcher
                .fetch_retrying_revisioned(
                    url.as_str(),
                    cache_key.as_deref(),
                    config.bearer_token.as_deref(),
                )
                .await?
        }
    };
    let quiet_wait = match fetch {
        RowsPageFetch::Retrying => None,
        RowsPageFetch::QuietWait(wait) | RowsPageFetch::AfterThrottle(wait) => Some(wait),
    };
    let outcome = refetch_excluded_cached_page(config, url.as_str(), outcome, quiet_wait).await?;
    let bytes = outcome.bytes.ok_or_else(|| {
        DatasetError::Validation(
            "dataset download answered an unconditional request with 304 Not Modified".to_owned(),
        )
    })?;
    // Both decoders are whole-page acceptance authorities: every member —
    // siblings the raw capture ignores and overwritten duplicates included —
    // must satisfy the `Value` reader's numeric, UTF-8 and depth rules before
    // any row is used. The fused walk applies them in one pass; the three-pass walk
    // applies them with the separate gate. Decoding before the caller persists
    // is what keeps a refused page (`partial: true`, malformed) out of the
    // cache.
    let page = if fused {
        decode_rows_page_fused(&bytes)?
    } else {
        decode_rows_page_legacy(&bytes)?
    };
    Ok(FetchedRowsPage {
        offset,
        length,
        page,
        revision: outcome.revision,
        from_cache: outcome.from_cache,
        cache_key,
        bytes,
    })
}

/// Fetch a planned batch of pages concurrently, yielding them in plan order.
///
/// `buffered` keeps at most `plan.len()` requests in flight and yields results
/// in plan order, so ordering is structural rather than a property of which
/// request finishes first. Every future is driven to completion before the
/// vector is returned, which is what lets the caller treat the batch as
/// quiesced — the condition a throttle's quiet wait depends on.
#[allow(clippy::too_many_arguments)]
async fn fetch_rows_batch(
    config: &LoadConfig,
    dataset: &str,
    subset: &str,
    split: &str,
    revision: Option<&str>,
    num_rows_total: Option<usize>,
    cache_safe: bool,
    plan: &[(usize, usize)],
    fused: bool,
    fetch: RowsPageFetch,
) -> Vec<Result<FetchedRowsPage>> {
    // Collect the page futures before handing them to `buffered`. Building them
    // inside `stream::iter`'s closure makes the closure higher-ranked over the
    // `&(usize, usize)` argument's lifetime, which the compiler cannot prove
    // general enough; the failure then surfaces at every `async fn load` impl
    // that reaches this function. Materializing the futures first gives them a
    // single concrete lifetime.
    let pages: Vec<_> = plan
        .iter()
        .map(|&(offset, length)| {
            fetch_rows_page(
                config,
                dataset,
                subset,
                split,
                revision,
                num_rows_total,
                cache_safe,
                offset,
                length,
                fused,
                fetch,
            )
        })
        .collect();
    futures::stream::iter(pages)
        .buffered(plan.len().max(1))
        .collect()
        .await
}

/// A page cannot advance beyond the split total it carries or the total already
/// pinning the walk. Refuse it before caching, cursor adoption, or returning rows.
fn rows_page_past_total_error(
    dataset: &str,
    subset: &str,
    split: &str,
    next: usize,
    total: usize,
) -> DatasetError {
    DatasetError::Transient(format!(
        "Hugging Face Dataset Viewer returned a page for dataset {dataset:?} \
         (config {subset:?}, split {split:?}) that advances to offset {next}, past \
         num_rows_total {total}. Refusing to accept or cache an out-of-range page; retry the load."
    ))
}

/// An empty page cannot prove end-of-split while the Viewer's own total says
/// rows remain. Refuse it as transient instead of caching or returning a prefix.
fn empty_rows_page_error(
    dataset: &str,
    subset: &str,
    split: &str,
    offset: usize,
    total: usize,
) -> DatasetError {
    DatasetError::Transient(format!(
        "Hugging Face Dataset Viewer returned an empty page for dataset {dataset:?} \
         (config {subset:?}, split {split:?}) at offset {offset}, before num_rows_total \
         {total}. Refusing to accept a truncated dataset or cache the empty page; retry the load."
    ))
}

/// What one appended page means for the paging plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageOutcome {
    /// The page yielded exactly the rows it was asked for, so the plan's next
    /// offset is still correct.
    Full,
    /// The page yielded a different number of rows than requested, so the
    /// plan's next offset is stale and the caller must replan.
    Resized,
    /// The page had no rows after the accumulated count reached the split total.
    End,
}

/// Accept one decoded page, refreshing `total` and advancing `offset` only in range.
#[allow(clippy::too_many_arguments)]
fn append_rows_page(
    fetched: FetchedRowsPage,
    dataset: &str,
    subset: &str,
    split: &str,
    fused: bool,
    policy: RowsPagePolicy,
    decoder: Option<&TypedRowDecoder>,
    rows: &mut Vec<RawRow>,
    offset: &mut usize,
    total: &mut usize,
) -> Result<PageOutcome> {
    let FetchedRowsPage {
        offset: page_start,
        length,
        page,
        ..
    } = fetched;
    // Only the SELECTED (last) members are typed — last-wins, the same
    // selection the gate's `Value` map makes — so an absent, null, or
    // differently shaped selected member keeps its per-field refusal.
    let page_total = page
        .num_rows_total
        .as_ref()
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| {
            DatasetError::Validation("Hugging Face rows response has no num_rows_total".into())
        })?;
    // The walk's bound is fixed by the first page. A later page that reports a
    // different `num_rows_total` is from another conversion of the split (a
    // re-conversion keeps `x-revision`, so this is the detectable signal).
    // Overwriting `total` here would silently truncate or extend the walk and
    // mix two conversions, so it is refused instead.
    if *total != usize::MAX && *total != page_total {
        return Err(split_size_changed_error(
            dataset, subset, split, *total, page_total,
        ));
    }
    let entries = page.entries.ok_or_else(|| {
        DatasetError::Validation("Hugging Face rows response has no rows array".into())
    })?;
    let next = *offset + entries.len();
    if next > page_total {
        return Err(rows_page_past_total_error(
            dataset, subset, split, next, page_total,
        ));
    }
    *total = page_total;
    if entries.is_empty() {
        if *offset >= page_total {
            return Ok(PageOutcome::End);
        }
        return Err(empty_rows_page_error(
            dataset, subset, split, *offset, page_total,
        ));
    }
    let resized = entries.len() != length;
    *offset = next;
    // Grow by what this page can actually contribute. `total` is the Viewer's
    // own claim, so it may not size an upfront allocation: a page can report any
    // `num_rows_total`, and reserving that many rows would abort before a single
    // row arrived. `Vec`'s geometric growth covers the rest, so a long run costs
    // a few extra reallocations rather than a capacity the Viewer chose.
    rows.reserve(entries.len());
    for (index, entry) in entries.into_iter().enumerate() {
        // Only an ABSENT `row` member is the per-field error; a present JSON
        // `null` is a served null row.
        let raw = entry
            .row
            .ok_or_else(|| DatasetError::Validation("Hugging Face row has no row object".into()))?;
        let (value, wire, typed) = match raw {
            Some(raw) => {
                // A format's typed decoder gets the served row text first. The
                // typed decode is what accepts the row here, so declining to
                // build its `Value` tree loses no validation. (The page
                // envelope does NOT do that work for the fused walk: it
                // captures `row` as a `Box<RawValue>` and leaves the
                // numeric/depth checks to `parse_served_row`, which the
                // wire-only arms below bypass.)
                let typed =
                    decoder.and_then(|decoder| decoder(page_start + index, raw.get().as_bytes()));
                let value = match typed {
                    Some(_) => Value::Null,
                    // A wire-only caller replays the captured text and never reads `value`.
                    // The page decoder validates lexical JSON; the consumer's standalone
                    // decode owns the full depth budget. `serde_json` decrements its 128-level
                    // budget before testing for zero, so standalone decoding permits 127
                    // nested containers and refuses the 128th. The three-pass decoder's
                    // whole-page `EnvelopeGate` spends three levels on the envelope, leaving
                    // 124 for a row. The fused wire-only route and the artifact route use
                    // the consumer's standalone limit of 127.
                    None if policy.value_decode == RowValueDecode::Skip => Value::Null,
                    None => {
                        // The fused walk captures row text without validating its value, so
                        // this branch validates against the envelope-relative budget. The
                        // three-pass walk validates in place before the standalone row parse.
                        if fused {
                            parse_served_row(raw.get())
                        } else {
                            serde_json::from_str::<Value>(raw.get())
                        }
                        .map_err(invalid_rows_response)?
                    }
                };
                // The capture's own buffer becomes the wire: `Box<RawValue>` to
                // `Box<str>` is a transmute in serde_json (`raw.rs:275-279`,
                // 1.0.151), and `String`/`Bytes` adopt the same allocation, so
                // the served row text is copied exactly once — into the
                // capture.
                let text: Box<str> = raw.into();
                (value, Bytes::from(String::from(text)), typed)
            }
            // The null literal's exact authored text is `null`.
            None => (Value::Null, Bytes::from_static(b"null"), None),
        };
        rows.push(RawRow {
            source_scope: None,
            // The served text is captured above either way; a releasing caller
            // drops it here so the per-row copy does not outlive acquisition.
            // A wire-only caller is its wire, so it is retained regardless.
            wire: match (policy.retention, policy.value_decode) {
                (WireRetention::Retain, _) | (_, RowValueDecode::Skip) => Some(wire),
                (WireRetention::Release, RowValueDecode::Build) => None,
            },
            value,
            session_id: None,
            group_key: None,
            typed,
            origin: RowOrigin::JsonPointer {
                path: None,
                pointer: format!("hf://{dataset}/{subset}/{split}/{}", page_start + index),
            },
        });
    }
    Ok(if resized {
        PageOutcome::Resized
    } else {
        PageOutcome::Full
    })
}

/// One revision shard's bytes, downloaded before the serial loop reads it.
#[derive(Clone)]
enum ShardDownload {
    /// A shard streamed through `hf-hub` into the shared cache.
    Local(std::path::PathBuf),
    /// A whole body fetched through the injected dataset fetcher.
    Body(Bytes),
}

/// Whether a shard takes the `hf-hub` streaming route.
///
/// Mirrors the format gate the reader applies: only JSONL and Parquet
/// stream; `json` and `csv` fall back to a whole-body
/// fetch. The decision is made before the download so the serial loop fetches a
/// shard the same way its reader expects to read it.
fn streams_through_hf_hub(config: &LoadConfig, path: &str) -> bool {
    if !config.fetcher.allows_hf_hub_streaming() {
        return false;
    }
    matches!(supported_tabular_extension(path), Some("jsonl" | "parquet"))
}

/// Everything one serial shard download needs.
struct ShardPlan {
    endpoint: String,
    dataset: String,
    commit: String,
    path: String,
    expected_size: Option<u64>,
    streams: bool,
    fetcher: std::sync::Arc<dyn crate::dataset::DatasetFetcher>,
    bearer_token: Option<String>,
}

impl ShardPlan {
    /// Download this shard without reading it.
    ///
    /// The serial loop runs one download at a time, so `hf-hub`'s own progress
    /// bar is the run's only progress and stays on.
    async fn download(self) -> Result<ShardDownload> {
        if self.streams {
            let local = prefetch_hf_file(
                &self.endpoint,
                &self.dataset,
                &self.commit,
                &self.path,
                self.expected_size,
                true,
            )
            .await?;
            return Ok(ShardDownload::Local(local));
        }
        let url = dataset_file_url(&self.endpoint, &self.dataset, &self.commit, &self.path)?;
        let key = hf_file_cache_key(&self.endpoint, &self.dataset, &self.commit, &self.path);
        let body = self
            .fetcher
            .fetch(url.as_str(), &key, self.bearer_token.as_deref())
            .await?;
        Ok(ShardDownload::Body(body))
    }
}

/// Build the owned download plan for one resolved shard.
fn shard_plan(
    config: &LoadConfig,
    dataset: &str,
    commit: &str,
    path: &str,
    sizes: &std::collections::BTreeMap<String, u64>,
) -> ShardPlan {
    ShardPlan {
        endpoint: config.acquisition.hf_endpoint().to_owned(),
        dataset: dataset.to_owned(),
        commit: commit.to_owned(),
        path: path.to_owned(),
        expected_size: sizes.get(path).copied(),
        streams: streams_through_hf_hub(config, path),
        fetcher: std::sync::Arc::clone(&config.fetcher),
        bearer_token: config.bearer_token.clone(),
    }
}

/// Read a downloaded shard's first `max_rows` rows, exactly as the serial loop
/// did: jsonl by line, parquet by seeked row groups.
async fn read_revision_shard(
    source: ShardDownload,
    path: &str,
    max_rows: Option<usize>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    match source {
        ShardDownload::Local(local) => {
            read_hf_file_head(local, path, max_rows, label, wire, decoder, decode).await
        }
        ShardDownload::Body(body) => {
            // Preserve main's wire-only projection on the whole-body fallback too.
            let mut rows = rows_from_remote_bytes_with(body, label, max_rows, wire, decoder)?;
            if decode == RowValueDecode::Skip {
                for row in &mut rows {
                    row.value = Value::Null;
                }
            }
            Ok(rows)
        }
    }
}

/// Download an HF revision file through `hf-hub` (cached, shared with the HF
/// cache) without reading it. `progress` is hf-hub's own bar; see
/// [`download_dataset_file_checked`].
async fn prefetch_hf_file(
    endpoint: &str,
    dataset: &str,
    commit: &str,
    path: &str,
    expected_size: Option<u64>,
    progress: bool,
) -> Result<std::path::PathBuf> {
    // A panicking or cancelled download names its shard, never its payload:
    // fetcher panics can contain credentials or URLs.
    let label = format!("hf://{dataset}@{commit}/{path}");
    let endpoint = endpoint.to_owned();
    let (dataset, commit, path) = (dataset.to_owned(), commit.to_owned(), path.to_owned());
    tokio::task::spawn_blocking(move || {
        download_dataset_file_checked(&endpoint, &dataset, &commit, &path, expected_size, progress)
    })
    .await
    .map_err(|error| shard_task_error(label, error))?
}

/// Download and read one shard for the bounded revision-read window.
/// Returns `None` for formats that use the whole-body fallback.
#[allow(clippy::too_many_arguments)]
async fn load_hf_file_streaming(
    endpoint: &str,
    dataset: &str,
    commit: &str,
    path: &str,
    expected_size: Option<u64>,
    progress: bool,
    max_rows: Option<usize>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Option<Vec<RawRow>>> {
    let is_jsonl = supported_tabular_extension(path) == Some("jsonl");
    let is_parquet = supported_tabular_extension(path) == Some("parquet");
    if !is_jsonl && !is_parquet {
        return Ok(None);
    }
    let local = prefetch_hf_file(endpoint, dataset, commit, path, expected_size, progress).await?;
    read_hf_file_head(local, path, max_rows, label, wire, decoder, decode)
        .await
        .map(Some)
}

/// Read only the first `max_rows` rows of a downloaded shard — jsonl by line,
/// parquet by seeked row groups — so a giant shard is never fully loaded or
/// parsed.
async fn read_hf_file_head(
    local: std::path::PathBuf,
    path: &str,
    max_rows: Option<usize>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    let is_jsonl = supported_tabular_extension(path) == Some("jsonl");
    // The decoder is an `Arc` so it can move onto the blocking worker with the
    // owned label. Keep a second label for the join-error diagnostic.
    let task_label = label.to_owned();
    let (label, decoder) = (label.to_owned(), decoder.cloned());
    tokio::task::spawn_blocking(move || -> Result<Vec<RawRow>> {
        if is_jsonl {
            read_jsonl_head(&local, max_rows, &label, wire, decoder.as_ref(), decode)
        } else {
            // Parquet's re-encoded projection is the wire, so its Value decode
            // is never skippable here.
            read_parquet_head(&local, max_rows, &label, wire, decoder.as_ref())
        }
    })
    .await
    .map_err(|error| shard_task_error(task_label, error))?
}

/// Fail a revision-pinned shard download fast when offline mode is set and the
/// file is absent from the local Hugging Face cache. `cached` is the result of
/// the lookup `ApiRepo::get` performs before any network attempt (hf-hub 0.5.0
/// `api/sync.rs:758-764` → `CacheRepo::get`, `lib.rs:141-151`), so `None` is
/// precisely the case that would hit the network under an explicit offline
/// directive. The message mirrors the tokenizer lane's not-cached remedy
/// (`aiperf_core::tokenizers`).
fn reject_offline_cache_miss(
    dataset: &str,
    commit: &str,
    path: &str,
    cached: Option<std::path::PathBuf>,
) -> Result<()> {
    if cached.is_some() {
        return Ok(());
    }
    Err(DatasetError::Validation(format!(
        "dataset file hf://{dataset}@{commit}/{path} is not present in the Hugging Face \
         cache and HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE is set. Run online once to populate \
         the cache, or unset HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE."
    )))
}

/// True when `revision` is already a commit hash — the only revision form
/// Python's `hf_hub_download` serves straight from the cache without
/// revalidating against the Hub (`REGEX_COMMIT_HASH = ^[0-9a-f]{40}$`,
/// huggingface_hub's rule).
fn is_commit_hash(revision: &str) -> bool {
    revision.len() == 40
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// The persistent-cache key for a revision's metadata.
///
/// Only a commit sha names immutable content. A branch or tag can move, so its
/// mapping is never cached: a permanent entry would pin the loader to a stale
/// head forever. The fallback path resolves `main` through here, so this is the
/// unpinned case in practice.
///
/// This is the single owner of the key's wire format: fixtures that seed the
/// revision-metadata cache derive the key here instead of re-spelling it, so a
/// payload-shape change cannot leave a seed behind on the old name.
pub fn revision_cache_key(endpoint: &str, dataset: &str, revision: &str) -> Option<String> {
    // The cache key identifies the metadata payload shape, including sizes;
    // a size-less entry cannot satisfy callers that depend on those sizes.
    let endpoint = hf_endpoint_cache_component(endpoint);
    is_commit_hash(revision).then(|| format!("hf-revision-blobs:{endpoint}:{dataset}:{revision}"))
}

/// The commit the local cache's `refs/<revision>` currently names — the same
/// ref file hf-hub's `CacheRepo::get` resolves first (`lib.rs:155-165`).
fn cached_ref_commit(cache: &hf_hub::Cache, dataset: &str, revision: &str) -> Option<String> {
    let ref_file = cache
        .path()
        .join(format!("datasets--{}", dataset.replace('/', "--")))
        .join("refs")
        .join(revision);
    std::fs::read_to_string(ref_file)
        .ok()
        .map(|commit| commit.trim().to_owned())
        .filter(|commit| !commit.is_empty())
}

/// huggingface_hub's revalidation budget (`HF_HUB_ETAG_TIMEOUT`,
/// `_as_int(env) or DEFAULT_ETAG_TIMEOUT = 10` — huggingface_hub's rule).
/// The branch-head check is the only Hub call a
/// warm-cache run makes, and it must never hang one: hf-hub 0.5.0 builds its
/// client with every timeout unset (ureq 3.4 `config.rs:970-983`), so the
/// deadline is applied per request here.
fn etag_timeout() -> std::time::Duration {
    let seconds = std::env::var("HF_HUB_ETAG_TIMEOUT")
        .ok()
        .and_then(|value| value.trim().parse::<i64>().ok())
        .filter(|seconds| *seconds > 0)
        .unwrap_or(10);
    std::time::Duration::from_secs(seconds as u64)
}

/// The Hub's repo-info answer, pared to what the revalidation needs: the
/// head commit plus each file's content etag. The repo-info endpoint reports
/// LFS content as `lfs.sha256` (verified against the live Hub and
/// huggingface_hub; `oid` is the tree API's
/// spelling), and an LFS file's `blobId` is the *pointer's* git hash, not
/// the content's — the value hf-hub stores the blob under is the download's
/// `x-linked-etag` header (`api/sync.rs:531-545`).
struct BranchHead {
    commit: String,
    etags: Vec<(String, String)>,
    /// Hub-reported content length per file, from the same payload. `None` for
    /// a sibling that does not report one.
    sizes: Vec<(String, u64)>,
}

/// Hub-supplied hashes become cache path components; accept only the shapes
/// the Hub actually uses (lowercase hex: a 40-char git blob id or a 64-char
/// sha256) so a malformed or hostile payload can never traverse the cache
/// layout.
fn is_hub_hash(value: &str) -> bool {
    (value.len() == 40 || value.len() == 64)
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn parse_branch_head(body: &serde_json::Value) -> Option<BranchHead> {
    let commit = body
        .get("sha")?
        .as_str()
        .filter(|sha| is_hub_hash(sha))?
        .to_owned();
    let mut etags = Vec::new();
    let mut sizes = Vec::new();
    for sibling in body.get("siblings")?.as_array()? {
        let name = sibling.get("rfilename")?.as_str()?;
        let etag = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("sha256").or_else(|| lfs.get("oid")))
            .or_else(|| sibling.get("blobId"))
            .or_else(|| sibling.get("blob_id"))
            .and_then(serde_json::Value::as_str)
            .filter(|etag| is_hub_hash(etag));
        if let Some(etag) = etag {
            etags.push((name.to_owned(), etag.to_owned()));
        }
        let size = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("size"))
            .or_else(|| sibling.get("size"))
            .and_then(serde_json::Value::as_u64)
            .filter(|size| *size > 0);
        if let Some(size) = size {
            sizes.push((name.to_owned(), size));
        }
    }
    Some(BranchHead {
        commit,
        etags,
        sizes,
    })
}

/// Reuse already-cached content for the branch's new head the way
/// huggingface_hub does (an unchanged etag is re-linked,
/// never re-downloaded): point `snapshots/<commit>/<path>` at the existing
/// blob and rewrite the ref. `None` when the content is not cached — the
/// caller then downloads.
fn relink_cached_content(
    cache_repo: &hf_hub::CacheRepo,
    commit: &str,
    path: &str,
    etag: &str,
) -> Option<std::path::PathBuf> {
    let blob = cache_repo.blob_path(etag);
    if !blob.exists() {
        return None;
    }
    let pointer = cache_repo.pointer_path(commit).join(path);
    std::fs::create_dir_all(pointer.parent()?).ok()?;
    #[cfg(unix)]
    {
        // hf-hub's `symlink_or_rename` (`make_relative`, `api/sync.rs:400-452`)
        // and Python's `_create_symlink` (`os.path.relpath`) both write the
        // target *relative to the link's own directory* —
        // `../../blobs/<etag>`, plus one `../` per subdirectory in the file
        // path. An absolute link breaks when the cache directory moves (the
        // standard way warm caches reach air-gapped hosts), and an as-given
        // relative target resolves against the wrong base outright.
        let repo_dir = blob.parent()?.parent()?; // blobs/<etag> → the repo dir
        let depth = pointer
            .parent()?
            .strip_prefix(repo_dir)
            .ok()?
            .components()
            .count();
        let mut target = std::path::PathBuf::from("../".repeat(depth));
        target.push("blobs");
        target.push(etag);
        // `exists` follows the link, so a dangling link from an earlier
        // trial reports false here and the fresh `symlink` then fails
        // EEXIST, poisoning the cache until someone deletes it by hand.
        // Replace dangling links; keep resolving ones.
        if pointer.symlink_metadata().is_ok() {
            if std::fs::metadata(&pointer).is_ok() {
                let _ = cache_repo.create_ref(commit);
                return Some(pointer);
            }
            std::fs::remove_file(&pointer).ok()?;
        }
        // A co-located worker group can win this race: an already-existing
        // link that resolves is the content we meant to write.
        match std::os::unix::fs::symlink(&target, &pointer) {
            Ok(()) => {}
            Err(error)
                if error.kind() == std::io::ErrorKind::AlreadyExists
                    && std::fs::metadata(&pointer).is_ok() => {}
            Err(_) => return None,
        }
    }
    #[cfg(not(unix))]
    {
        // hf-hub's `symlink_or_rename` fallback: a full copy where symlinks
        // are unavailable. Copies carry no link-target problem.
        if !pointer.exists() {
            std::fs::copy(&blob, &pointer).ok()?;
        }
    }
    // Never hand back a link that does not resolve.
    if std::fs::metadata(&pointer).is_err() {
        let _ = std::fs::remove_file(&pointer);
        return None;
    }
    if let Err(error) = cache_repo.create_ref(commit) {
        // The pointer alone serves this run; the ref only matters to the
        // next one.
        tracing::warn!("linked the cached snapshot but could not update the ref: {error}");
    }
    Some(pointer)
}

/// What the online branch revalidation decided.
struct Revalidation {
    decision: Decision,
    /// The Hub-reported content length for `path`, when the repo-info payload
    /// carried one. The caller verifies a cached blob against it before use.
    expected_size: Option<u64>,
}

enum Decision {
    /// Proceed through hf-hub's cache-first `get`.
    CacheFirst,
    /// The revalidation already settled the outcome (a path or an error).
    Serve(std::result::Result<std::path::PathBuf, HubFetchError>),
}

/// Why a Hub file fetch failed, classified at the hub boundary from the typed
/// client error rather than from its message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HubFailure {
    /// An offline cache miss; the error names its own remedy.
    Offline,
    /// The Hub answered with this HTTP status.
    HttpStatus(u16),
    /// Connection establishment failed before a Hub response.
    ConnectionFailed,
    /// Any other failure: transport, I/O, cache, or verification.
    Other,
}

impl HubFailure {
    fn of_request(error: &ureq::Error) -> Self {
        match error {
            ureq::Error::StatusCode(status) => Self::HttpStatus(*status),
            ureq::Error::ConnectionFailed => Self::ConnectionFailed,
            _ => Self::Other,
        }
    }

    fn of_api(error: &hf_hub::api::sync::ApiError) -> Self {
        use hf_hub::api::sync::ApiError;
        match error {
            ApiError::RequestError(error) => Self::of_request(error),
            ApiError::TooManyRetries(error) => Self::of_api(error),
            _ => Self::Other,
        }
    }

    /// A gated or private repository answers a request without a usable
    /// token with 401 or 403; only those warrant token guidance.
    fn is_authorization(self) -> bool {
        matches!(self, Self::HttpStatus(401 | 403))
    }
}

/// A Hub file fetch failure and its classification.
#[derive(Debug)]
struct HubFetchError {
    error: DatasetError,
    failure: HubFailure,
}

impl From<DatasetError> for HubFetchError {
    fn from(error: DatasetError) -> Self {
        Self {
            error,
            failure: HubFailure::Other,
        }
    }
}

/// huggingface_hub falls back to the cache when the Hub cannot be reached or
/// the revalidation times out: serve a warm entry; fail a cold one with the
/// resolution error rather than a second blind network attempt.
fn revalidation_fallback(
    cache: &hf_hub::Cache,
    dataset: &str,
    revision: &str,
    path: &str,
    error: &str,
    failure: HubFailure,
) -> Revalidation {
    let repo = hf_hub::Repo::with_revision(
        dataset.to_owned(),
        hf_hub::RepoType::Dataset,
        revision.to_owned(),
    );
    let cached = cache.repo(repo).get(path);
    let decision = match cached {
        Some(cached) => {
            tracing::warn!(
                "could not revalidate hf://{dataset}@{revision} against the Hub ({error}); \
                 serving the cached copy"
            );
            Decision::Serve(Ok(cached))
        }
        None => Decision::Serve(Err(HubFetchError {
            error: DatasetError::Validation(format!(
                "could not reach the Hub to revalidate hf://{dataset}@{revision} ({error}), and \
                 {path} is not in the local Hugging Face cache; run online once to populate \
                 the cache"
            )),
            failure,
        })),
    };
    // The failed request carried no payload, so no size is known here.
    Revalidation {
        decision,
        expected_size: None,
    }
}

/// Revalidate a moving revision (branch or tag) against the Hub — Python
/// parity for `hf_hub_download`'s per-call HEAD-check of non-commit
/// revisions. One repo-info request (`?blobs=true`, so the file etags ride
/// along) under the `HF_HUB_ETAG_TIMEOUT` budget decides: a ref still naming
/// the head serves the cache; a moved branch re-links unchanged content by
/// etag instead of re-downloading it (Python's behavior)
/// and otherwise forces a fresh download at the branch, which rewrites the
/// ref (hf-hub `create_ref`). A failed or timed-out check serves the cache
/// when it can.
fn revalidate_branch(
    api: &hf_hub::api::sync::Api,
    repo: &hf_hub::Repo,
    cache: &hf_hub::Cache,
    dataset: &str,
    revision: &str,
    path: &str,
) -> Revalidation {
    let response = api
        .repo(repo.clone())
        .info_request()
        .query("blobs", "true")
        .config()
        .timeout_global(Some(etag_timeout()))
        .build()
        .call();
    let body: serde_json::Value = match response {
        Ok(mut response) => match response.body_mut().read_json() {
            Ok(body) => body,
            Err(error) => {
                return revalidation_fallback(
                    cache,
                    dataset,
                    revision,
                    path,
                    &error.to_string(),
                    HubFailure::of_request(&error),
                );
            }
        },
        Err(error) => {
            return revalidation_fallback(
                cache,
                dataset,
                revision,
                path,
                &error.to_string(),
                HubFailure::of_request(&error),
            );
        }
    };
    let Some(head) = parse_branch_head(&body) else {
        return revalidation_fallback(
            cache,
            dataset,
            revision,
            path,
            "unrecognized repo-info payload",
            HubFailure::Other,
        );
    };
    let cache_repo = cache.repo(repo.clone());
    let etag = head
        .etags
        .iter()
        .find(|(name, _)| name == path)
        .map(|(_, etag)| etag.as_str());
    let expected_size = head
        .sizes
        .iter()
        .find(|(name, _)| name == path)
        .map(|(_, size)| *size);
    let revalidated = |decision| Revalidation {
        decision,
        expected_size,
    };
    if cached_ref_commit(cache, dataset, revision).as_deref() == Some(head.commit.as_str()) {
        // The ref names the head commit: the cache normally serves as-is —
        // but this one file can be missing from the head's snapshot even
        // while its content sits in the blob store (a sibling file was just
        // re-linked under the new commit and this one was not). Reuse the
        // blob by etag before letting `get` re-download gigabytes.
        if cache_repo.get(path).is_none()
            && let Some(etag) = etag
            && let Some(linked) = relink_cached_content(&cache_repo, &head.commit, path, etag)
        {
            return revalidated(Decision::Serve(Ok(linked)));
        }
        return revalidated(Decision::CacheFirst);
    }
    // The branch moved (or was never cached). Unchanged bytes are re-linked
    // from the existing blob instead of re-downloaded.
    if let Some(etag) = etag
        && let Some(linked) = relink_cached_content(&cache_repo, &head.commit, path, etag)
    {
        return revalidated(Decision::Serve(Ok(linked)));
    }
    // New or changed content: force a fresh download at the branch URL —
    // `get` would serve the stale snapshot the old ref names.
    revalidated(Decision::Serve(
        api.repo(repo.clone())
            .download(path)
            .map_err(|error| HubFetchError {
                error: DatasetError::Validation(format!(
                    "downloading hf://{dataset}@{revision}/{path}: {error}"
                )),
                failure: HubFailure::of_api(&error),
            }),
    ))
}

/// Download one revision-pinned file from a HuggingFace *dataset* repo via
/// `hf-hub`, returning the local cache path. Reuses the standard `~/.cache/huggingface`
/// cache (shared with Python) and hf-hub's resumable/xet transfer. Under
/// `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` (either flag set to 1/on/yes/true) a
/// cache miss fails fast with an offline error instead of attempting the
/// network; a cache hit still serves locally.
///
/// `revision` is any revision `hf_hub_download` accepts — branch, tag, or
/// commit. Python parity for moving revisions: a branch or tag is
/// revalidated against the Hub on every call (bounded by
/// `HF_HUB_ETAG_TIMEOUT`, default 10 s) and re-downloaded only when its
/// content actually changed — a moved branch whose bytes are unchanged is
/// re-linked from the existing blob. Commit hashes serve straight from the
/// cache with no Hub call, and an unreachable Hub falls back to the cache
/// with a warning (huggingface_hub's own connection-error fallback).
pub fn download_dataset_file(
    endpoint: &str,
    dataset: &str,
    revision: &str,
    path: &str,
) -> Result<std::path::PathBuf> {
    download_dataset_file_checked(endpoint, dataset, revision, path, None, true)
}

/// One file fetched from a Hugging Face dataset repository into the shared hub
/// cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HubDatasetFile {
    /// Local snapshot path of the file inside the Hugging Face hub cache.
    pub local_path: std::path::PathBuf,
    /// The repository commit the cached snapshot belongs to, when the cache
    /// layout names one (`snapshots/<commit>/<path>`).
    pub commit: Option<String>,
}

/// Download exactly one file of a dataset repository into the Hugging Face hub
/// cache, the native counterpart of the oracle's
/// `hf_hub_download(repo_id, filename, repo_type="dataset")`.
///
/// `revision` defaults to `main`. The repository-relative `path` is refused
/// unless it is a plain relative path inside the repository (see
/// [`download_dataset_file`]); offline mode, branch revalidation, size
/// verification, and token resolution are those of [`download_dataset_file`].
/// The blocking hub client runs on the blocking pool. The resolved commit is
/// returned and logged so a run can name the exact bytes it replayed.
///
/// This is the network route: it honors only the process-global
/// `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` flags. A caller that owns an
/// [`AcquisitionPolicy`] must use
/// [`fetch_dataset_file_with_acquisition`] instead, so a cache-only policy is
/// enforced rather than inferred from the environment.
///
/// # Errors
///
/// Returns [`DatasetError::Validation`] for an unsafe path, an offline cache
/// miss, or a failed download. Only a Hub 401 or 403 carries the
/// gated-repository token guidance, because that is how a gated dataset
/// answers a request without a token of an account that has access.
pub async fn fetch_dataset_file(
    endpoint: &str,
    dataset: &str,
    revision: Option<&str>,
    path: &str,
) -> Result<HubDatasetFile> {
    check_hub_file_path(path)?;
    let endpoint = endpoint.to_owned();
    let revision = revision.unwrap_or("main").to_owned();
    let owned_dataset = dataset.to_owned();
    let owned_path = path.to_owned();
    let local = tokio::task::spawn_blocking(move || {
        download_dataset_file_classified(
            &endpoint,
            &owned_dataset,
            &revision,
            &owned_path,
            None,
            true,
        )
    })
    .await
    .map_err(|error| DatasetError::Validation(format!("dataset download task: {error}")))?
    .map_err(|error| fetch_failure(dataset, path, error))?;
    let commit = snapshot_commit(&local, path);
    tracing::info!(
        dataset,
        path,
        commit = commit.as_deref().unwrap_or("unknown"),
        "resolved Hugging Face dataset file"
    );
    Ok(HubDatasetFile {
        local_path: local,
        commit,
    })
}

/// [`fetch_dataset_file`] under the caller's [`AcquisitionPolicy`].
///
/// A [`AcquisitionPolicy::CacheOnly`] policy never builds a Hub client: the
/// file is resolved from that policy's own hub cache, and a miss fails closed
/// with a named offline error instead of falling back to the network or the
/// ambient `HF_HOME`. A [`AcquisitionPolicy::Network`] policy keeps
/// [`fetch_dataset_file`]'s route against the policy's own Hub endpoint,
/// including its process-global `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`
/// handling.
///
/// # Errors
///
/// Returns [`DatasetError::Validation`] for an unsafe path, a cache-only
/// source with no resolvable hub cache, or a cache-only miss.
pub async fn fetch_dataset_file_with_acquisition(
    dataset: &str,
    revision: Option<&str>,
    path: &str,
    acquisition: &AcquisitionPolicy,
) -> Result<HubDatasetFile> {
    check_hub_file_path(path)?;
    let revision = revision.unwrap_or("main");
    match acquisition {
        AcquisitionPolicy::Network { .. } => {
            fetch_dataset_file(acquisition.hf_endpoint(), dataset, Some(revision), path).await
        }
        AcquisitionPolicy::CacheOnly { hf_hub_cache, .. } => {
            let hub = hf_hub_cache.as_deref().ok_or_else(|| {
                DatasetError::Validation(format!(
                    "offline mode: dataset file hf://{dataset}@{revision}/{path} has no \
                     resolvable Hugging Face cache (cache-only acquisition policy)"
                ))
            })?;
            let local = cached_dataset_file_in(hub, dataset, revision, path)?;
            let commit = snapshot_commit(&local, path);
            tracing::info!(
                dataset,
                path,
                commit = commit.as_deref().unwrap_or("unknown"),
                "resolved Hugging Face dataset file from the cache"
            );
            Ok(HubDatasetFile {
                local_path: local,
                commit,
            })
        }
    }
}

/// Return one file from a specific hub cache without any network access.
///
/// The cache's `refs/<revision>` file names the commit directory, so the
/// resolved entry must still be proven to sit inside `hub`: the ref content is
/// publisher-controlled and is joined onto the cache root by `hf-hub`.
fn cached_dataset_file_in(
    hub: &std::path::Path,
    dataset: &str,
    revision: &str,
    path: &str,
) -> Result<std::path::PathBuf> {
    let repo = hf_hub::Repo::with_revision(
        dataset.to_owned(),
        hf_hub::RepoType::Dataset,
        revision.to_owned(),
    );
    let local = hf_hub::Cache::new(hub.to_path_buf())
        .repo(repo)
        .get(path)
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "offline mode: dataset file hf://{dataset}@{revision}/{path} is not present in \
                 the Hugging Face cache {} (cache-only acquisition policy)",
                hub.display()
            ))
        })?;
    let miss = |detail: &str| {
        DatasetError::Validation(format!(
            "offline mode: dataset file hf://{dataset}@{revision}/{path}: {detail} \
             (cache-only acquisition policy)"
        ))
    };
    let root = std::fs::canonicalize(hub).map_err(|_| miss("the hub cache is not readable"))?;
    let resolved = std::fs::canonicalize(&local).map_err(|_| miss("is not a readable file"))?;
    if !resolved.starts_with(&root) {
        return Err(miss("escapes the hub cache"));
    }
    if !resolved.is_file() {
        return Err(miss("is not a regular file"));
    }
    Ok(local)
}

/// The caller-facing error of a failed single-file fetch: an offline cache
/// miss already names its own remedy, and only an authorization failure gets
/// the gated-repository token guidance.
fn fetch_failure(dataset: &str, path: &str, error: HubFetchError) -> DatasetError {
    let HubFetchError { error, failure } = error;
    if failure == HubFailure::Offline {
        return error;
    }
    let inner = error.to_string();
    let inner = inner.trim_end_matches('.');
    let message = if failure.is_authorization() {
        format!(
            "Failed to download {path} from Hugging Face dataset '{dataset}': {inner}. If the \
             dataset is gated, request access on its Hugging Face page and set HF_TOKEN to a \
             token of an account that has access."
        )
    } else {
        format!("Failed to download {path} from Hugging Face dataset '{dataset}': {inner}.")
    };
    if failure == HubFailure::ConnectionFailed {
        DatasetError::Download(DownloadError {
            code: None,
            error_type: "ConnectError".to_owned(),
            connection_failed: true,
            message,
            cause: None,
            context: None,
        })
    } else {
        DatasetError::Validation(message)
    }
}

/// The commit directory a hub-cache snapshot path sits in:
/// `<repo>/snapshots/<commit>/<path>`. `None` when the layout does not match,
/// so a caller never reports a guessed identity.
fn snapshot_commit(local: &std::path::Path, path: &str) -> Option<String> {
    let mut directory = local.parent()?;
    for _ in path.split('/').skip(1) {
        directory = directory.parent()?;
    }
    let commit = directory.file_name()?.to_str()?;
    let snapshots = directory.parent()?.file_name()?;
    (snapshots == "snapshots" && is_hub_hash(commit)).then(|| commit.to_owned())
}

/// AIPerf owns terminal output; parallel shards must not draw independent
/// hf-hub progress bars over each other on stderr, so `progress` is `false`
/// only on the concurrent acquisition paths. A serial download — a single
/// shard, a capped run, a read window of one, or the public
/// [`download_dataset_file`] — keeps hf-hub's bar, which is the only progress
/// a multi-gigabyte shard reports.
///
/// The endpoint and cache are injected by the caller; the token is always set
/// explicitly — including `None` — from the shared
/// `huggingface_hub.get_token` precedence (`HF_TOKEN`, then
/// `HUGGING_FACE_HUB_TOKEN`, then the token file). Gated dataset repositories
/// are then reachable with the same `HF_TOKEN` the oracle's `hf_hub_download`
/// honors.
/// The caller passes the token it resolved so the same value redacts any
/// diagnostic built from a hub error. `retries` bounds this download's own
/// attempts; callers that own a retry budget pass zero to avoid nesting.
fn hf_api_builder_with_token(
    endpoint: &str,
    cache: &hf_hub::Cache,
    progress: bool,
    retries: usize,
    token: Option<String>,
) -> hf_hub::api::sync::ApiBuilder {
    // `ApiBuilder::new()` builds `Cache::default()`, whose `dirs::home_dir()`
    // can panic in a process with no home; the validated cache is already here.
    hf_hub::api::sync::ApiBuilder::from_cache(cache.clone())
        .with_endpoint(endpoint.to_owned())
        .with_progress(progress)
        .with_retries(retries)
        .with_token(token)
}

/// Render a hub failure without echoing credential material: `hf-hub` errors
/// carry request context, so the resolved token is replaced wherever it would
/// appear.
fn redact_hub_token(rendered: String, token: Option<&str>) -> String {
    match token {
        Some(token) if !token.is_empty() => rendered.replace(token, "<redacted>"),
        _ => rendered,
    }
}

/// [`download_dataset_file`] with the Hub-reported content length, when the
/// caller already has it (the revision-resolution payload carries it, so the
/// internal callers pay no extra request).
///
/// A cached blob whose length disagrees with the Hub's is truncated: hf-hub's
/// transfer renames a short download into place without checking its length
/// (`api/sync.rs:657-664`) and its cache-first `get` never revalidates
/// (`api/sync.rs:758-764`), so the partial file otherwise survives every retry.
/// Such a blob is re-downloaded once and announced; if the repair does not
/// produce the expected length the call fails closed with the cache path and
/// both byte counts instead of letting the parser report a byte offset.
///
/// `progress` is hf-hub's own progress bar. Pass `false` only when this
/// download runs concurrently with others ([`read_jsonl_shards`] and a read
/// window wider than one in [`read_uncapped_revision_rows`]); independent bars
/// would draw over each other on stderr. A serial download keeps it.
fn download_dataset_file_checked(
    endpoint: &str,
    dataset: &str,
    revision: &str,
    path: &str,
    expected_size: Option<u64>,
    progress: bool,
) -> Result<std::path::PathBuf> {
    download_dataset_file_classified_with_retries(
        endpoint,
        dataset,
        revision,
        path,
        expected_size,
        progress,
        3,
    )
    .map_err(|error| error.error)
}

/// [`download_dataset_file_checked`] with the failure classified at the hub
/// boundary.
fn download_dataset_file_classified(
    endpoint: &str,
    dataset: &str,
    revision: &str,
    path: &str,
    expected_size: Option<u64>,
    progress: bool,
) -> std::result::Result<std::path::PathBuf, HubFetchError> {
    download_dataset_file_classified_with_retries(
        endpoint,
        dataset,
        revision,
        path,
        expected_size,
        progress,
        3,
    )
}

fn download_dataset_file_classified_with_retries(
    endpoint: &str,
    dataset: &str,
    revision: &str,
    path: &str,
    expected_size: Option<u64>,
    progress: bool,
    retries: usize,
) -> std::result::Result<std::path::PathBuf, HubFetchError> {
    use hf_hub::{Repo, RepoType};
    // The file path is publisher-controlled (`siblings[].rfilename`,
    // `cardData.configs[].data_files[].path`, or a caller of the public
    // `download_dataset_file`) and is joined onto the cache's snapshot
    // directory by hf-hub. Refuse an escaping path before it reaches the cache
    // or the network; the repair path below deletes the entry it names.
    check_hub_file_path(path)?;
    let repo = Repo::with_revision(dataset.to_string(), RepoType::Dataset, revision.to_string());
    let cache = hf_hub_cache(endpoint)?;
    let offline = hugging_face_offline();
    if offline {
        // Gate on the same cache-first lookup and injected Hub authority the
        // download performs. The automatic root comes from the shared core
        // cache policy, so this lookup and hosted offline reads select the
        // same base for every supported cache environment variable.
        let cached = cache.repo(repo.clone()).get(path);
        reject_offline_cache_miss(dataset, revision, path, cached.clone()).map_err(|error| {
            HubFetchError {
                error,
                failure: HubFailure::Offline,
            }
        })?;
        // `reject_offline_cache_miss` returns `Ok` only for a cache hit.
        let local = cached.ok_or_else(|| {
            DatasetError::Validation(format!(
                "dataset file hf://{dataset}@{revision}/{path} disappeared from the Hugging \
                 Face cache between the offline check and the read"
            ))
        })?;
        // Offline: the size is still verifiable (it came from the revision
        // resolution), but a mismatch cannot be repaired — fail closed.
        return Ok(verify_cached_size(
            local,
            expected_size,
            None,
            &cache,
            dataset,
            revision,
            path,
        )?);
    }
    let token = aiperf_core::hf_credentials::resolve_hf_token();
    let api = hf_api_builder_with_token(endpoint, &cache, progress, retries, token.clone())
        .build()
        .map_err(|error| {
            DatasetError::Validation(redact_hub_token(
                format!("configuring hf-hub client: {error}"),
                token.as_deref(),
            ))
        })?;
    let mut expected_size = expected_size;
    if !is_commit_hash(revision) {
        let revalidation = revalidate_branch(&api, &repo, &cache, dataset, revision, path);
        // The repo-info payload is the same identity source, so use it when
        // the caller did not already supply a size.
        expected_size = expected_size.or(revalidation.expected_size);
        if let Decision::Serve(result) = revalidation.decision {
            let local = result?;
            return Ok(verify_cached_size(
                local,
                expected_size,
                Some(&api),
                &cache,
                dataset,
                revision,
                path,
            )?);
        }
    }
    let local = api.repo(repo.clone()).get(path).map_err(|error| {
        let failure = HubFailure::of_api(&error);
        let error = hf_hub_download_error(dataset, revision, path, error, token.as_deref());
        HubFetchError { error, failure }
    })?;
    Ok(verify_cached_size(
        local,
        expected_size,
        Some(&api),
        &cache,
        dataset,
        revision,
        path,
    )?)
}

/// Preserve Hub HTTP status and structured error codes at the download boundary.
/// No revision or gated classification is inferred from a response body string.
fn hf_hub_download_error(
    dataset: &str,
    revision: &str,
    path: &str,
    error: hf_hub::api::sync::ApiError,
    token: Option<&str>,
) -> DatasetError {
    let context = format!("downloading hf://{dataset}@{revision}/{path}");
    match error {
        hf_hub::api::sync::ApiError::RequestError(error) => {
            let transport_message = redact_hub_token(format!("{context}: {error}"), token);
            match *error {
                ureq::Error::StatusCode(status) => DatasetError::HttpStatus {
                    status,
                    message: transport_message,
                    // ureq 3 retains only the numeric status, not response
                    // headers. Metadata fetched through DatasetFetcher still
                    // preserves x-error-code structurally.
                    error_code: None,
                    error_type: "HttpError".to_owned(),
                    public_message: None,
                },
                _ => DatasetError::Transient(transport_message),
            }
        }
        other => DatasetError::Validation(redact_hub_token(format!("{context}: {other}"), token)),
    }
}

/// Refuse a Hub-supplied file path that is not a plain relative path inside the
/// repository it belongs to.
///
/// `siblings[].rfilename` and `cardData.configs[].data_files[].path` are
/// publisher-controlled, and both `hf-hub`'s `CacheRepo::get` and this crate's
/// relink join them onto `snapshots/<commit>/` with `PathBuf::push`/`join`.
/// `push` replaces the base for an absolute path and a `..` component traverses
/// out, so an unchecked path can name a file outside the cache — which the
/// repair path would then delete. Refuse instead of normalising: an entry that
/// cannot be proven inside the cache is not one this process may mutate.
///
/// This is the same lexical rule the dataset manifests apply to their `path`
/// (`crate::dataset::remote`'s `check_contained`): empty, `.`, a backslash, a
/// leading separator, a Windows drive, or any `..` component is refused.
fn check_hub_file_path(path: &str) -> Result<()> {
    let bytes = path.as_bytes();
    let has_windows_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let has_parent = path.split(['/', '\\']).any(|part| part == "..");
    if path.is_empty()
        || path == "."
        || path.contains('\\')
        || path.starts_with('/')
        || has_windows_drive
        || has_parent
    {
        return Err(DatasetError::Validation(format!(
            "Hugging Face file path '{path}' must be a relative path inside the repository"
        )));
    }
    Ok(())
}

/// Remove one cached snapshot entry, proving first that it resolves inside the
/// repository's cache directory.
///
/// `symlink_metadata` on the leaf is not enough: an intermediate directory in
/// the snapshot path can be a symlink out of the cache, so the leaf looks like a
/// regular file while `remove_file` deletes the file its ancestor resolves to.
/// Resolve the entry's parent and require it to stay inside the canonical cache
/// root, then unlink the entry from that canonical parent under retained
/// descriptor custody — so the removal is the inspected entry, a replaced parent
/// path cannot redirect it, and a snapshot link is removed rather than the blob
/// it names. A parent that cannot be resolved, or that resolves outside the
/// cache, is refused (fail closed): the acquisition fails rather than deleting a
/// file the cache does not own.
fn remove_cached_entry(
    local: &std::path::Path,
    cache: &hf_hub::Cache,
    repo: &hf_hub::Repo,
    label: &str,
) -> Result<()> {
    let root = cache.path().join(repo.folder_name());
    let canonical_root = std::fs::canonicalize(&root).map_err(|error| {
        DatasetError::Validation(format!(
            "cached Hugging Face entry for {label} could not be proven inside the cache: \
             resolving {} failed: {error}",
            root.display()
        ))
    })?;
    let parent = local.parent().ok_or_else(|| {
        DatasetError::Validation(format!(
            "cached Hugging Face entry for {label} at {} has no parent directory",
            local.display()
        ))
    })?;
    let canonical_parent = std::fs::canonicalize(parent).map_err(|error| {
        DatasetError::Validation(format!(
            "cached Hugging Face entry for {label} at {} could not be resolved for repair: {error}",
            local.display()
        ))
    })?;
    if !canonical_parent.starts_with(&canonical_root) {
        return Err(DatasetError::Validation(format!(
            "cached Hugging Face entry for {label} at {} resolves outside the cache root {}; \
             refusing to delete it. Delete the entry by hand if it is stale.",
            local.display(),
            canonical_root.display()
        )));
    }
    let name = local
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "cached Hugging Face entry for {label} at {} has no removable file name",
                local.display()
            ))
        })?;
    #[cfg(unix)]
    {
        let parent_handle = aiperf_core::fsio::artifact_file::open_directory_no_follow(
            &canonical_parent,
        )
        .map_err(|error| {
            DatasetError::Validation(format!(
                "cached Hugging Face entry for {label} at {} could not be opened for repair: \
                     {error}",
                local.display()
            ))
        })?;
        aiperf_core::fsio::artifact_file::remove_file_at(&parent_handle, name).map_err(
            |error| {
                DatasetError::Validation(format!(
                    "cached Hugging Face entry for {label} at {} could not be removed for \
                 re-download: {error}",
                    local.display()
                ))
            },
        )?;
    }
    #[cfg(not(unix))]
    {
        std::fs::remove_file(canonical_parent.join(name)).map_err(|error| {
            DatasetError::Validation(format!(
                "cached Hugging Face entry for {label} at {} could not be removed for \
                 re-download: {error}",
                local.display()
            ))
        })?;
    }
    Ok(())
}

/// Fail closed on a cache blob whose length or content digest disagrees with
/// its identity, repairing it with at most one re-download.
///
/// `api` is `None` under offline mode, where a mismatch is reported rather than
/// repaired. A length match is not sufficient: the digest named by the cache
/// entry is always checked when one is available, so equal-length modification
/// cannot bypass verification.
fn verify_cached_size(
    local: std::path::PathBuf,
    expected_size: Option<u64>,
    api: Option<&hf_hub::api::sync::Api>,
    cache: &hf_hub::Cache,
    dataset: &str,
    revision: &str,
    path: &str,
) -> Result<std::path::PathBuf> {
    let repo = hf_hub::Repo::with_revision(
        dataset.to_owned(),
        hf_hub::RepoType::Dataset,
        revision.to_owned(),
    );
    let Some(expected) = expected_size else {
        return verify_cached_digest(local, api, cache, &repo, dataset, revision, path);
    };
    // `metadata` follows the snapshot symlink, so this is the blob's length.
    let actual = std::fs::metadata(&local).map_err(DatasetError::Io)?.len();
    if actual == expected {
        return verify_cached_digest(local, api, cache, &repo, dataset, revision, path);
    }
    let label = format!("hf://{dataset}@{revision}/{path}");
    let Some(api) = api else {
        return Err(DatasetError::Validation(format!(
            "cached Hugging Face blob for {label} is {actual} bytes but the Hub reports \
             {expected} bytes; it is truncated, and HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE is set \
             so it cannot be re-downloaded. Delete {} and re-run online.",
            local.display()
        )));
    };
    tracing::warn!(
        dataset,
        revision,
        path,
        actual_bytes = actual,
        expected_bytes = expected,
        cache_path = %local.display(),
        "the cached Hugging Face blob is truncated; re-downloading it once"
    );
    // hf-hub's `symlink_or_rename` keeps an existing destination
    // (`api/sync.rs:436-438`), so a snapshot entry still pointing at the
    // truncated blob would survive the re-download and be served again. Drop
    // the entry (a link or a copy — never the blob it names) first, after
    // proving it resolves inside the cache.
    if std::fs::symlink_metadata(&local).is_ok() {
        remove_cached_entry(&local, cache, &repo, &label)?;
    }
    let repaired = api.repo(repo.clone()).download(path).map_err(|error| {
        DatasetError::Validation(format!(
            "cached Hugging Face blob for {label} is {actual} bytes but the Hub reports \
             {expected} bytes; it is truncated and re-downloading it failed: {error}"
        ))
    })?;
    let repaired_size = std::fs::metadata(&repaired)
        .map_err(DatasetError::Io)?
        .len();
    if repaired_size == expected {
        aiperf_core::hf_cache::verify_cached_blob(&repaired).map_err(|error| {
            DatasetError::Validation(format!(
                "cached Hugging Face blob for {label} is corrupt and re-downloading it did not \
                 repair it: {error}"
            ))
        })?;
        tracing::info!(
            dataset,
            revision,
            path,
            expected_bytes = expected,
            cache_path = %repaired.display(),
            "re-downloaded the truncated cached Hugging Face blob"
        );
        return Ok(repaired);
    }
    Err(DatasetError::Validation(format!(
        "cached Hugging Face blob for {label} is {repaired_size} bytes but the Hub reports \
         {expected} bytes; re-downloading it did not repair the truncation. Delete {} and re-run.",
        repaired.display()
    )))
}

/// Verify a cached blob against the content digest its cache entry names.
///
/// `hf-hub` names each blob by its content digest, so the check is local and
/// needs no network access; a mismatch is repaired with the same bounded one
/// re-download as a length mismatch. A cache entry without a readable digest
/// (`hf-hub`'s Windows rename fallback) remains unverifiable and is served with
/// any available Hub-length check rather than inventing an identity.
fn verify_cached_digest(
    local: std::path::PathBuf,
    api: Option<&hf_hub::api::sync::Api>,
    cache: &hf_hub::Cache,
    repo: &hf_hub::Repo,
    dataset: &str,
    revision: &str,
    path: &str,
) -> Result<std::path::PathBuf> {
    let label = format!("hf://{dataset}@{revision}/{path}");
    let error = match aiperf_core::hf_cache::verify_cached_blob(&local) {
        // Verified, or a cache entry this check cannot read an identity from
        // (hf-hub's Windows rename fallback): serve it as before.
        Ok(_) => return Ok(local),
        Err(error) => error,
    };
    let Some(api) = api else {
        return Err(DatasetError::Validation(format!(
            "cached Hugging Face blob for {label} is truncated or corrupt ({error}), and \
             HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE is set so it cannot be re-downloaded. Delete {} \
             and re-run online.",
            local.display()
        )));
    };
    tracing::warn!(
        dataset,
        revision,
        path,
        cache_path = %local.display(),
        %error,
        "the cached Hugging Face blob is truncated or corrupt; re-downloading it once"
    );
    // Same stale-entry hazard as the length check: `symlink_or_rename` keeps an
    // existing destination, so drop the snapshot entry (a link or a copy, never
    // the blob it names) before the repair download, after proving it resolves
    // inside the cache.
    if std::fs::symlink_metadata(&local).is_ok() {
        remove_cached_entry(&local, cache, repo, &label)?;
    }
    let repaired = api.repo(repo.clone()).download(path).map_err(|error| {
        DatasetError::Validation(format!(
            "cached Hugging Face blob for {label} is truncated or corrupt and re-downloading it \
             failed: {error}"
        ))
    })?;
    aiperf_core::hf_cache::verify_cached_blob(&repaired).map_err(|error| {
        DatasetError::Validation(format!(
            "cached Hugging Face blob for {label} is truncated or corrupt and re-downloading it \
             did not repair it: {error}"
        ))
    })?;
    tracing::info!(
        dataset,
        revision,
        path,
        cache_path = %repaired.display(),
        "re-downloaded the truncated cached Hugging Face blob"
    );
    Ok(repaired)
}

// A RawValue syntax scan alone skips numeric range and recursion checks that
// Value's deserialize_any walk performs. Keep that validation, but discard
// scalars and containers instead of allocating the corpus-sized Value tree.
// Duplicate keys must retain the existing Value loader's last-key-wins
// normalization before strict format decoding, including duplicates nested in
// an otherwise unrelated field. Only those exceptional rows need a Value tree.
struct ValidatedJson {
    has_duplicate_keys: bool,
}

impl<'de> serde::Deserialize<'de> for ValidatedJson {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = ValidatedJson;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any valid JSON value")
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedJson {
                    has_duplicate_keys: false,
                })
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedJson {
                    has_duplicate_keys: false,
                })
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedJson {
                    has_duplicate_keys: false,
                })
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedJson {
                    has_duplicate_keys: false,
                })
            }
            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedJson {
                    has_duplicate_keys: false,
                })
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedJson {
                    has_duplicate_keys: false,
                })
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut values: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut has_duplicate_keys = false;
                while let Some(value) = values.next_element::<ValidatedJson>()? {
                    has_duplicate_keys |= value.has_duplicate_keys;
                }
                Ok(ValidatedJson { has_duplicate_keys })
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut values: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut keys = std::collections::BTreeSet::new();
                let mut has_duplicate_keys = false;
                while let Some(key) = values.next_key::<String>()? {
                    has_duplicate_keys |= !keys.insert(key);
                    has_duplicate_keys |= values.next_value::<ValidatedJson>()?.has_duplicate_keys;
                }
                Ok(ValidatedJson { has_duplicate_keys })
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

impl jsonl_source::JsonlSource {
    /// Decode authored documents with the shared loader's duplicate-key policy.
    ///
    /// Source-sensitive consumers should inspect physical batches before this
    /// conversion: it validates JSON numbers and discards framing provenance.
    pub fn into_authored_documents(self) -> Result<Vec<Box<RawValue>>> {
        let mut documents = Vec::new();
        for file in self.files {
            for batch in file.batches {
                if self.max_rows.is_some_and(|cap| documents.len() >= cap) {
                    return Ok(documents);
                }
                let remaining = self.max_rows.map(|cap| cap.saturating_sub(documents.len()));
                documents.extend(parse_jsonl_reader(
                    std::io::Cursor::new(batch.bytes),
                    remaining,
                    &file.label,
                    None,
                )?);
            }
        }
        Ok(documents)
    }
}

#[cfg(test)]
fn read_jsonl_documents(
    path: &std::path::Path,
    max_rows: Option<usize>,
    label: &str,
) -> Result<Vec<Box<serde_json::value::RawValue>>> {
    let reader = std::io::BufReader::new(std::fs::File::open(path).map_err(DatasetError::Io)?);
    parse_jsonl_reader(reader, max_rows, label, Some(path))
}

/// A JSONL parse failure, with the truncation signature named explicitly.
///
/// `serde_json`'s `is_eof` means the record ended mid-document. That is what a
/// truncated cache blob looks like: the transfer renamed a short download into
/// place (`hf-hub` `api/sync.rs:657-664`) and the cache-first `get` served it
/// back (`api/sync.rs:758-764`), so the parser is the first thing to notice.
/// Naming the local file and its length keeps the operator from reading the
/// reported byte offset as a defect in the data.
fn invalid_jsonl_line(
    label: &str,
    source_path: Option<&std::path::Path>,
    error: &serde_json::Error,
) -> DatasetError {
    if !error.is_eof() {
        return DatasetError::Validation(format!("{label}: invalid JSONL line: {error}"));
    }
    let detail = match source_path.and_then(|path| {
        std::fs::metadata(path)
            .ok()
            .map(|metadata| (path, metadata.len()))
    }) {
        Some((path, size)) => format!(
            " (the record ends mid-document at the end of {}, which is {size} bytes; a \
             truncated Hugging Face cache blob reports this instead of a size mismatch — \
             delete that file and re-run to re-download it)",
            path.display()
        ),
        None => " (the record ends mid-document at the end of the input; a truncated Hugging \
                 Face cache blob reports this instead of a size mismatch)"
            .to_owned(),
    };
    DatasetError::Validation(format!("{label}: invalid JSONL line: {error}{detail}"))
}

fn parse_jsonl_reader(
    reader: impl std::io::BufRead,
    max_rows: Option<usize>,
    label: &str,
    source_path: Option<&std::path::Path>,
) -> Result<Vec<Box<serde_json::value::RawValue>>> {
    let mut documents = Vec::new();
    for line in reader.lines() {
        if max_rows.is_some_and(|cap| documents.len() >= cap) {
            break;
        }
        let line = line.map_err(DatasetError::Io)?;
        if line.trim().is_empty() {
            continue;
        }
        let invalid = |error: serde_json::Error| invalid_jsonl_line(label, source_path, &error);
        let validated = serde_json::from_str::<ValidatedJson>(&line).map_err(invalid)?;
        let document = if validated.has_duplicate_keys {
            // The existing acquisition path collapses all object duplicates
            // through Value before WekaTrace sees the row. Preserve that accepted
            // behavior rather than exposing duplicates to derived strict DTOs.
            let value: Value = serde_json::from_str(&line).map_err(invalid)?;
            serde_json::value::to_raw_value(&value).map_err(invalid)?
        } else {
            serde_json::from_str(&line).map_err(invalid)?
        };
        documents.push(document);
    }
    Ok(documents)
}

/// Read at most `max_rows` JSONL rows from a local JSONL file, one per
/// non-empty line, without loading the whole file into memory. Each row keeps
/// its exact authored line bytes (trimmed like the shared JSONL loader) as
/// `wire` when the caller retains it; re-encoding the decoded value would not
/// be byte-exact. The origin stays the authored source label with the row
/// number, not the local cache snapshot path, so diagnostics name the dataset
/// the user asked for.
fn read_jsonl_head(
    path: &std::path::Path,
    max_rows: Option<usize>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    let reader = std::io::BufReader::new(std::fs::File::open(path).map_err(DatasetError::Io)?);
    read_jsonl_reader_head(reader, path, max_rows, label, wire, decoder, decode)
}

fn read_jsonl_reader_head(
    reader: impl std::io::BufRead,
    path: &std::path::Path,
    max_rows: Option<usize>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
    decode: RowValueDecode,
) -> Result<Vec<RawRow>> {
    let mut rows = Vec::new();
    for line in reader.lines() {
        if max_rows.is_some_and(|cap| rows.len() >= cap) {
            break;
        }
        let line = line.map_err(DatasetError::Io)?;
        let line = trim_jsonl_line(line.as_bytes());
        if line.is_empty() {
            continue;
        }
        let typed = decoder.and_then(|decoder| decoder(rows.len(), line));
        let value = match typed {
            Some(_) => Value::Null,
            // A wire-only caller replays the authored line and never reads
            // `value`. No `serde_json` call runs here at all: the line is
            // trimmed and copied into `wire` verbatim, so this route performs
            // no acquisition-time validation and the consumer's own decode is
            // the sole syntax authority. That also means the truncation
            // diagnostic in `invalid_jsonl_line` is not produced on this route;
            // the HF artifact reader's truncation authority is
            // `verify_cached_size`/`verify_cached_digest` upstream, which
            // refuses a short cached blob before it is read.
            None if decode == RowValueDecode::Skip => Value::Null,
            None => serde_json::from_slice(line)
                .map_err(|error| invalid_jsonl_line(label, Some(path), &error))?,
        };
        let row_index = rows.len();
        rows.push(RawRow {
            source_scope: None,
            value,
            // A wire-only caller is its wire, so it is retained regardless of
            // the retention knob.
            wire: match (wire, decode) {
                (WireRetention::Retain, _) | (_, RowValueDecode::Skip) => {
                    Some(Bytes::copy_from_slice(line))
                }
                (WireRetention::Release, RowValueDecode::Build) => None,
            },
            session_id: None,
            group_key: None,
            typed,
            origin: RowOrigin::JsonPointer {
                path: None,
                pointer: format!("{label}#/{row_index}"),
            },
        });
    }
    Ok(rows)
}

/// Read at most `max_rows` rows from a local Parquet file. `SerializedFileReader`
/// over a `File` seeks, so only the row groups the iterator touches are read.
///
/// A Parquet row has no authored per-row JSON text, so a typed decoder is
/// offered the row's re-encoded JSON projection (see [`raw_row_from_value`]).
/// The same encode supplies `wire` when the caller retains it.
fn read_parquet_head(
    path: &std::path::Path,
    max_rows: Option<usize>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    read_parquet_file_head(std::fs::File::open(path)?, max_rows, label, wire, decoder)
}

fn read_parquet_file_head(
    file: std::fs::File,
    max_rows: Option<usize>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    let reader = SerializedFileReader::new(file)
        .map_err(|error| DatasetError::Validation(format!("opening Parquet {label}: {error}")))?;
    reader
        .get_row_iter(None)
        .map_err(|error| DatasetError::Validation(format!("reading Parquet {label}: {error}")))?
        .take(max_rows.unwrap_or(usize::MAX))
        .enumerate()
        .map(|(index, row)| {
            let value = row.map(|row| row.to_json_value()).map_err(|error| {
                DatasetError::Validation(format!("decoding a Parquet row from {label}: {error}"))
            })?;
            Ok(raw_row_from_value(index, value, label, wire, decoder))
        })
        .collect()
}

/// First byte window a capped whole-document URL fetch asks for.
///
/// One round trip covers a cap of a few hundred rows on the public
/// whole-document corpora (ShareGPT's average conversation is ~7 KiB), so a
/// small cap costs one small request instead of the whole corpus.
const PREFIX_INITIAL_BYTES: u64 = 128 * 1024;

/// Growth factor between prefix attempts.
const PREFIX_GROWTH: u64 = 4;

/// Ceiling on the prefix window before the whole document is fetched instead.
///
/// Past this size the scan has failed to find `max_rows` elements, which means
/// the cap is a large fraction of the document; one whole-body request is
/// cheaper than another geometric step.
const PREFIX_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Whether `url` names a whole-document `.json` file.
///
/// Only a whole-document JSON body can be cut at an element boundary; a
/// `.jsonl` source is already line-framed and its cap is applied per line, and
/// an unlabeled URL keeps the existing whole-body read.
fn is_whole_document_json_url(url: &str) -> bool {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    path.rsplit('.')
        .next()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
}

/// Load a row-capped whole-document `.json` URL through a byte prefix.
///
/// The first `Range` window is scanned for `max_rows` complete top-level
/// array elements. If more bytes are needed, the next window is sized from
/// the observed bytes per row. Each window has a distinct byte-range cache
/// key, so a prefix cannot be served as a whole document.
///
/// A cap larger than the corpus can exceed the window ceiling and falls
/// back to whole-body fetching under the ordinary cache key. Non-array
/// representations also use the whole-document decoder.
///
/// Error precedence depends on the route: prefix loading does not inspect
/// malformed elements after the cap, while whole-document decoding validates
/// the entire body before truncation. Malformed elements before the cap fail
/// on either route at the same original byte position.
async fn load_url_prefix_rows(
    config: &LoadConfig,
    url: &str,
    cap: usize,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    // The fetch and the range cache key keep the authored URL; every row
    // origin and diagnostic built from the body names the redacted source.
    let label = config.source.redacted_label();
    // A zero cap is degenerate and keeps the whole-document read, so its
    // validation behavior is unchanged.
    if cap == 0 {
        let bytes = config
            .fetcher
            .fetch(url, url, config.bearer_token.as_deref())
            .await?;
        return rows_from_remote_bytes_with(bytes, &label, Some(0), wire, decoder);
    }
    let mut window = PREFIX_INITIAL_BYTES;
    loop {
        let key = crate::dataset::fetch::ranged_cache_key(url, 0, window.saturating_sub(1));
        let bytes = config
            .fetcher
            .fetch_prefix(url, &key, config.bearer_token.as_deref(), window)
            .await?;
        // `fetch_prefix` accepts a short 206 only when Content-Range proves
        // this is the representation's end; a 200 is always the whole body.
        // Any incomplete short representation has already failed explicitly.
        if (bytes.len() as u64) < window {
            return rows_from_remote_bytes_with(bytes, &label, Some(cap), wire, decoder);
        }
        match prefix_document(&bytes, cap) {
            PrefixScan::Complete(document) => {
                return rows_from_public_bytes(&document, &label, wire, decoder);
            }
            PrefixScan::NeedMore { complete_elements } => {
                // Jump straight to the size the cap needs instead of stepping
                // through every intermediate window: the elements already seen
                // give the bytes per row, so a large cap costs one more request
                // rather than a geometric ladder.
                let next = if complete_elements == 0 {
                    window.saturating_mul(PREFIX_GROWTH)
                } else {
                    let per_row = window / complete_elements as u64;
                    // 15% headroom for a prefix whose rows are smaller than the
                    // corpus average; a short answer simply loops again.
                    let needed = per_row.saturating_mul(cap as u64).saturating_mul(115) / 100;
                    needed.max(window.saturating_mul(PREFIX_GROWTH))
                };
                if next > PREFIX_MAX_BYTES {
                    break;
                }
                window = next;
            }
            PrefixScan::NotAnArray => break,
        }
    }
    let bytes = config
        .fetcher
        .fetch(url, url, config.bearer_token.as_deref())
        .await?;
    rows_from_remote_bytes_with(bytes, &label, Some(cap), wire, decoder)
}

/// Outcome of scanning a byte prefix for complete JSON array elements.
enum PrefixScan {
    /// A syntactically complete document holding exactly the first `cap`
    /// elements, or every element when the array ended first.
    Complete(Bytes),
    /// The prefix ends inside an element; a wider window may complete the cap.
    /// Carries how many elements the prefix did complete, so the caller can size
    /// its next window from the bytes per row it has already seen.
    NeedMore { complete_elements: usize },
    /// The representation is not a top-level JSON array, so no byte prefix can
    /// be closed into a document.
    NotAnArray,
}

/// Cut a byte prefix down to a complete JSON array of the first `cap` elements.
///
/// The elements are copied verbatim, so the document handed to the validator is
/// a byte prefix of the original: the same rows, the same authored `wire` text,
/// and the same diagnostic position for an invalid element inside the prefix.
fn prefix_document(bytes: &[u8], cap: usize) -> PrefixScan {
    let Some(open) = bytes.iter().position(|byte| !byte.is_ascii_whitespace()) else {
        return PrefixScan::NeedMore {
            complete_elements: 0,
        };
    };
    if bytes[open] != b'[' {
        return PrefixScan::NotAnArray;
    }
    let mut index = open + 1;
    let mut elements = 0usize;
    loop {
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() {
            return PrefixScan::NeedMore {
                complete_elements: elements,
            };
        }
        if bytes[index] == b']' {
            // The array ended before the cap: the prefix is the whole document.
            return PrefixScan::Complete(Bytes::copy_from_slice(&bytes[..=index]));
        }
        if !is_json_value_start(bytes[index]) {
            return PrefixScan::NotAnArray;
        }
        let Some(end) = element_end(bytes, index) else {
            return PrefixScan::NeedMore {
                complete_elements: elements,
            };
        };
        elements += 1;
        if elements == cap {
            return PrefixScan::Complete(close_array(bytes, end));
        }
        index = end + 1;
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() {
            return PrefixScan::NeedMore {
                complete_elements: elements,
            };
        }
        match bytes[index] {
            b',' => index += 1,
            b']' => return PrefixScan::Complete(Bytes::copy_from_slice(&bytes[..=index])),
            _ => return PrefixScan::NotAnArray,
        }
    }
}

/// Whether `byte` can begin a JSON value.
fn is_json_value_start(byte: u8) -> bool {
    matches!(
        byte,
        b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n'
    )
}

/// Index of the last byte of the JSON value starting at `start`.
///
/// Tracks container depth and string state, so a `,` or `]` inside a string or
/// a nested container does not end the element. `None` when the prefix ends
/// before the element does.
fn element_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut index = start;
    while index < bytes.len() {
        let byte = bytes[index];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                if depth == 0 {
                    // A `]` at depth zero closes the top-level array, so the
                    // element ended just before it; a `}` there is malformed.
                    return (byte == b']').then(|| index.saturating_sub(1));
                }
                depth -= 1;
                if depth == 0 {
                    return Some(index);
                }
            }
            b',' if depth == 0 => return Some(index.saturating_sub(1)),
            _ => {}
        }
        index += 1;
    }
    None
}

/// `bytes[..=end]` closed into a complete JSON array.
fn close_array(bytes: &[u8], end: usize) -> Bytes {
    let mut document = Vec::with_capacity(end + 2);
    document.extend_from_slice(&bytes[..=end]);
    document.push(b']');
    Bytes::from(document)
}

/// Read a local or in-memory source as rows.
///
/// `max_rows` bounds the decode of the row-oriented formats that can honour it
/// without reading the whole body — Parquet rows and CSV records — so a capped
/// run stops decoding at the cap instead of decoding the corpus and letting the
/// registry truncate afterwards. The retained rows are the same prefix the
/// uncapped decode would produce. Whole-document JSON must be parsed in full to
/// learn its rows, and the JSONL fallback reads a whole file, so neither is
/// bounded here.
///
/// `decoder` is the owning format's per-row typed decoder, applied to every
/// source that yields authored per-row JSON (and to the re-encoded projection
/// of a value-only Parquet/CSV row). A row it declines keeps the generic
/// `Value` row and its diagnostics.
fn jsonl_or_json_rows(
    source: &DatasetSource,
    wire: WireRetention,
    max_rows: Option<usize>,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    if let DatasetSource::Inline(Value::Object(object)) = source
        && let Some(Value::Array(values)) = object.get("data")
    {
        let mut rows = rows_from_values(values.clone(), "inline data", wire, decoder)?;
        if let Some(cap) = max_rows {
            rows.truncate(cap);
        }
        return Ok(rows);
    }
    match source {
        DatasetSource::Path(path)
            if supported_tabular_extension(path.to_string_lossy().as_ref()) == Some("parquet") =>
        {
            rows_from_remote_bytes_with(
                Bytes::from(read_plain_file(path)?),
                &path.display().to_string(),
                max_rows,
                wire,
                decoder,
            )
        }
        DatasetSource::Path(path)
            if supported_tabular_extension(path.to_string_lossy().as_ref()) == Some("csv") =>
        {
            rows_from_remote_bytes_with(
                Bytes::from(read_plain_file(path)?),
                &path.display().to_string(),
                max_rows,
                wire,
                decoder,
            )
        }
        DatasetSource::Path(path)
            if path.extension().and_then(|extension| extension.to_str()) == Some("json") =>
        {
            let mut rows = rows_from_public_bytes(
                &Bytes::from(read_plain_file(path)?),
                &path.display().to_string(),
                wire,
                decoder,
            )?;
            if let Some(cap) = max_rows {
                rows.truncate(cap);
            }
            Ok(rows)
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            let mut rows =
                rows_from_public_bytes(bytes, "in-memory public dataset", wire, decoder)?;
            if let Some(cap) = max_rows {
                rows.truncate(cap);
            }
            Ok(rows)
        }
        source => jsonl_rows_capped(source, wire, max_rows),
    }
}

/// Decode a remote body, retaining each row's authored bytes.
///
/// Raw-document consumers replay `RawRow::wire`, so this entry point keeps it.
/// Production callers pass their retention explicitly to
/// [`rows_from_remote_bytes_with`]; this retaining wrapper exists for the
/// reader tests that pin the byte-exact raw capture.
#[cfg(test)]
fn rows_from_remote_bytes(
    bytes: Bytes,
    label: &str,
    max_rows: Option<usize>,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    rows_from_remote_bytes_with(bytes, label, max_rows, WireRetention::Retain, decoder)
}

/// Decode a remote body, honouring the caller's wire retention.
fn rows_from_remote_bytes_with(
    bytes: Bytes,
    label: &str,
    max_rows: Option<usize>,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    match supported_tabular_extension(label) {
        Some("parquet") => decode_parquet(bytes, label, max_rows, wire, decoder),
        Some("csv") => rows_from_values(decode_csv(&bytes, label, max_rows)?, label, wire, decoder),
        // Every other body — `.json`, `.jsonl`/`.ndjson`, or unlabeled —
        // goes through `rows_from_public_bytes`, which keeps whole-document
        // acceptance (arrays, `{"data": [...]}` wrappers, and single
        // documents, pretty-printed included) with each row's exact authored
        // text as `wire`, and falls back to per-line JSONL reads — each
        // line's exact authored bytes as `wire` — for genuinely
        // line-delimited bodies.
        _ => {
            // Whole-document and line-delimited bodies both capture each row's
            // authored text; `wire` decides whether the capture outlives this
            // call. Raw-document callers reach here through
            // `rows_from_remote_bytes`, which asks for `Retain`.
            let mut rows = rows_from_public_bytes(&bytes, label, wire, decoder)?;
            if let Some(cap) = max_rows {
                rows.truncate(cap);
            }
            Ok(rows)
        }
    }
}

fn decode_parquet(
    bytes: Bytes,
    label: &str,
    max_rows: Option<usize>,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    let reader = SerializedFileReader::new(bytes).map_err(|error| {
        DatasetError::Validation(format!("failed to open {label} as Parquet: {error}"))
    })?;
    let rows = reader.get_row_iter(None).map_err(|error| {
        DatasetError::Validation(format!("failed to read Parquet rows from {label}: {error}"))
    })?;
    rows.take(max_rows.unwrap_or(usize::MAX))
        .enumerate()
        .map(|(index, row)| {
            let value = row.map(|row| row.to_json_value()).map_err(|error| {
                DatasetError::Validation(format!(
                    "failed to decode a Parquet row from {label}: {error}"
                ))
            })?;
            Ok(raw_row_from_value(index, value, label, wire, decoder))
        })
        .collect()
}

fn decode_csv(bytes: &[u8], label: &str, max_rows: Option<usize>) -> Result<Vec<Value>> {
    let mut reader = csv::Reader::from_reader(bytes);
    let headers = reader
        .headers()
        .map_err(|error| DatasetError::Validation(format!("invalid CSV {label}: {error}")))?
        .clone();
    reader
        .records()
        .take(max_rows.unwrap_or(usize::MAX))
        .enumerate()
        .map(|(index, record)| {
            let record = record.map_err(|error| {
                DatasetError::Validation(format!("invalid CSV {label} row {}: {error}", index + 2))
            })?;
            Ok(Value::Object(
                headers
                    .iter()
                    .zip(record.iter())
                    .map(|(key, value)| (key.to_string(), Value::String(value.to_string())))
                    .collect(),
            ))
        })
        .collect()
}

fn validate_hugging_face_coordinates(
    dataset: &str,
    subset: &str,
    split: &str,
    max_rows: Option<usize>,
) -> Result<()> {
    if dataset.split('/').count() != 2
        || dataset.split('/').any(str::is_empty)
        || subset.is_empty()
        || split.is_empty()
    {
        return Err(DatasetError::Validation(
            "Hugging Face dataset must be namespace/name and config/split must be non-empty".into(),
        ));
    }
    if max_rows == Some(0) {
        return Err(DatasetError::Validation(
            "Hugging Face max_rows must be positive when configured".into(),
        ));
    }
    Ok(())
}

fn supported_tabular_extension(path_or_url: &str) -> Option<&'static str> {
    let extension = match url::Url::parse(path_or_url) {
        Ok(url) => url.path().rsplit_once('.')?.1.to_ascii_lowercase(),
        Err(_) => path_or_url.rsplit_once('.')?.1.to_ascii_lowercase(),
    };
    match extension.as_str() {
        "parquet" => Some("parquet"),
        "json" => Some("json"),
        "jsonl" | "ndjson" => Some("jsonl"),
        "csv" => Some("csv"),
        _ => None,
    }
}

/// Resolve concrete file paths for one config/split from the dataset's
/// `cardData.configs[].data_files` mapping, when the dataset declares one.
///
/// Datasets frequently store data under names unrelated to the split (a single
/// root `traces.jsonl` mapped to `train`, say); the mapping is authoritative for
/// those. Only concrete tabular paths are returned — globs (e.g.
/// `data/*.parquet`) are left to the name-based fallback.
fn card_data_files(info: &Value, config: &str, split: &str) -> Vec<String> {
    let Some(configs) = info
        .get("cardData")
        .and_then(|card| card.get("configs"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    for entry in configs {
        let name = entry
            .get("config_name")
            .and_then(Value::as_str)
            .unwrap_or("default");
        if name != config {
            continue;
        }
        let Some(data_files) = entry.get("data_files").and_then(Value::as_array) else {
            continue;
        };
        for data_file in data_files {
            let file_split = data_file
                .get("split")
                .and_then(Value::as_str)
                .unwrap_or("train");
            if file_split != split {
                continue;
            }
            match data_file.get("path") {
                Some(Value::String(path)) => paths.push(path.clone()),
                Some(Value::Array(globs)) => {
                    paths.extend(globs.iter().filter_map(Value::as_str).map(str::to_string));
                }
                _ => {}
            }
        }
    }
    paths.retain(|path| !path.contains('*') && supported_tabular_extension(path).is_some());
    paths
}

fn path_matches_split(path: &str, split: &str) -> bool {
    let split = split.to_ascii_lowercase();
    let path = path.to_ascii_lowercase();
    let stem = path
        .rsplit('/')
        .next()
        .and_then(|name| name.rsplit_once('.').map(|(stem, _)| stem))
        .unwrap_or("");
    path.split('/').any(|component| component == split)
        || stem == split
        || stem.starts_with(&format!("{split}-"))
        || stem.contains(&format!("-{split}-"))
}

fn path_matches_subset(path: &str, subset: &str) -> bool {
    let subset = subset.to_ascii_lowercase();
    let path = path.to_ascii_lowercase();
    path.split('/').any(|component| component == subset)
        || path
            .rsplit('/')
            .next()
            .is_some_and(|name| name.starts_with(&format!("{subset}-")))
}

/// A stable, non-secret cache namespace for one Hub authority.
///
/// `HF_ENDPOINT` may contain userinfo, so the logical cache keys carry its
/// digest rather than its raw value. Trailing slashes do not create duplicate
/// namespaces for the same authority.
pub(crate) fn hf_endpoint_cache_component(endpoint: &str) -> String {
    blake3::hash(endpoint.trim_end_matches('/').as_bytes())
        .to_hex()
        .to_string()
}

fn hf_file_cache_key(endpoint: &str, dataset: &str, commit: &str, path: &str) -> String {
    let endpoint = hf_endpoint_cache_component(endpoint);
    format!("hf-file:{endpoint}:{dataset}:{commit}:{path}")
}

/// Keep the standard public-Hub cache reusable, but never let a mirror share
/// commit-addressed entries with another authority.
pub fn hf_hub_cache_path_for_endpoint(
    base: &std::path::Path,
    endpoint: &str,
) -> std::path::PathBuf {
    if endpoint.trim_end_matches('/') == "https://huggingface.co" {
        return base.to_path_buf();
    }
    base.join("aiperf-endpoints")
        .join(hf_endpoint_cache_component(endpoint))
}

/// Select the automatic dataset Hub-cache root for one authority.
///
/// This is the one base-root policy shared by native dataset downloads and
/// hosted offline reads: the core policy (`HF_HUB_CACHE`,
/// `HUGGINGFACE_HUB_CACHE`, `HF_HOME/hub`, `XDG_CACHE_HOME/huggingface/hub`,
/// then `HOME/.cache/huggingface/hub`), then the platform home's
/// `.cache/huggingface/hub`. The last step keeps the `hf-hub` client's own
/// home-directory default, so an ordinary Windows profile (`USERPROFILE`, no
/// `HOME` or cache variable) still has a cache. Mirror roots remain
/// authority-scoped; the public Hub reuses its standard cache directly. An
/// explicit hosted `cache_dir` bypasses this function.
pub fn automatic_hf_hub_cache_path(endpoint: &str) -> Result<std::path::PathBuf> {
    hf_hub_cache_base_with(aiperf_core::tokenizers::hugging_face_hub_cache(), || {
        // `huggingface_hub` resolves `~` through the passwd database when
        // HOME is unset, and the previous `dirs::home_dir()` did too, so a
        // minimal container keeps finding its existing cache.
        {
            // The passwd lookup is unix-only; Windows already falls back to USERPROFILE.
            let home = aiperf_core::fsio::path::home_dir();
            #[cfg(unix)]
            let home = home.or_else(aiperf_core::hf_credentials::passwd_home);
            home
        }
    })
    .map(|base| hf_hub_cache_path_for_endpoint(&base, endpoint))
    .ok_or_else(|| {
        DatasetError::Validation(
            "no Hugging Face cache directory is configured; set HF_HUB_CACHE, \
             HUGGINGFACE_HUB_CACHE, HF_HOME, XDG_CACHE_HOME, HOME, or USERPROFILE"
                .to_owned(),
        )
    })
}

/// The automatic Hub-cache base: the configured core root, else the platform
/// home's `.cache/huggingface/hub`. The home lookup runs only when no
/// configured root exists.
fn hf_hub_cache_base_with(
    configured: Option<std::path::PathBuf>,
    platform_home: impl FnOnce() -> Option<std::path::PathBuf>,
) -> Option<std::path::PathBuf> {
    configured
        .or_else(|| platform_home().map(|home| home.join(".cache").join("huggingface").join("hub")))
}

fn hf_hub_cache(endpoint: &str) -> Result<hf_hub::Cache> {
    automatic_hf_hub_cache_path(endpoint).map(hf_hub::Cache::new)
}

fn hugging_face_url_for_endpoint(endpoint: &str, parts: &[&str]) -> Result<url::Url> {
    let mut url =
        url::Url::parse(&format!("{}/", endpoint.trim_end_matches('/'))).map_err(|error| {
            DatasetError::Validation(format!("HF_ENDPOINT is not a valid base URL: {error}"))
        })?;
    let mut segments = url.path_segments_mut().map_err(|_| {
        DatasetError::Validation("Hugging Face base URL cannot accept path segments".into())
    })?;
    segments.clear();
    for part in parts {
        if *part == parts.get(2).copied().unwrap_or("") && part.contains('/') {
            segments.extend(part.split('/'));
        } else {
            segments.push(part);
        }
    }
    drop(segments);
    Ok(url)
}

/// Build the Hub dataset-file URL against the same explicit authority as
/// revision metadata. Each repository path component remains a URL segment.
pub fn dataset_file_url(
    endpoint: &str,
    dataset: &str,
    commit: &str,
    path: &str,
) -> Result<url::Url> {
    let mut url =
        url::Url::parse(&format!("{}/", endpoint.trim_end_matches('/'))).map_err(|error| {
            DatasetError::Validation(format!("HF_ENDPOINT is not a valid base URL: {error}"))
        })?;
    let mut segments = url.path_segments_mut().map_err(|_| {
        DatasetError::Validation("Hugging Face base URL cannot accept path segments".into())
    })?;
    segments.clear();
    segments.push("datasets");
    segments.extend(dataset.split('/'));
    segments.push("resolve");
    segments.push(commit);
    segments.extend(path.split('/'));
    drop(segments);
    Ok(url)
}

/// Split a whole-document JSON body into rows that keep each row's exact
/// authored text as `wire`: the elements are captured as [`RawValue`]s, so a
/// wide hash id keeps every digit instead of rounding through `f64` at the
/// container decode. Only sources with no authored per-row JSON text
/// (CSV/Parquet decode, typed-inline values) re-encode — see
/// `rows_from_values`.
///
/// The body is taken as owned [`Bytes`] so the JSONL fallback can retain each
/// row's `wire` as a zero-copy slice of it instead of copying every line.
fn rows_from_public_bytes(
    bytes: &Bytes,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    /// The final `data` member's raw text when the body is an object carrying
    /// `data`. A custom visitor keeps last-key-wins selection on a duplicated
    /// `data`, matching the whole-body `Value` decode (whose map keeps the
    /// last duplicate); a derive would reject the duplicate field instead.
    struct LastDataValue(Option<Box<RawValue>>);

    impl<'de> serde::Deserialize<'de> for LastDataValue {
        fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct LastDataVisitor;
            impl<'de> serde::de::Visitor<'de> for LastDataVisitor {
                type Value = LastDataValue;

                fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    formatter.write_str("a JSON object")
                }

                fn visit_map<A>(self, mut map: A) -> std::result::Result<LastDataValue, A::Error>
                where
                    A: serde::de::MapAccess<'de>,
                {
                    let mut data = None;
                    while let Some(key) = map.next_key::<String>()? {
                        if key == "data" {
                            data = map.next_value::<Option<Box<RawValue>>>()?;
                        } else {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                    Ok(LastDataValue(data))
                }
            }
            deserializer.deserialize_map(LastDataVisitor)
        }
    }

    // The whole-body `Value` decode stays the acceptance authority: every
    // member — ignored `data` siblings and overwritten duplicates included —
    // must satisfy its number/depth rules before any raw capture runs, and its
    // map's last-key-wins semantics select the `data` member. Its elements are
    // then MOVED into the rows alongside the raw texts (no second per-row
    // parse, no resident second tree).
    //
    // The gate's container shape can still differ from the raw text: with the
    // unified `raw_value` feature, a FIRST object key equal to serde_json's
    // reserved token (`$serde_json::private::RawValue`) makes the `Value`
    // visitor decode that member's string payload as the value (serde_json
    // 1.0.151 value/de.rs:121-147, raw.rs:342). Every raw-capture decode below
    // therefore fails closed with a refusal instead of trusting the shape.
    if let Ok(mut value) = serde_json::from_slice::<Value>(bytes) {
        // A releasing caller drops every captured raw text at
        // `rows_from_validated_pairs`, so the capture below would produce
        // nothing but a second walk of the body and one `Box<RawValue>` copy
        // per row. The `Value` decode above is the acceptance authority and
        // its elements are already the rows, so skip the capture entirely.
        // The shape guard below exists only to keep the raw text and the
        // `Value` tree in agreement; with no raw text there is nothing to
        // disagree with.
        if wire == WireRetention::Release {
            let values = if let Value::Object(object) = &mut value
                && let Some(Value::Array(data)) = object.get_mut("data")
            {
                std::mem::take(data)
            } else {
                match value {
                    Value::Array(values) => values,
                    other => vec![other],
                }
            };
            return rows_from_values(values, label, wire, decoder);
        }
        let shape_mismatch = || {
            DatasetError::Validation(format!(
                "{label}: JSON container shape differs between validation and raw capture"
            ))
        };
        // The `Value` map's `data` slot and the raw capture's last-wins slot
        // are the same occurrence.
        if let Value::Object(object) = &mut value
            && let Some(Value::Array(data_values)) = object.get_mut("data")
        {
            let LastDataValue(data) =
                serde_json::from_slice::<LastDataValue>(bytes).map_err(|_| shape_mismatch())?;
            let data = data.ok_or_else(shape_mismatch)?;
            let raws = serde_json::from_str::<Vec<Box<RawValue>>>(data.get())
                .map_err(|_| shape_mismatch())?;
            let values = std::mem::take(data_values);
            return rows_from_validated_pairs(values, raws, label, wire, decoder);
        }
        match value {
            Value::Array(values) => {
                let raws = serde_json::from_slice::<Vec<Box<RawValue>>>(bytes)
                    .map_err(|_| shape_mismatch())?;
                return rows_from_validated_pairs(values, raws, label, wire, decoder);
            }
            _ => {
                let whole =
                    serde_json::from_slice::<Box<RawValue>>(bytes).map_err(|_| shape_mismatch())?;
                return rows_from_validated_pairs(vec![value], vec![whole], label, wire, decoder);
            }
        }
    }
    crate::dataset::loader::rows_from_owned_bytes_with_decoder(
        bytes,
        None,
        crate::dataset::loader::JsonlFraming::Universal,
        wire,
        None,
        decoder,
    )
}

/// Rows split from a whole-document JSON container: each gate-validated
/// `Value` element paired with its exact authored raw text, in document
/// order. The gate's decode of an element is the same decode a per-row parse
/// of its raw text would produce — same text, same parser and features, and
/// the element's depth was accepted within the body — so no second per-row
/// parse runs, and each raw text moves into `wire` without another copy.
/// Wide-id digits survive only in the wire; inside `value` a wide id still
/// rounds through `f64`.
fn rows_from_validated_pairs(
    values: Vec<Value>,
    raws: Vec<Box<RawValue>>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    if values.len() != raws.len() {
        // Unreachable: both sides read the same accepted container. Fail
        // closed rather than silently dropping a row.
        return Err(DatasetError::Validation(format!(
            "{label}: container row count changed between validation and raw capture"
        )));
    }
    Ok(values
        .into_iter()
        .zip(raws)
        .enumerate()
        .map(|(index, (value, raw))| {
            // The container gate above already applied the whole-document
            // acceptance to this element, so a decoder that accepts it can
            // drop the element's `Value` instead of keeping the one the gate
            // built.
            let typed = decoder.and_then(|decoder| decoder(index, raw.get().as_bytes()));
            RawRow {
                source_scope: None,
                wire: match wire {
                    WireRetention::Retain => {
                        let text: Box<str> = raw.into();
                        Some(Bytes::from(String::from(text)))
                    }
                    WireRetention::Release => None,
                },
                value: match typed {
                    Some(_) => Value::Null,
                    None => value,
                },
                session_id: None,
                group_key: None,
                typed,
                origin: RowOrigin::JsonPointer {
                    path: None,
                    pointer: format!("{label}#/{index}"),
                },
            }
        })
        .collect())
}

/// Rows built from decoded values only: `wire` re-encodes the value and is
/// not byte-exact. Sources with authored per-row JSON text keep that exact
/// text instead — see `rows_from_public_bytes`, `rows_from_remote_bytes_with`,
/// `read_jsonl_head`, and `load_datasets_server_rows`.
///
/// `wire` decides whether the re-encoded text is kept, so a caller on a
/// [`WireRetention::Release`] path leaves `RawRow::wire` empty just as the
/// authored-bytes readers do.
///
/// A typed decoder is applied here too: a value-only source (Parquet, CSV, an
/// inline `data` array) has no authored per-row JSON text, so the decoder is
/// offered the row's re-encoded projection — the only form available.
fn rows_from_values(
    values: Vec<Value>,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    Ok(values
        .into_iter()
        .enumerate()
        .map(|(index, value)| raw_row_from_value(index, value, label, wire, decoder))
        .collect())
}

/// Build one [`RawRow`] from a value-only source.
///
/// The row is encoded at most once: the same bytes are offered to the typed
/// decoder and, when the caller retains it, kept as `wire`. A decoder that
/// accepts the row drops the generic `Value` tree (`value` becomes
/// [`Value::Null`]); one that declines leaves the generic row untouched.
fn raw_row_from_value(
    index: usize,
    value: Value,
    label: &str,
    wire: WireRetention,
    decoder: Option<&TypedRowDecoder>,
) -> RawRow {
    let encoded = if decoder.is_some() || matches!(wire, WireRetention::Retain) {
        serde_json::to_vec(&value).ok()
    } else {
        None
    };
    let typed = decoder
        .zip(encoded.as_deref())
        .and_then(|(decoder, bytes)| decoder(index, bytes));
    RawRow {
        source_scope: None,
        wire: match wire {
            WireRetention::Retain => encoded.map(Bytes::from),
            WireRetention::Release => None,
        },
        value: match typed {
            Some(_) => Value::Null,
            None => value,
        },
        session_id: None,
        group_key: None,
        typed,
        origin: RowOrigin::JsonPointer {
            path: None,
            pointer: format!("{label}#/{index}"),
        },
    }
}

#[cfg(test)]
#[path = "../../tests/dataset_huggingface/support/hf_cache.rs"]
pub(crate) mod hf_cache;

#[cfg(test)]
mod tests {
    use super::WireRetention;
    use super::hf_cache::{NEW_COMMIT, OLD_COMMIT, warm_branch_cache, with_hf_env};
    use crate::dataset::loader::{DatasetSource, LoadConfig};

    const PUBLIC_ENDPOINT: &str = "https://huggingface.co";

    /// Run environment-mutating Hub tests in fresh processes. The parent test
    /// harness remains parallel; only the isolated child contains one test.
    macro_rules! isolate_hf_environment {
        ($test:ident) => {
            if aiperf_test_support::isolation::ran_in_child(
                concat!(module_path!(), "::", stringify!($test)),
                &hf_env_cleared(),
            ) {
                return;
            }
        };
    }

    /// Child-isolation clear-set: every HF variable removed in the isolated
    /// child, so a test that sets only some of them starts from a known-clean
    /// slate instead of the ambient environment.
    fn hf_env_cleared() -> Vec<(&'static str, Option<&'static str>)> {
        super::hf_cache::HF_ENV_VARS
            .iter()
            .map(|var| (*var, None))
            .collect()
    }

    #[test]
    fn offline_environment_accepts_only_true_spellings() {
        isolate_hf_environment!(offline_environment_accepts_only_true_spellings);
        for value in ["1", "ON", "yes", "TRUE"] {
            with_hf_env(&[("HF_HUB_OFFLINE", value)], || {
                assert!(super::hugging_face_offline(), "{value} must be offline");
            });
        }
        for value in ["0", "false", "off", "unrelated", ""] {
            with_hf_env(&[("HF_HUB_OFFLINE", value)], || {
                assert!(
                    !super::hugging_face_offline(),
                    "{value:?} must leave the Hub online"
                );
            });
        }
    }

    /// The shard-concurrency selector only lowers the documented ceiling, so a
    /// malformed or oversized value cannot raise concurrency past four or stall
    /// acquisition at zero.
    #[test]
    fn shard_download_concurrency_selector_only_lowers_the_bound() {
        assert_eq!(super::shard_download_concurrency_from(None), 4);
        assert_eq!(super::shard_download_concurrency_from(Some("1")), 1);
        assert_eq!(super::shard_download_concurrency_from(Some(" 2 ")), 2);
        assert_eq!(super::shard_download_concurrency_from(Some("4")), 4);
        assert_eq!(super::shard_download_concurrency_from(Some("5")), 4);
        assert_eq!(super::shard_download_concurrency_from(Some("0")), 4);
        assert_eq!(super::shard_download_concurrency_from(Some("many")), 4);
    }

    /// Public-format acquisition releases the whole-file source buffer while
    /// raw-document acquisition keeps every row's authored bytes.
    ///
    /// The decoded rows are identical, so a composer that reads only
    /// `RawRow::value` produces the same dataset either way; the difference is
    /// only whether one shared corpus buffer stays resident for the whole
    /// build.
    #[test]
    fn public_acquisition_releases_local_wire_while_raw_acquisition_retains_it() {
        use crate::dataset::loader::{DatasetSource, LoadConfig};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        std::fs::write(&path, "{\"prompt\":\"first\"}\n{\"prompt\":\"second\"}\n").unwrap();
        let source = DatasetSource::Path(path);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let public = runtime
            .block_on(super::load_public_rows(&LoadConfig::new(source.clone())))
            .unwrap();
        assert_eq!(public.len(), 2);
        assert!(
            public.iter().all(|row| row.wire.is_none()),
            "public-format rows must not retain the shared source buffer"
        );

        let raw = runtime
            .block_on(super::load_raw_rows(&LoadConfig::new(source)))
            .unwrap();
        assert_eq!(raw.len(), 2);
        assert!(
            raw.iter().all(|row| row.wire.is_some()),
            "raw-document rows must keep their authored bytes"
        );

        assert!(
            public
                .iter()
                .zip(&raw)
                .all(|(released, retained)| released.value == retained.value),
            "releasing wire must not change the decoded rows"
        );
    }

    /// A whole-document `.json` body takes the `Value`-container reader rather
    /// than the line reader. That reader captures each row's authored text for
    /// `RawRow::wire`; the releasing path drops every capture, so it must skip
    /// the capture pass and still produce exactly the retaining path's rows.
    #[test]
    fn public_acquisition_releases_whole_document_wire_with_identical_rows() {
        use crate::dataset::loader::{DatasetSource, LoadConfig};

        // Array container, `{"data": [...]}` container, and a single document
        // are the three shapes the whole-document reader branches on.
        let bodies = [
            r#"[{"id":1,"text":"first"},{"id":2,"text":"second"}]"#,
            r#"{"meta":"ignored","data":[{"id":1,"text":"first"},{"id":2,"text":"second"}]}"#,
            r#"{"id":1,"text":"single"}"#,
        ];
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        for (index, body) in bodies.iter().enumerate() {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join(format!("rows-{index}.json"));
            std::fs::write(&path, body).unwrap();
            let source = DatasetSource::Path(path);

            let public = runtime
                .block_on(super::load_public_rows(&LoadConfig::new(source.clone())))
                .unwrap();
            let raw = runtime
                .block_on(super::load_raw_rows(&LoadConfig::new(source)))
                .unwrap();

            assert_eq!(public.len(), raw.len(), "body {index}: row count");
            assert!(
                public.iter().all(|row| row.wire.is_none()),
                "body {index}: a released row must not keep a captured raw text"
            );
            assert!(
                raw.iter().all(|row| row.wire.is_some()),
                "body {index}: the retaining path keeps the captured raw text"
            );
            assert!(
                public
                    .iter()
                    .zip(&raw)
                    .all(|(released, retained)| released.value == retained.value
                        && released.origin == retained.origin),
                "body {index}: skipping the capture must not change the decoded rows"
            );
        }
    }

    /// `load_raw_documents` follows the row reader's extension-based dispatch:
    /// a `.jsonl` path is framed one document per line with exact authored
    /// bytes (a line that is itself a JSON array stays ONE document), and a
    /// `.json` array path keeps its container split.
    #[test]
    fn raw_documents_follow_the_row_reader_path_dispatch() {
        use crate::dataset::loader::{DatasetSource, LoadConfig};

        let directory = tempfile::tempdir().unwrap();
        let jsonl = directory.path().join("rows.jsonl");
        std::fs::write(&jsonl, "[{\"a\":1},{\"a\":2}]\n{\"a\":3}\n").unwrap();
        let json = directory.path().join("rows.json");
        std::fs::write(&json, "[{\"a\":1},{\"a\":2}]").unwrap();

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let jsonl_documents = runtime
            .block_on(super::load_raw_documents(&LoadConfig::new(
                DatasetSource::Path(jsonl),
            )))
            .unwrap();
        assert_eq!(jsonl_documents.len(), 2, "one document per JSONL line");
        assert_eq!(
            jsonl_documents[0].wire.as_ref(),
            b"[{\"a\":1},{\"a\":2}]".as_slice()
        );
        assert_eq!(jsonl_documents[1].wire.as_ref(), b"{\"a\":3}".as_slice());

        let json_documents = runtime
            .block_on(super::load_raw_documents(&LoadConfig::new(
                DatasetSource::Path(json),
            )))
            .unwrap();
        assert_eq!(
            json_documents.len(),
            2,
            "a .json array keeps its container split"
        );
    }

    /// A remote source's row origin is a user-facing diagnostic. The fetch
    /// keeps the authored URL, but the origin stamped on each row must not
    /// carry its userinfo or credential query parameters — both the
    /// raw-document reader and the public row reader take the redacted label.
    #[test]
    fn remote_row_origins_redact_url_credentials() {
        use crate::dataset::loader::{DatasetSource, LoadConfig};

        let url = "https://user:password@example.invalid/data?token=secret&api_key=secret";
        let mut config = LoadConfig::new(DatasetSource::Url(url.to_owned()));
        config.fetcher = std::sync::Arc::new(StaticFetcher {
            body: Bytes::from_static(br#"[{"a":1}]"#),
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let documents = runtime
            .block_on(super::load_raw_documents(&config))
            .unwrap();
        assert_eq!(documents.len(), 1);
        let origin = documents[0].origin.to_string();
        assert!(origin.contains("example.invalid"), "{origin}");
        for secret in ["user", "password", "secret"] {
            assert!(
                !origin.contains(secret),
                "credential {secret:?} leaked into the raw-document origin: {origin}"
            );
        }

        let rows = runtime.block_on(super::load_public_rows(&config)).unwrap();
        assert_eq!(rows.len(), 1);
        let origin = rows[0].origin.to_string();
        assert!(origin.contains("example.invalid"), "{origin}");
        for secret in ["user", "password", "secret"] {
            assert!(
                !origin.contains(secret),
                "credential {secret:?} leaked into the row origin: {origin}"
            );
        }
    }

    /// The inline `{"data": [...]}` shape goes through `rows_from_values`,
    /// which re-encodes each value rather than keeping authored text. It must
    /// still honour the retention flag: public acquisition releases the
    /// re-encoded wire, raw acquisition keeps it.
    #[test]
    fn public_acquisition_releases_inline_data_wire_while_raw_acquisition_retains_it() {
        use crate::dataset::loader::{DatasetSource, LoadConfig};

        let source = DatasetSource::Inline(serde_json::json!({
            "data": [{"prompt": "first"}, {"prompt": "second"}]
        }));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let public = runtime
            .block_on(super::load_public_rows(&LoadConfig::new(source.clone())))
            .unwrap();
        assert_eq!(public.len(), 2);
        assert!(
            public.iter().all(|row| row.wire.is_none()),
            "the inline data-object shape must release its re-encoded wire"
        );

        let raw = runtime
            .block_on(super::load_raw_rows(&LoadConfig::new(source)))
            .unwrap();
        assert_eq!(raw.len(), 2);
        assert!(
            raw.iter().all(|row| row.wire.is_some()),
            "raw acquisition must keep the re-encoded wire"
        );
        assert!(
            public
                .iter()
                .zip(&raw)
                .all(|(released, retained)| released.value == retained.value),
            "releasing wire must not change the decoded rows"
        );
    }

    /// A local Parquet source decodes through `rows_from_values`, which
    /// re-encodes each value rather than keeping authored text. It must honour
    /// the retention flag too: public acquisition releases the re-encoded wire,
    /// raw acquisition keeps it.
    #[test]
    fn public_acquisition_releases_local_parquet_wire_while_raw_acquisition_retains_it() {
        use crate::dataset::loader::{DatasetSource, LoadConfig};

        let schema = Arc::new(
            parse_message_type(
                "message schema { REQUIRED BYTE_ARRAY prompt (UTF8); REQUIRED INT64 tokens; }",
            )
            .unwrap(),
        );
        let mut bytes = Vec::new();
        {
            let mut writer =
                SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
            let mut group = writer.next_row_group().unwrap();
            let mut prompt = group.next_column().unwrap().unwrap();
            prompt
                .typed::<ByteArrayType>()
                .write_batch(
                    &[
                        ByteArray::from("first".as_bytes().to_vec()),
                        ByteArray::from("second".as_bytes().to_vec()),
                    ],
                    None,
                    None,
                )
                .unwrap();
            prompt.close().unwrap();
            let mut tokens = group.next_column().unwrap().unwrap();
            tokens
                .typed::<parquet::data_type::Int64Type>()
                .write_batch(&[3, 4], None, None)
                .unwrap();
            tokens.close().unwrap();
            group.close().unwrap();
            writer.close().unwrap();
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        std::fs::write(&path, &bytes).unwrap();
        let source = DatasetSource::Path(path);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let public = runtime
            .block_on(super::load_public_rows(&LoadConfig::new(source.clone())))
            .unwrap();
        assert_eq!(public.len(), 2);
        assert!(
            public.iter().all(|row| row.wire.is_none()),
            "a local Parquet source must release its re-encoded wire on the public path"
        );

        let raw = runtime
            .block_on(super::load_raw_rows(&LoadConfig::new(source)))
            .unwrap();
        assert_eq!(raw.len(), 2);
        assert!(
            raw.iter().all(|row| row.wire.is_some()),
            "raw acquisition must keep the re-encoded wire"
        );
        assert!(
            public
                .iter()
                .zip(&raw)
                .all(|(released, retained)| released.value == retained.value),
            "releasing wire must not change the decoded rows"
        );
    }

    #[test]
    fn raw_jsonl_documents_preserve_nonrepresentable_wide_hashes_and_cap() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        let authored =
            r#"{"hash_ids":[18446744073709551617,170141183460469231731687303715884105727]}"#;
        std::fs::write(&path, format!("\n{authored}\n{{invalid-after-cap\n")).unwrap();
        let documents = super::read_jsonl_documents(&path, Some(1), "fixture").unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(documents[0].get(), authored);
        let value: serde_json::Value = serde_json::from_str(authored).unwrap();
        assert_ne!(serde_json::to_string(&value).unwrap(), authored);
        #[derive(serde::Deserialize)]
        struct Hashes {
            hash_ids: Vec<i128>,
        }
        let typed: Hashes = serde_json::from_str(documents[0].get()).unwrap();
        assert_eq!(typed.hash_ids, [18_446_744_073_709_551_617_i128, i128::MAX]);
        assert!(super::read_jsonl_documents(&path, None, "fixture").is_err());
    }

    #[test]
    fn duplicate_objects_use_the_existing_value_canonical_wire_for_that_row_only() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        let top_duplicate = r#"{"id":"first","id":"last","requests":[]}"#;
        let nested_duplicate =
            r#"{"id":"nested","requests":[{"model":"first","model":"last","in":1,"out":1}]}"#;
        let nested_totals_duplicate =
            r#"{"id":"nested-totals","requests":[],"totals":{"n":1,"n":2}}"#;
        let escaped_duplicate = format!(
            r#"{{"id":"first","{}u0069d":"last","requests":[]}}"#,
            char::from(92_u8)
        );
        let ordinary_wide = r#"{ "id":"exact", "hash_ids":[18446744073709551617] }"#;
        let sources = [
            top_duplicate,
            nested_duplicate,
            nested_totals_duplicate,
            escaped_duplicate.as_str(),
            ordinary_wide,
        ];
        std::fs::write(&path, sources.join("\n")).unwrap();
        let documents = super::read_jsonl_documents(&path, None, "fixture").unwrap();
        let reference = super::read_jsonl_head(
            &path,
            None,
            "fixture",
            WireRetention::Retain,
            None,
            RowValueDecode::Build,
        )
        .unwrap();
        assert_eq!(documents.len(), sources.len());
        for index in 0..4 {
            let validated = serde_json::from_str::<super::ValidatedJson>(sources[index]).unwrap();
            assert!(validated.has_duplicate_keys);
            assert_eq!(
                documents[index].get(),
                serde_json::to_string(&reference[index].value).unwrap()
            );
        }
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct StrictRoot {
            id: String,
            requests: Vec<serde_json::Value>,
        }
        let root: StrictRoot = serde_json::from_str(documents[0].get()).unwrap();
        assert_eq!(root.id, "last");
        assert!(root.requests.is_empty());
        assert!(
            !serde_json::from_str::<super::ValidatedJson>(ordinary_wide)
                .unwrap()
                .has_duplicate_keys
        );
        assert_eq!(documents[4].get(), ordinary_wide.trim());
        assert_ne!(
            documents[4].get(),
            serde_json::to_string(&reference[4].value).unwrap()
        );
    }

    #[test]
    fn raw_json_validation_matches_value_errors_without_retaining_a_tree() {
        for source in [
            r#"{"unknown":1e400}"#.to_owned(),
            r#"{"unterminated":[1,2}"#.to_owned(),
            format!("{}0{}", "[".repeat(130), "]".repeat(130)),
            "true false".to_owned(),
        ] {
            let expected = serde_json::from_str::<serde_json::Value>(&source)
                .err()
                .unwrap()
                .to_string();
            let actual = serde_json::from_str::<super::ValidatedJson>(&source)
                .err()
                .unwrap()
                .to_string();
            assert_eq!(actual, expected, "{source}");
        }
    }

    #[test]
    fn raw_jsonl_documents_keep_utf8_and_acquisition_error_precedence() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        std::fs::write(&path, b"{\"id\":\"schema-invalid-first\"}\n{\"x\":1e400}\n").unwrap();
        let expected = super::read_jsonl_head(
            &path,
            None,
            "fixture",
            WireRetention::Retain,
            None,
            RowValueDecode::Build,
        )
        .err()
        .unwrap()
        .to_string();
        let actual = super::read_jsonl_documents(&path, None, "fixture")
            .err()
            .unwrap()
            .to_string();
        assert_eq!(actual, expected);
        std::fs::write(&path, [0xff, b'\n']).unwrap();
        assert!(super::read_jsonl_documents(&path, None, "fixture").is_err());
    }

    use std::sync::Arc;

    use serde_json::json;

    use super::*;

    /// Frame `files` from local files named after their shard index, recording
    /// which shards were downloaded.
    fn local_shard_downloader<'a>(
        directory: &'a std::path::Path,
        downloaded: &'a std::sync::Mutex<Vec<String>>,
    ) -> impl Fn(&str) -> Result<std::path::PathBuf> + Sync + 'a {
        move |path: &str| {
            downloaded.lock().unwrap().push(path.to_owned());
            let index = path
                .rsplit_once('-')
                .and_then(|(_, tail)| tail.trim_end_matches(".jsonl").parse::<usize>().ok())
                .unwrap_or(0);
            let local = directory.join(format!("shard-{index}.jsonl"));
            std::fs::write(&local, format!("{{\"shard\":{index}}}\n"))?;
            Ok(local)
        }
    }

    #[test]
    fn jsonl_shards_keep_resolved_order() {
        let directory = tempfile::tempdir().unwrap();
        let files: Vec<String> = (0..6)
            .map(|index| format!("data/shard-{index}.jsonl"))
            .collect();
        let downloaded = std::sync::Mutex::new(Vec::new());
        let framed = read_jsonl_shards_with(
            "acme/data",
            "commit",
            &files,
            4,
            None,
            local_shard_downloader(directory.path(), &downloaded),
        )
        .unwrap();
        assert_eq!(framed.len(), files.len());
        for (index, file) in framed.iter().enumerate() {
            assert_eq!(file.shard_index, index);
            assert_eq!(
                file.label,
                format!("hf://acme/data@commit/{}", files[index])
            );
            assert_eq!(
                file.batches[0].bytes.as_ref(),
                format!("{{\"shard\":{index}}}\n").as_bytes(),
                "shard {index} was framed from another shard's bytes"
            );
        }
    }

    #[test]
    fn single_jsonl_shard_is_read_once() {
        let directory = tempfile::tempdir().unwrap();
        let files = vec!["data/shard-0.jsonl".to_owned()];
        let downloaded = std::sync::Mutex::new(Vec::new());
        let framed = read_jsonl_shards_with(
            "acme/data",
            "commit",
            &files,
            4,
            None,
            local_shard_downloader(directory.path(), &downloaded),
        )
        .unwrap();
        assert_eq!(framed.len(), 1);
        assert_eq!(framed[0].shard_index, 0);
        assert_eq!(downloaded.lock().unwrap().len(), 1);
    }

    #[test]
    fn empty_jsonl_shard_list_acquires_nothing() {
        let directory = tempfile::tempdir().unwrap();
        let downloaded = std::sync::Mutex::new(Vec::new());
        let framed = read_jsonl_shards_with(
            "acme/data",
            "commit",
            &[],
            1,
            None,
            local_shard_downloader(directory.path(), &downloaded),
        )
        .unwrap();
        assert!(framed.is_empty());
        assert!(downloaded.lock().unwrap().is_empty());
    }

    #[test]
    fn jsonl_shard_failure_is_the_first_in_source_order() {
        let directory = tempfile::tempdir().unwrap();
        let files: Vec<String> = (0..4)
            .map(|index| format!("data/shard-{index}.jsonl"))
            .collect();
        let download = |path: &str| {
            let index = path
                .rsplit_once('-')
                .and_then(|(_, tail)| tail.trim_end_matches(".jsonl").parse::<usize>().ok())
                .unwrap_or(0);
            if index >= 1 {
                return Err(DatasetError::Validation(format!("shard {index} failed")));
            }
            let local = directory.path().join("shard-0.jsonl");
            std::fs::write(&local, "{\"shard\":0}\n")?;
            Ok(local)
        };
        let error =
            read_jsonl_shards_with("acme/data", "commit", &files, 4, None, download).unwrap_err();
        assert!(
            error.to_string().contains("shard 1 failed"),
            "the earliest failing shard must win, got {error}"
        );
    }

    #[test]
    fn snapshot_commit_reads_the_commit_directory_of_a_nested_file() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let local = std::path::Path::new("/cache/hub/datasets--org--repo/snapshots")
            .join(commit)
            .join("glm-5.3-flash/public.dag.jsonl");
        assert_eq!(
            snapshot_commit(&local, "glm-5.3-flash/public.dag.jsonl").as_deref(),
            Some(commit)
        );
        let flat = std::path::Path::new("/cache/hub/datasets--org--repo/snapshots")
            .join(commit)
            .join("data.jsonl");
        assert_eq!(
            snapshot_commit(&flat, "data.jsonl").as_deref(),
            Some(commit)
        );
        // A layout that is not `snapshots/<hash>/<path>` names no commit.
        assert_eq!(
            snapshot_commit(std::path::Path::new("/tmp/a/b/data.jsonl"), "data.jsonl"),
            None
        );
        assert_eq!(
            snapshot_commit(
                std::path::Path::new("/cache/snapshots/main/data.jsonl"),
                "data.jsonl"
            ),
            None
        );
    }

    #[tokio::test]
    async fn fetch_dataset_file_refuses_an_escaping_path_before_any_acquisition() {
        for path in [
            "../outside.dag.jsonl",
            "/etc/passwd",
            "glm\\public.dag.jsonl",
            "a/../../b.dag.jsonl",
            "C:/x.dag.jsonl",
        ] {
            let error = fetch_dataset_file(PUBLIC_ENDPOINT, "org/repo", None, path)
                .await
                .expect_err("an escaping path is refused");
            assert!(
                error
                    .to_string()
                    .contains("must be a relative path inside the repository"),
                "{path}: {error}"
            );
        }
    }

    /// A cache-only policy serves the file from its own injected hub cache and
    /// refuses a miss by name. The unreachable injected endpoint contains any
    /// accidental network route without mutating process environment.
    #[test]
    fn fetch_dataset_file_with_acquisition_never_reaches_the_hub_when_cache_only() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    fetch_dataset_file_with_acquisition_never_reaches_the_hub_when_cache_only
                )
            ),
            &[],
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        warm_branch_cache(
            home.path(),
            "org/data",
            "main",
            NEW_COMMIT,
            "data.jsonl",
            b"{\"row\":1}\n",
        );
        let hub = home.path().join("hub");
        let policy = AcquisitionPolicy::CacheOnly {
            hf_endpoint: "http://127.0.0.1:9".to_owned(),
            hf_hub_cache: Some(hub.clone()),
            remote_cache_dir: None,
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let served = runtime
            .block_on(fetch_dataset_file_with_acquisition(
                "org/data",
                None,
                "data.jsonl",
                &policy,
            ))
            .expect("the cached file resolves under a cache-only policy");
        assert_eq!(served.commit.as_deref(), Some(NEW_COMMIT));
        assert_eq!(std::fs::read(&served.local_path).unwrap(), b"{\"row\":1}\n");

        let error = runtime
            .block_on(fetch_dataset_file_with_acquisition(
                "org/data",
                None,
                "data/missing.jsonl",
                &policy,
            ))
            .expect_err("an uncached file is refused");
        let message = error.to_string();
        assert!(
            message.contains("data/missing.jsonl")
                && message.contains("cache-only acquisition policy"),
            "{message}"
        );

        let error = runtime
            .block_on(fetch_dataset_file_with_acquisition(
                "org/data",
                None,
                "data.jsonl",
                &AcquisitionPolicy::CacheOnly {
                    hf_endpoint: "http://127.0.0.1:9".to_owned(),
                    hf_hub_cache: None,
                    remote_cache_dir: None,
                },
            ))
            .expect_err("a cache-only policy without a hub cache is refused");
        let message = error.to_string();
        assert!(
            message.contains("no resolvable Hugging Face cache")
                && message.contains("cache-only acquisition policy"),
            "{message}"
        );
    }

    #[test]
    fn hub_errors_never_echo_the_resolved_token() {
        assert_eq!(
            redact_hub_token(
                "401 for Bearer hf_secret_canary".to_owned(),
                Some("hf_secret_canary")
            ),
            "401 for Bearer <redacted>"
        );
        assert_eq!(redact_hub_token("plain".to_owned(), None), "plain");
        assert_eq!(redact_hub_token("plain".to_owned(), Some("")), "plain");
    }

    #[test]
    fn hf_shard_client_disables_progress_only_for_concurrent_downloads() {
        // ApiBuilder has no getter; its pinned dependency's Debug exposes the
        // configuration. Never print that string: it can contain HF tokens.
        let cache = hf_hub::Cache::new(std::path::PathBuf::from("unused"));
        let concurrent = format!(
            "{:?}",
            hf_api_builder_with_token(PUBLIC_ENDPOINT, &cache, false, 3, None)
        );
        assert!(
            concurrent.contains("progress: false"),
            "parallel HF shard downloads must disable progress rendering"
        );
        // The serial paths — one shard, a capped run, a read window of one, and
        // the public download — keep the bar, which is their only progress.
        let serial = format!(
            "{:?}",
            hf_api_builder_with_token(PUBLIC_ENDPOINT, &cache, true, 3, None)
        );
        assert!(
            serial.contains("progress: true"),
            "serial HF downloads must keep progress rendering"
        );
    }

    #[test]
    fn jsonl_failure_skips_suffix_framing_but_not_the_prefix() {
        let directory = tempfile::tempdir().unwrap();
        // Opening this path fails, so success proves the suffix never reaches
        // file opening/framing after the known failure, without timing a read.
        let missing = directory.path().join("must-not-open.jsonl");
        let first_failure = std::sync::atomic::AtomicUsize::new(1);
        assert!(
            frame_jsonl_shard_if_needed(missing.clone(), "suffix".into(), 2, &first_failure)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            frame_jsonl_shard_if_needed(missing, "prefix".into(), 0, &first_failure),
            Err(DatasetError::Io(_))
        ));
    }

    #[test]
    fn jsonl_shard_downloads_overlap() {
        let directory = tempfile::tempdir().unwrap();
        let files: Vec<String> = (0..4)
            .map(|index| format!("data/shard-{index}.jsonl"))
            .collect();
        // (in flight, peak) — a serial loop never reaches two in flight.
        let gate = std::sync::Mutex::new((0usize, 0usize));
        let condvar = std::sync::Condvar::new();
        let download = |path: &str| {
            {
                let mut state = gate.lock().unwrap();
                state.0 += 1;
                state.1 = state.1.max(state.0);
                condvar.notify_all();
                // Wait, bounded, for a second worker to enter. A serial loop
                // never provides one, so this times out and the assertion fails.
                let mut waits = 0;
                while state.0 < 2 && waits < 50 {
                    let (next, timeout) = condvar
                        .wait_timeout(state, std::time::Duration::from_millis(20))
                        .unwrap();
                    state = next;
                    if timeout.timed_out() {
                        waits += 1;
                    }
                }
                state.0 -= 1;
            }
            let index = path
                .rsplit_once('-')
                .and_then(|(_, tail)| tail.trim_end_matches(".jsonl").parse::<usize>().ok())
                .unwrap_or(0);
            let local = directory.path().join(format!("shard-{index}.jsonl"));
            std::fs::write(&local, format!("{{\"shard\":{index}}}\n"))?;
            Ok(local)
        };
        read_jsonl_shards_with("acme/data", "commit", &files, 4, None, download).unwrap();
        assert!(
            gate.lock().unwrap().1 >= 2,
            "shard downloads never overlapped"
        );
    }

    /// Populate `$HF_HOME/hub` exactly as a completed
    /// `download_dataset_file` download leaves it: `refs/<commit>`
    /// pointing at the commit and the file under `snapshots/<commit>/`
    /// (hf-hub 0.5.0 `CacheRepo::get` resolves through the ref).
    fn warm_hf_cache(
        home: &std::path::Path,
        dataset: &str,
        commit: &str,
        path: &str,
    ) -> std::path::PathBuf {
        let repo_dir = home
            .join("hub")
            .join(format!("datasets--{}", dataset.replace('/', "--")));
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs").join(commit), commit).unwrap();
        let snapshot_file = repo_dir.join("snapshots").join(commit).join(path);
        std::fs::create_dir_all(snapshot_file.parent().unwrap()).unwrap();
        std::fs::write(&snapshot_file, "{\"prompt\":\"x\"}\n").unwrap();
        snapshot_file
    }

    #[test]
    fn production_hub_streaming_preserves_wire_only_policy_through_public_acquisition() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::production_hub_streaming_preserves_wire_only_policy_through_public_acquisition"
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let local = warm_hf_cache(home.path(), "org/ds", OLD_COMMIT, "data/train.jsonl");
        // Skip intentionally defers even syntax validation to its consumer.
        // A Build mutation at either production forwarding site must fail here.
        let authored = b"  {not-json}  \n";
        std::fs::write(&local, authored).unwrap();
        let fetcher = std::sync::Arc::new(crate::dataset::HttpDatasetFetcher::new(cache.path()));
        assert!(fetcher.allows_hf_hub_streaming());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let metadata = serde_json::json!({
            "sha": OLD_COMMIT,
            "siblings": [{"rfilename":"data/train.jsonl", "size":authored.len()}]
        });
        runtime
            .block_on(fetcher.persist_cache_entry(
                &revision_cache_key(PUBLIC_ENDPOINT, "org/ds", OLD_COMMIT).unwrap(),
                &serde_json::to_vec(&metadata).unwrap(),
            ))
            .unwrap();
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: Some(1),
            revision: Some(OLD_COMMIT.into()),
        });
        config.fetcher = fetcher;
        config.acquisition = AcquisitionPolicy::Network {
            hf_endpoint: PUBLIC_ENDPOINT.to_owned(),
            remote_cache_dir: None,
            ambient_netrc: true,
        };
        with_hf_env(
            &[
                ("HF_HOME", home.path().to_str().unwrap()),
                ("HF_HUB_OFFLINE", "1"),
            ],
            || {
                let documents = runtime
                    .block_on(super::load_raw_documents(&config))
                    .unwrap();
                assert_eq!(documents.len(), 1);
                assert_eq!(documents[0].wire.as_ref(), b"{not-json}");
                assert!(runtime.block_on(super::load_raw_rows(&config)).is_err());
            },
        );
    }

    /// With no cache variable and no `HOME`, the platform home still supplies
    /// the standard hub cache, as `hf-hub`'s own default did; a configured root
    /// always wins and the home is not consulted.
    #[test]
    fn hub_cache_base_falls_back_to_the_platform_home() {
        let profile = std::path::PathBuf::from("profile-home");
        assert_eq!(
            hf_hub_cache_base_with(None, || Some(profile.clone())),
            Some(profile.join(".cache").join("huggingface").join("hub"))
        );
        let configured = std::path::PathBuf::from("configured-hub");
        assert_eq!(
            hf_hub_cache_base_with(Some(configured.clone()), || {
                panic!("a configured root must not consult the platform home")
            }),
            Some(configured)
        );
        assert_eq!(hf_hub_cache_base_with(None, || None), None);
    }

    /// An ordinary Windows profile sets `USERPROFILE` but none of the HF/XDG
    /// cache variables or `HOME`; native downloads and hosted reads must still
    /// agree on a cache root there instead of failing before any request.
    #[test]
    fn automatic_hub_cache_uses_the_profile_home_without_home_or_cache_variables() {
        isolate_hf_environment!(
            automatic_hub_cache_uses_the_profile_home_without_home_or_cache_variables
        );
        let profile = tempfile::tempdir().unwrap();
        with_hf_env(&[("USERPROFILE", profile.path().to_str().unwrap())], || {
            let hub = profile
                .path()
                .join(".cache")
                .join("huggingface")
                .join("hub");
            assert_eq!(automatic_hf_hub_cache_path(PUBLIC_ENDPOINT).unwrap(), hub);
            assert_eq!(
                automatic_hf_hub_cache_path("https://mirror.example").unwrap(),
                hf_hub_cache_path_for_endpoint(&hub, "https://mirror.example")
            );
        });
    }

    #[test]
    fn commit_hash_revisions_skip_revalidation() {
        assert!(is_commit_hash(OLD_COMMIT));
        assert!(!is_commit_hash("main"));
        assert!(!is_commit_hash("v1.0"));
        assert!(!is_commit_hash("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")); // uppercase: not a Python commit hash
        assert!(!is_commit_hash("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")); // 39 chars
    }

    #[test]
    fn only_commit_revisions_cache_their_metadata() {
        assert_eq!(
            revision_cache_key("https://huggingface.co", "org/ds", OLD_COMMIT),
            Some(format!(
                "hf-revision-blobs:{}:org/ds:{OLD_COMMIT}",
                hf_endpoint_cache_component("https://huggingface.co")
            )),
            "a commit sha names immutable content"
        );
        assert_eq!(
            revision_cache_key(PUBLIC_ENDPOINT, "org/ds", "main"),
            None,
            "a branch can move and must not be cached indefinitely"
        );
        assert_eq!(revision_cache_key(PUBLIC_ENDPOINT, "org/ds", "v1.0"), None);
    }

    #[test]
    fn cached_ref_commit_reads_the_ref_target() {
        isolate_hf_environment!(cached_ref_commit_reads_the_ref_target);
        let home = tempfile::tempdir().unwrap();
        warm_branch_cache(
            home.path(),
            "acme/widgets",
            "main",
            OLD_COMMIT,
            "data.jsonl",
            b"x",
        );
        with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
            assert_eq!(
                cached_ref_commit(
                    &hf_hub_cache(PUBLIC_ENDPOINT).unwrap(),
                    "acme/widgets",
                    "main"
                )
                .as_deref(),
                Some(OLD_COMMIT)
            );
            assert_eq!(
                cached_ref_commit(
                    &hf_hub_cache(PUBLIC_ENDPOINT).unwrap(),
                    "acme/widgets",
                    "other"
                ),
                None
            );
        });
    }

    #[test]
    fn branch_head_parses_lfs_sha256_before_the_pointer_blob_id() {
        let pointer_hash = "11".repeat(20); // 40-hex git blob id
        let content_hash = "aa".repeat(32); // 64-hex sha256
        let card_hash = "22".repeat(20);
        let tree_hash = "33".repeat(20);
        let body = serde_json::json!({
            "sha": NEW_COMMIT,
            "siblings": [
                // Live-Hub LFS shape: the content etag is lfs.sha256; blobId
                // is the pointer's git hash.
                {"rfilename": "trace.zst", "blobId": pointer_hash, "lfs": {"sha256": content_hash}},
                // Plain file: blobId is the content's blob hash.
                {"rfilename": "card.md", "blobId": card_hash},
                // The tree API's spelling, accepted as a fallback.
                {"rfilename": "tree.bin", "lfs": {"oid": tree_hash}},
                // Malformed hashes never become path components.
                {"rfilename": "evil", "blobId": "../../escape"},
            ]
        });
        let head = parse_branch_head(&body).unwrap();
        assert_eq!(head.commit, NEW_COMMIT);
        assert_eq!(
            head.etags,
            vec![
                ("trace.zst".to_owned(), content_hash),
                ("card.md".to_owned(), card_hash),
                ("tree.bin".to_owned(), tree_hash),
            ],
            "the malformed sibling is dropped"
        );
    }

    /// The revision-resolution payload carries each sibling's content length,
    /// so a truncated cache blob is detectable before any parse with no extra
    /// request. `lfs.size` is the content length; `size` covers plain files; a
    /// sibling that reports neither is left out rather than guessed.
    #[test]
    fn sibling_file_sizes_read_content_lengths_only() {
        let body = serde_json::json!({
            "siblings": [
                {"rfilename": "traces.jsonl", "size": 538_929_960u64,
                 "lfs": {"sha256": "aa".repeat(32), "size": 538_929_960u64}},
                {"rfilename": "card.md", "size": 1175u64},
                {"rfilename": "no-size.md"},
                {"rfilename": "zero.jsonl", "size": 0u64},
            ]
        });
        let sizes = sibling_file_sizes(&body);
        assert_eq!(sizes.get("traces.jsonl"), Some(&538_929_960));
        assert_eq!(sizes.get("card.md"), Some(&1175));
        assert_eq!(sizes.get("no-size.md"), None);
        assert_eq!(sizes.get("zero.jsonl"), None, "a zero length is not a size");
    }

    /// The branch revalidation reports the same sizes, so the online path
    /// verifies a cached blob without a second request.
    #[test]
    fn branch_head_carries_the_hub_reported_sizes() {
        let body = serde_json::json!({
            "sha": NEW_COMMIT,
            "siblings": [
                {"rfilename": "traces.jsonl", "size": 538_929_960u64,
                 "lfs": {"sha256": "aa".repeat(32), "size": 538_929_960u64}},
                {"rfilename": "card.md", "size": 1175u64},
            ]
        });
        let head = parse_branch_head(&body).unwrap();
        assert_eq!(
            head.sizes,
            vec![
                ("traces.jsonl".to_owned(), 538_929_960),
                ("card.md".to_owned(), 1175),
            ]
        );
    }

    /// A fetcher that records every request URL and serves one fixed body.
    struct RecordingFetcher {
        body: Bytes,
        urls: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for RecordingFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            self.urls.lock().unwrap().push(url.to_owned());
            Ok(self.body.clone())
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            self.urls.lock().unwrap().push(url.to_owned());
            Ok(self.body.clone())
        }
    }

    /// The revision-resolution request must ask for blob metadata. The Hub
    /// answers `rfilename` alone without `blobs=true`, which leaves
    /// `sibling_file_sizes` empty and makes `verify_cached_size` a silent no-op
    /// on the commit-pinned path — the one path that cannot fall back to
    /// `revalidate_branch`'s size-bearing repo-info request.
    #[test]
    fn revision_resolution_requests_blob_sizes_and_threads_them() {
        let body = serde_json::json!({
            "sha": NEW_COMMIT,
            "siblings": [
                {"rfilename": "traces.jsonl", "size": 538_929_960u64,
                 "lfs": {"sha256": "aa".repeat(32), "size": 538_929_960u64}},
                {"rfilename": "card.md", "size": 1175u64},
            ],
            "cardData": {"configs": [{"config_name": "default",
                "data_files": [{"split": "train", "path": "traces.jsonl"}]}]}
        });
        let fetcher = std::sync::Arc::new(RecordingFetcher {
            body: Bytes::from(serde_json::to_vec(&body).unwrap()),
            urls: std::sync::Mutex::new(Vec::new()),
        });
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: Some(NEW_COMMIT.into()),
        });
        config.fetcher = fetcher.clone();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (commit, files, sizes) = runtime
            .block_on(resolve_hugging_face_revision_files(
                &config, "org/ds", "default", "train", None, NEW_COMMIT,
            ))
            .unwrap();
        assert_eq!(commit, NEW_COMMIT);
        assert_eq!(files, vec!["traces.jsonl".to_owned()]);
        assert_eq!(
            sizes.get("traces.jsonl"),
            Some(&538_929_960),
            "the Hub-reported size must reach the download seam"
        );
        let urls = fetcher.urls.lock().unwrap();
        assert_eq!(urls.len(), 1);
        assert!(
            urls[0].contains("blobs=true"),
            "the size-bearing payload must be requested: {}",
            urls[0]
        );
    }

    /// A cached blob that is 27% of the Hub's length must be refused before
    /// it is parsed, naming the cache path and both byte counts. Offline
    /// cannot repair, so this is the fail-closed message.
    #[test]
    fn truncated_cached_blob_fails_closed_with_both_byte_counts() {
        isolate_hf_environment!(truncated_cached_blob_fails_closed_with_both_byte_counts);
        let home = tempfile::tempdir().unwrap();
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let local = warm_hf_cache(home.path(), "org/name", commit, "traces.jsonl");
        // The reported shape, scaled down: a blob at 27% of the Hub's length.
        let truncated = vec![b'x'; 143];
        std::fs::write(&local, &truncated).unwrap();
        let hf_home = home.path().to_str().unwrap().to_string();
        let error = with_hf_env(&[("HF_HUB_OFFLINE", "1"), ("HF_HOME", &hf_home)], || {
            download_dataset_file_checked(
                PUBLIC_ENDPOINT,
                "org/name",
                commit,
                "traces.jsonl",
                Some(538),
                true,
            )
            .unwrap_err()
        });
        let message = error.to_string();
        assert!(
            message.contains("143 bytes"),
            "the actual size must be named: {message}"
        );
        assert!(
            message.contains("538 bytes"),
            "the expected size must be named: {message}"
        );
        assert!(
            message.contains("truncated"),
            "the failure must be identified as truncation: {message}"
        );
        assert!(
            message.contains(&local.display().to_string()),
            "the cache path must be named: {message}"
        );
        assert!(
            !message.contains("column"),
            "a truncation must not surface as a JSON column offset: {message}"
        );
    }

    /// A matching length is not a mismatch: the verified path is returned
    /// untouched, so a healthy cache pays one `metadata` call and nothing else.
    #[test]
    fn a_cached_blob_of_the_expected_length_is_served() {
        isolate_hf_environment!(a_cached_blob_of_the_expected_length_is_served);
        let home = tempfile::tempdir().unwrap();
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let local = warm_hf_cache(home.path(), "org/name", commit, "data/train.jsonl");
        let size = std::fs::metadata(&local).unwrap().len();
        let hf_home = home.path().to_str().unwrap().to_string();
        let served = with_hf_env(&[("HF_HUB_OFFLINE", "1"), ("HF_HOME", &hf_home)], || {
            download_dataset_file_checked(
                PUBLIC_ENDPOINT,
                "org/name",
                commit,
                "data/train.jsonl",
                Some(size),
                true,
            )
        })
        .unwrap();
        assert_eq!(served, local);
    }

    /// A digest-named blob remains subject to content verification when the Hub
    /// also supplied its length. Equal lengths must not hide modified content.
    #[cfg(unix)]
    #[test]
    fn a_sized_hub_blob_with_a_same_length_digest_mismatch_fails_closed() {
        isolate_hf_environment!(a_sized_hub_blob_with_a_same_length_digest_mismatch_fails_closed);
        use sha2::{Digest, Sha256};

        let home = tempfile::tempdir().unwrap();
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let repo_dir = home.path().join("hub").join("datasets--org--name");
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs").join(commit), commit).unwrap();
        let original = b"{\"prompt\":\"a\"}\n";
        let modified = b"{\"prompt\":\"b\"}\n";
        assert_eq!(original.len(), modified.len());
        let digest = format!("{:x}", Sha256::digest(original));
        let blob = repo_dir.join("blobs").join(digest);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, original).unwrap();
        let pointer = repo_dir
            .join("snapshots")
            .join(commit)
            .join("data/train.jsonl");
        std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&blob, &pointer).unwrap();
        std::fs::write(&blob, modified).unwrap();

        let hf_home = home.path().to_str().unwrap().to_string();
        let error = with_hf_env(&[("HF_HUB_OFFLINE", "1"), ("HF_HOME", &hf_home)], || {
            download_dataset_file_checked(
                PUBLIC_ENDPOINT,
                "org/name",
                commit,
                "data/train.jsonl",
                Some(original.len() as u64),
                true,
            )
            .unwrap_err()
        });
        let message = error.to_string();
        assert!(message.contains("does not match"), "{message}");
        assert!(message.contains("HF_HUB_OFFLINE"), "{message}");
    }

    /// Without a Hub-reported size the blob's own digest name is the fallback
    /// identity, so a truncated cache entry still fails closed instead of being
    /// parsed. Offline cannot repair, so this is the fail-closed message.
    #[cfg(unix)]
    #[test]
    fn a_truncated_cached_blob_without_a_hub_size_fails_closed() {
        isolate_hf_environment!(a_truncated_cached_blob_without_a_hub_size_fails_closed);
        let home = tempfile::tempdir().unwrap();
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let repo_dir = home.path().join("hub").join("datasets--org--name");
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs").join(commit), commit).unwrap();
        // A digest-named blob whose content is a truncated record.
        let digest = "aa".repeat(32);
        let blob = repo_dir.join("blobs").join(&digest);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, br#"{"prompt":"x""#).unwrap();
        let pointer = repo_dir
            .join("snapshots")
            .join(commit)
            .join("data/train.jsonl");
        std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&blob, &pointer).unwrap();

        let hf_home = home.path().to_str().unwrap().to_string();
        let error = with_hf_env(&[("HF_HUB_OFFLINE", "1"), ("HF_HOME", &hf_home)], || {
            download_dataset_file(PUBLIC_ENDPOINT, "org/name", commit, "data/train.jsonl")
                .unwrap_err()
        });
        let message = error.to_string();
        assert!(message.contains("truncated"), "{message}");
        assert!(
            message.contains(&pointer.display().to_string()),
            "the cache path must be named: {message}"
        );
    }

    /// The parse-failure backstop: a record cut mid-document names the local
    /// file and its length instead of only a byte offset.
    #[test]
    fn a_truncated_jsonl_record_names_the_cache_file_and_size() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        let body = br#"{"id":"t1","hash_ids":[1,2"#;
        std::fs::write(&path, body).unwrap();
        let error = super::read_jsonl_head(
            &path,
            None,
            "hf://org/name@abc/traces.jsonl",
            WireRetention::Retain,
            None,
            RowValueDecode::Build,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("ends mid-document"),
            "the truncation signature must be named: {error}"
        );
        assert!(
            error.contains(&path.display().to_string()),
            "the cache file must be named: {error}"
        );
        assert!(
            error.contains(&format!("{} bytes", body.len())),
            "the file's length must be named: {error}"
        );
    }

    /// A complete but malformed record is a data error, not a truncation; the
    /// hint must not fire and dilute the real diagnostic.
    #[test]
    fn a_complete_malformed_record_keeps_the_plain_error() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        std::fs::write(&path, b"{\"id\":\"t1\",}\n").unwrap();
        let error = super::read_jsonl_head(
            &path,
            None,
            "fixture",
            WireRetention::Retain,
            None,
            RowValueDecode::Build,
        )
        .unwrap_err()
        .to_string();
        assert!(
            !error.contains("ends mid-document"),
            "a complete malformed record is not a truncation: {error}"
        );
    }

    #[test]
    fn offline_flags_require_a_true_spelling() {
        isolate_hf_environment!(offline_flags_require_a_true_spelling);
        with_hf_env(&[], || assert!(!hugging_face_offline()));
        with_hf_env(&[("HF_HUB_OFFLINE", "")], || {
            assert!(!hugging_face_offline())
        });
        with_hf_env(&[("TRANSFORMERS_OFFLINE", "")], || {
            assert!(!hugging_face_offline())
        });
        with_hf_env(
            &[("HF_HUB_OFFLINE", ""), ("TRANSFORMERS_OFFLINE", "")],
            || assert!(!hugging_face_offline()),
        );
        with_hf_env(&[("HF_HUB_OFFLINE", "1")], || {
            assert!(hugging_face_offline())
        });
        with_hf_env(&[("TRANSFORMERS_OFFLINE", "1")], || {
            assert!(hugging_face_offline())
        });
        with_hf_env(&[("HF_HUB_OFFLINE", "0")], || {
            assert!(!hugging_face_offline())
        });
        with_hf_env(
            &[("HF_HUB_OFFLINE", ""), ("TRANSFORMERS_OFFLINE", "1")],
            || assert!(hugging_face_offline()),
        );
    }

    /// The pure gate decision: a cache hit is always allowed through; a miss
    /// errors with the hf:// coordinate, both flags, and the remedy.
    #[test]
    fn offline_gate_rejects_only_a_cache_miss() {
        let cached =
            std::path::PathBuf::from("/cache/datasets--org--name/snapshots/abc/data.jsonl");
        assert!(reject_offline_cache_miss("org/name", "abc", "data.jsonl", Some(cached)).is_ok());
        let error =
            reject_offline_cache_miss("org/name", "abc123", "data/train.jsonl", None).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("hf://org/name@abc123/data/train.jsonl"),
            "msg: {message}"
        );
        assert!(
            message.contains("HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE"),
            "msg: {message}"
        );
        assert!(
            message.contains("Run online once to populate the cache"),
            "msg: {message}"
        );
    }

    /// Offline + warm cache: the gate passes and hf-hub's cache-first `.get()`
    /// serves the snapshot path with no network access.
    #[test]
    fn offline_cache_hit_serves_from_the_local_hf_cache() {
        isolate_hf_environment!(offline_cache_hit_serves_from_the_local_hf_cache);
        let home = tempfile::tempdir().unwrap();
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let expected = warm_hf_cache(home.path(), "org/name", commit, "data/train.jsonl");
        let hf_home = home.path().to_str().unwrap().to_string();
        let local = with_hf_env(&[("HF_HUB_OFFLINE", "1"), ("HF_HOME", &hf_home)], || {
            download_dataset_file(PUBLIC_ENDPOINT, "org/name", commit, "data/train.jsonl").unwrap()
        });
        assert_eq!(local, expected);
    }

    /// Offline + cache miss: fail fast with the offline error before any
    /// network attempt, naming the coordinate, both flags, and the remedy.
    #[test]
    fn offline_cache_miss_fails_fast_with_the_offline_error() {
        isolate_hf_environment!(offline_cache_miss_fails_fast_with_the_offline_error);
        let home = tempfile::tempdir().unwrap();
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let hf_home = home.path().to_str().unwrap().to_string();
        let error = with_hf_env(
            &[("TRANSFORMERS_OFFLINE", "1"), ("HF_HOME", &hf_home)],
            || {
                download_dataset_file(PUBLIC_ENDPOINT, "org/name", commit, "data/train.jsonl")
                    .unwrap_err()
            },
        );
        assert_eq!(
            error.to_string(),
            format!(
                "invalid dataset: dataset file hf://org/name@{commit}/data/train.jsonl is not \
                 present in the Hugging Face cache and HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE is \
                 set. Run online once to populate the cache, or unset \
                 HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE."
            )
        );
    }

    /// Flags unset entirely: the download path is unchanged — a warm cache
    /// still serves through hf-hub's cache-first `.get()` with no gate.
    #[test]
    fn online_path_is_ungated_and_serves_a_warm_cache() {
        isolate_hf_environment!(online_path_is_ungated_and_serves_a_warm_cache);
        let home = tempfile::tempdir().unwrap();
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let expected = warm_hf_cache(home.path(), "org/name", commit, "data/train.jsonl");
        let hf_home = home.path().to_str().unwrap().to_string();
        let local = with_hf_env(&[("HF_HOME", &hf_home)], || {
            download_dataset_file(PUBLIC_ENDPOINT, "org/name", commit, "data/train.jsonl").unwrap()
        });
        assert_eq!(local, expected);
    }

    use parquet::data_type::{ByteArray, ByteArrayType};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    #[test]
    fn parquet_decoder_preserves_nested_capable_json_scalars() {
        let schema = Arc::new(
            parse_message_type(
                "message schema { REQUIRED BYTE_ARRAY prompt (UTF8); REQUIRED INT64 tokens; }",
            )
            .unwrap(),
        );
        let mut bytes = Vec::new();
        let mut writer = SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
        let mut row_group = writer.next_row_group().unwrap();
        let mut prompt = row_group.next_column().unwrap().unwrap();
        prompt
            .typed::<ByteArrayType>()
            .write_batch(
                &[
                    ByteArray::from("hello".as_bytes().to_vec()),
                    ByteArray::from("world".as_bytes().to_vec()),
                ],
                None,
                None,
            )
            .unwrap();
        prompt.close().unwrap();
        let mut tokens = row_group.next_column().unwrap().unwrap();
        tokens
            .typed::<parquet::data_type::Int64Type>()
            .write_batch(&[3, 4], None, None)
            .unwrap();
        tokens.close().unwrap();
        row_group.close().unwrap();
        writer.close().unwrap();
        let rows = decode_parquet(
            Bytes::from(bytes),
            "fixture.parquet",
            Some(1),
            WireRetention::Release,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].value, json!({"prompt":"hello","tokens":3}));
        assert!(rows[0].typed.is_none());
    }

    /// A Parquet row has no authored JSON text, but the typed decoder must
    /// still execute on this route: it is offered the row's re-encoded
    /// projection, and an accepted row drops the generic `Value` tree.
    ///
    /// This is the fallback a wide `alpaca` corpus takes when the Dataset
    /// Viewer `/rows` API is unavailable or non-deterministic. A Parquet row
    /// has no authored JSON text, so the typed decoder is offered the row's
    /// re-encoded projection on both Parquet readers.
    #[test]
    fn parquet_reader_applies_the_typed_decoder() {
        use crate::dataset::loader::HfInstructionRow;

        fn instruction_decoder() -> TypedRowDecoder {
            Arc::new(|_index: usize, line: &[u8]| {
                let value: Value = serde_json::from_slice(line).ok()?;
                let prompt = value.get("instruction")?.as_str()?.to_owned();
                Some(TypedRowPayload::HfInstruction(Box::new(HfInstructionRow {
                    prompt: Some(prompt),
                    has_prompt_column: true,
                    is_object: true,
                    columns: None,
                })))
            })
        }

        let schema = Arc::new(
            parse_message_type(
                "message schema { REQUIRED BYTE_ARRAY instruction (UTF8); \
                 REQUIRED BYTE_ARRAY output (UTF8); }",
            )
            .unwrap(),
        );
        let mut bytes = Vec::new();
        {
            let mut writer =
                SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
            let mut row_group = writer.next_row_group().unwrap();
            let mut instruction = row_group.next_column().unwrap().unwrap();
            instruction
                .typed::<ByteArrayType>()
                .write_batch(
                    &[
                        ByteArray::from("do the thing".as_bytes().to_vec()),
                        ByteArray::from("do the other".as_bytes().to_vec()),
                    ],
                    None,
                    None,
                )
                .unwrap();
            instruction.close().unwrap();
            let mut output = row_group.next_column().unwrap().unwrap();
            output
                .typed::<ByteArrayType>()
                .write_batch(
                    &[
                        ByteArray::from("unread completion".as_bytes().to_vec()),
                        ByteArray::from("also unread".as_bytes().to_vec()),
                    ],
                    None,
                    None,
                )
                .unwrap();
            output.close().unwrap();
            row_group.close().unwrap();
            writer.close().unwrap();
        }

        // The in-memory reader (`decode_parquet`) applies the decoder.
        let decoder = instruction_decoder();
        let rows = decode_parquet(
            Bytes::from(bytes.clone()),
            "data/train.parquet",
            None,
            WireRetention::Release,
            Some(&decoder),
        )
        .unwrap();
        assert_eq!(rows.len(), 2);
        for (index, row) in rows.iter().enumerate() {
            assert!(row.value.is_null(), "row {index} kept a Value tree");
            let Some(TypedRowPayload::HfInstruction(typed)) = row.typed.as_ref() else {
                panic!("row {index} did not take the typed decode");
            };
            assert_eq!(
                typed.prompt.as_deref(),
                Some(["do the thing", "do the other"][index])
            );
        }

        // The seeked local-file reader (`read_parquet_head`) applies it too.
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("train.parquet");
        std::fs::write(&path, &bytes).unwrap();
        let rows = read_parquet_head(
            &path,
            None,
            "data/train.parquet",
            WireRetention::Release,
            Some(&decoder),
        )
        .unwrap();
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter()
                .all(|row| row.value.is_null() && row.typed.is_some()),
            "the seeked Parquet reader must apply the typed decoder"
        );
    }

    /// Write one-column Parquet with `prompts`, one row each.
    fn write_prompt_parquet(path: &std::path::Path, prompts: &[&str]) {
        let schema = Arc::new(
            parse_message_type("message schema { REQUIRED BYTE_ARRAY prompt (UTF8); }").unwrap(),
        );
        let file = std::fs::File::create(path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, Default::default()).unwrap();
        let mut row_group = writer.next_row_group().unwrap();
        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<ByteArrayType>()
            .write_batch(
                &prompts
                    .iter()
                    .map(|prompt| ByteArray::from(prompt.as_bytes().to_vec()))
                    .collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
        column.close().unwrap();
        row_group.close().unwrap();
        writer.close().unwrap();
    }

    /// The row cap reaches the local Parquet decode instead of being applied
    /// after a full read, and the retained rows are exactly the uncapped
    /// prefix — same values, wire bytes, and origins.
    #[test]
    fn capped_local_parquet_read_is_the_uncapped_prefix() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_prompt_parquet(&path, &["a", "b", "c", "d"]);
        let source = DatasetSource::Path(path);

        let all = super::jsonl_or_json_rows(&source, WireRetention::Retain, None, None).unwrap();
        assert_eq!(all.len(), 4);
        let capped =
            super::jsonl_or_json_rows(&source, WireRetention::Retain, Some(2), None).unwrap();
        assert_eq!(capped.len(), 2);
        for (capped, uncapped) in capped.iter().zip(&all) {
            assert_eq!(capped.value, uncapped.value);
            assert_eq!(capped.wire, uncapped.wire);
            assert_eq!(capped.origin, uncapped.origin);
        }
    }

    /// The same prefix property for a local JSONL path, where the cap stops
    /// the per-record decode instead of the whole-file parse.
    #[test]
    fn capped_local_jsonl_read_is_the_uncapped_prefix() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        std::fs::write(
            &path,
            "{\"prompt\":\"a\"}\n{\"prompt\":\"b\"}\n{\"prompt\":\"c\"}\n",
        )
        .unwrap();
        let source = DatasetSource::Path(path);

        let all = super::jsonl_or_json_rows(&source, WireRetention::Retain, None, None).unwrap();
        assert_eq!(all.len(), 3);
        let capped =
            super::jsonl_or_json_rows(&source, WireRetention::Retain, Some(2), None).unwrap();
        assert_eq!(capped.len(), 2);
        for (capped, uncapped) in capped.iter().zip(&all) {
            assert_eq!(capped.value, uncapped.value);
            assert_eq!(capped.wire, uncapped.wire);
            assert_eq!(capped.origin, uncapped.origin);
        }
    }

    /// `load_public_rows_capped` is the entry point the loaders use; it reads
    /// `LoadConfig::max_rows`, while `load_public_rows` stays uncapped.
    #[tokio::test]
    async fn load_public_rows_capped_reads_the_configured_cap() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        std::fs::write(
            &path,
            "{\"prompt\":\"a\"}\n{\"prompt\":\"b\"}\n{\"prompt\":\"c\"}\n",
        )
        .unwrap();
        let mut config = LoadConfig::new(DatasetSource::Path(path));
        config.max_rows = Some(2);
        assert_eq!(super::load_public_rows(&config).await.unwrap().len(), 3);
        assert_eq!(
            super::load_public_rows_capped(&config).await.unwrap().len(),
            2
        );
    }

    /// Write a Parquet file with `groups` row groups of `rows_per_group` rows,
    /// one UTF8 `prompt` column, so a cap can be exercised both across and
    /// within row-group boundaries.
    fn write_multi_row_group_parquet(path: &std::path::Path, groups: usize, rows_per_group: usize) {
        let schema = Arc::new(
            parse_message_type("message schema { REQUIRED BYTE_ARRAY prompt (UTF8); }").unwrap(),
        );
        let mut bytes = Vec::new();
        let mut writer = SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
        let mut ordinal = 0usize;
        for _ in 0..groups {
            let mut row_group = writer.next_row_group().unwrap();
            let mut prompt = row_group.next_column().unwrap().unwrap();
            let values: Vec<ByteArray> = (0..rows_per_group)
                .map(|_| {
                    let text = format!("row-{ordinal}");
                    ordinal += 1;
                    ByteArray::from(text.into_bytes())
                })
                .collect();
            prompt
                .typed::<ByteArrayType>()
                .write_batch(&values, None, None)
                .unwrap();
            prompt.close().unwrap();
            row_group.close().unwrap();
        }
        writer.close().unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    /// A capped Parquet read must return exactly the prefix the uncapped read
    /// produces before truncation — across row groups and inside one.
    #[test]
    fn capped_parquet_decode_returns_the_uncapped_prefix() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_multi_row_group_parquet(&path, 3, 4);
        let source = DatasetSource::Path(path);
        let full = jsonl_or_json_rows(&source, WireRetention::Retain, None, None).unwrap();
        assert_eq!(full.len(), 12, "the fixture must hold every row");
        for cap in [0usize, 1, 3, 4, 5, 8, 11, 12, 13, 64] {
            let capped =
                jsonl_or_json_rows(&source, WireRetention::Retain, Some(cap), None).unwrap();
            let expected = &full[..cap.min(full.len())];
            assert_eq!(capped.len(), expected.len(), "cap {cap}");
            for (got, want) in capped.iter().zip(expected) {
                assert_eq!(got.value, want.value, "cap {cap}");
                assert_eq!(got.wire, want.wire, "cap {cap}");
            }
        }
    }

    /// The CSV read honours the same prefix contract.
    #[test]
    fn capped_csv_decode_returns_the_uncapped_prefix() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.csv");
        std::fs::write(&path, "prompt,tokens\nhello,3\nworld,4\nthird,5\n").unwrap();
        let source = DatasetSource::Path(path);
        let full = jsonl_or_json_rows(&source, WireRetention::Retain, None, None).unwrap();
        assert_eq!(full.len(), 3);
        for cap in [0usize, 1, 2, 3, 9] {
            let capped =
                jsonl_or_json_rows(&source, WireRetention::Retain, Some(cap), None).unwrap();
            let expected = &full[..cap.min(full.len())];
            assert_eq!(capped.len(), expected.len(), "cap {cap}");
            for (got, want) in capped.iter().zip(expected) {
                assert_eq!(got.value, want.value, "cap {cap}");
                assert_eq!(got.wire, want.wire, "cap {cap}");
            }
        }
    }

    /// A hash id above `u64::MAX` whose decimal digits `f64` cannot represent
    /// exactly (the recorded-trace `scalar::hash_i128_from_raw_text` example).
    const WIDE_HASH_TEXT: &str = "184467440737095516170";

    /// Assert the exact wire text kept the wide hash digits while the decoded
    /// `Value` (capped at `u64`/`f64`) re-encodes to different digits — the
    /// split that makes wire retention matter.
    fn assert_wire_exact_and_value_rounded(row: &RawRow) {
        let wire = String::from_utf8(row.wire.as_deref().unwrap().to_vec()).unwrap();
        assert!(
            wire.contains(WIDE_HASH_TEXT),
            "wire must keep the exact authored digits: {wire}"
        );
        let reencoded = serde_json::to_vec(&row.value).unwrap();
        assert!(
            !String::from_utf8_lossy(&reencoded).contains(WIDE_HASH_TEXT),
            "the f64-rounded value must not look like the authored digits: {reencoded:?}"
        );
    }

    #[test]
    fn read_jsonl_head_preserves_exact_wide_hash_wire() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("traces.jsonl");
        let authored = format!("{{\"hash_ids\":[{WIDE_HASH_TEXT}]}}");
        std::fs::write(&file, format!("{authored}\n")).unwrap();

        let rows = read_jsonl_head(
            &file,
            None,
            "traces.jsonl",
            WireRetention::Retain,
            None,
            RowValueDecode::Build,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wire.as_deref().unwrap(), authored.as_bytes());
        assert_wire_exact_and_value_rounded(&rows[0]);
    }

    /// A wire-only caller gets the authored line and no `Value` tree, and the
    /// wide hash digits survive exactly — the recorded-trace artifact route.
    #[test]
    fn read_jsonl_head_wire_only_keeps_the_authored_line_without_a_value() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("traces.jsonl");
        let authored = format!("{{\"hash_ids\":[{WIDE_HASH_TEXT}]}}");
        std::fs::write(&file, format!("{authored}\n")).unwrap();

        let rows = read_jsonl_head(
            &file,
            None,
            "traces.jsonl",
            WireRetention::Retain,
            None,
            RowValueDecode::Skip,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wire.as_deref().unwrap(), authored.as_bytes());
        assert_eq!(
            rows[0].value,
            Value::Null,
            "a wire-only row must not build a Value tree"
        );
    }

    /// The wire-only artifact reader performs no acquisition-time validation.
    ///
    /// `1e400` is outside `f64` range, so the `Build` route rejects the line
    /// here with `invalid_jsonl_line`. With `Skip` no `serde_json` call runs at
    /// all: the line is trimmed and copied, and the consumer's decode is the
    /// sole syntax authority. This is the deliberate weakening the recorded-
    /// trace loader relies on, pinned so it cannot regress into silent
    /// acceptance.
    #[test]
    fn read_jsonl_head_wire_only_does_not_validate_the_line() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("traces.jsonl");
        let authored = "{\"block_size\":1e400}";
        std::fs::write(&file, format!("{authored}\n")).unwrap();

        let error = read_jsonl_head(
            &file,
            None,
            "traces.jsonl",
            WireRetention::Retain,
            None,
            RowValueDecode::Build,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("invalid JSONL line"), "{error}");

        let rows = read_jsonl_head(
            &file,
            None,
            "traces.jsonl",
            WireRetention::Retain,
            None,
            RowValueDecode::Skip,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wire.as_deref().unwrap(), authored.as_bytes());
        assert_eq!(rows[0].value, Value::Null);
        // The consumer's own decode is what refuses it.
        assert!(serde_json::from_slice::<Value>(&rows[0].wire.clone().unwrap()).is_err());
    }

    /// A releasing caller keeps the decoded row and drops the per-row copy of
    /// the authored line; the decoded content and origin are unchanged.
    #[test]
    fn read_jsonl_head_release_keeps_the_decoded_row_without_the_wire() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("traces.jsonl");
        std::fs::write(&file, "{\"text\":\"first\"}\n{\"text\":\"second\"}\n").unwrap();

        let released = read_jsonl_head(
            &file,
            None,
            "traces.jsonl",
            WireRetention::Release,
            None,
            RowValueDecode::Build,
        )
        .unwrap();
        let retained = read_jsonl_head(
            &file,
            None,
            "traces.jsonl",
            WireRetention::Retain,
            None,
            RowValueDecode::Build,
        )
        .unwrap();

        assert_eq!(released.len(), retained.len());
        assert!(released.iter().all(|row| row.wire.is_none()));
        assert!(retained.iter().all(|row| row.wire.is_some()));
        assert!(
            released.iter().zip(&retained).all(|(released, retained)| {
                released.value == retained.value && released.origin == retained.origin
            }),
            "dropping the wire must not change the decoded rows"
        );
    }

    #[test]
    fn read_jsonl_head_trims_jsonl_whitespace_and_keeps_source_origin() {
        // Lines padded with JSONL whitespace beyond JSON's own (Unicode
        // White_Space plus U+001C..U+001F, e.g. NBSP or an RFC 7464 RS) parse
        // after trimming, matching the shared JSONL loader; the wire is the
        // trimmed exact authored text, and the origin stays the authored
        // source label with the row number rather than the local cache path.
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("traces.jsonl");
        let padded = "\u{a0}{\"text\":\"ok\"}\u{1e}";
        std::fs::write(&file, format!("{padded}\n")).unwrap();

        let rows = read_jsonl_head(
            &file,
            None,
            "hf://org/ds@rev/traces.jsonl",
            WireRetention::Retain,
            None,
            RowValueDecode::Build,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wire.as_deref().unwrap(), br#"{"text":"ok"}"#);
        assert_eq!(rows[0].value.get("text").unwrap(), "ok");
        assert_eq!(
            rows[0].origin,
            RowOrigin::JsonPointer {
                path: None,
                pointer: "hf://org/ds@rev/traces.jsonl#/0".to_owned(),
            }
        );
    }

    /// A fetcher that serves one fixed body: `load_datasets_server_rows`
    /// consumes `config.fetcher` for every `/rows` page.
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

    /// A fetcher that answers every request with one HTTP status and records the
    /// URLs it was asked for, so a test can prove whether the revision fallback
    /// ran.
    struct FailingFetcher {
        status: u16,
        requested: std::sync::Mutex<Vec<String>>,
    }

    impl FailingFetcher {
        fn new(status: u16) -> Self {
            Self {
                status,
                requested: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn requested(&self) -> Vec<String> {
            self.requested
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for FailingFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            self.requested
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_owned());
            Err(DatasetError::HttpStatus {
                status: self.status,
                message: "throttled".to_owned(),
                error_code: None,
                error_type: "HttpError".to_owned(),
                public_message: None,
            })
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            self.fetch(url, "", bearer_token).await
        }
    }

    /// An unpinned Hugging Face config whose every fetch reaches `fetcher`.
    fn failing_hf_config(fetcher: std::sync::Arc<FailingFetcher>) -> LoadConfig {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher;
        config
    }

    /// A current-thread runtime on a paused clock, so the production
    /// [`super::VIEWER_THROTTLE_QUIET_WAIT`] elapses in virtual time instead of
    /// blocking the suite for the real duration.
    fn paused_clock_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap()
    }

    /// Assert that a persistently throttled load paid exactly one production
    /// quiet wait on the paused runtime, with no scheduling tolerance.
    fn assert_one_production_quiet_wait(elapsed: std::time::Duration) {
        let wait = super::VIEWER_THROTTLE_QUIET_WAIT;
        assert_eq!(
            elapsed, wait,
            "a paused load pays exactly one production quiet wait"
        );
    }

    /// A throttled `/rows` request must not substitute the repository-artifact
    /// fallback: that path downloads whole shards and changes the artifact
    /// shape, and a throttle is transient rather than Viewer unavailability.
    #[test]
    fn throttled_rows_request_does_not_fall_back_to_revision_artifacts() {
        let fetcher = std::sync::Arc::new(FailingFetcher::new(429));
        let config = failing_hf_config(fetcher.clone());
        let runtime = paused_clock_runtime();

        let (error, elapsed) = runtime.block_on(async {
            let started = aiperf_core::clock::test_util::paused_clock::PausedClock::new();
            let error = super::load_hugging_face_rows(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            )
            .await
            .unwrap_err();
            (error, started.elapsed())
        });

        assert_one_production_quiet_wait(elapsed);

        assert!(
            matches!(error, DatasetError::Transient(_)),
            "a throttle is transient, got {error:?}"
        );
        let text = error.to_string();
        assert!(
            text.contains("429"),
            "the throttle status must be named: {text}"
        );
        assert!(
            text.contains("org/ds") && text.contains("default") && text.contains("train"),
            "the error must name the dataset coordinates: {text}"
        );
        assert!(
            fetcher.requested().iter().all(|url| url.contains("/rows")),
            "the revision fallback must not run: {:?}",
            fetcher.requested()
        );
    }

    /// A non-throttle Viewer failure keeps the documented repository-artifact
    /// fallback, so the throttle decision does not narrow the general recovery.
    #[test]
    fn non_throttle_rows_failure_still_falls_back_to_revision_artifacts() {
        let fetcher = std::sync::Arc::new(FailingFetcher::new(500));
        let config = failing_hf_config(fetcher.clone());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let error = runtime
            .block_on(super::load_hugging_face_rows(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .unwrap_err();

        assert!(
            fetcher
                .requested()
                .iter()
                .any(|url| url.contains("/api/datasets/org/ds/revision/main")),
            "a non-throttle failure must still take the revision fallback: {:?}",
            fetcher.requested()
        );
        assert!(
            !matches!(error, DatasetError::Transient(_)),
            "the combined fallback failure is not a bare throttle: {error:?}"
        );
    }

    /// The windowed reader's first-page fallback follows the same decision.
    #[test]
    fn windowed_throttled_rows_request_does_not_fall_back_to_revision_artifacts() {
        let fetcher = std::sync::Arc::new(FailingFetcher::new(429));
        let config = failing_hf_config(fetcher.clone());
        let cursor = std::sync::Mutex::new(None);
        let runtime = paused_clock_runtime();

        let (error, elapsed) = runtime.block_on(async {
            let started = aiperf_core::clock::test_util::paused_clock::PausedClock::new();
            let error = super::load_public_rows_windowed(&cursor, &config, 100)
                .await
                .unwrap_err();
            (error, started.elapsed())
        });

        assert_one_production_quiet_wait(elapsed);

        assert!(
            matches!(error, DatasetError::Transient(_)),
            "a throttle is transient, got {error:?}"
        );
        assert!(
            fetcher.requested().iter().all(|url| url.contains("/rows")),
            "the revision fallback must not run: {:?}",
            fetcher.requested()
        );
    }

    /// Run `load_datasets_server_rows` against a fetcher serving one fixed
    /// `/rows` page body, through one decoder under one wire retention.
    fn rows_page_bytes_result_with(
        body: &[u8],
        decode: RowsPageDecode,
        wire: WireRetention,
    ) -> Result<Vec<RawRow>> {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = std::sync::Arc::new(StaticFetcher {
            body: Bytes::copy_from_slice(body),
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(load_datasets_server_rows_with(
            &config,
            "org/ds",
            "default",
            "train",
            None,
            None,
            RowsPagePolicy {
                decode,
                retention: wire,
                value_decode: RowValueDecode::Build,
            },
            None,
        ))
    }

    /// The Dataset Viewer route keeps the captured row text and skips the
    /// per-row `Value` tree for a wire-only caller, with the wide hash digits
    /// intact — the recorded-trace unpinned route.
    #[test]
    fn viewer_rows_wire_only_keep_the_served_text_without_a_value() {
        let body = format!(
            "{{\"num_rows_total\":1,\"rows\":[{{\"row\":{{\"hash_ids\":[{WIDE_HASH_TEXT}]}}}}]}}"
        );
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = std::sync::Arc::new(StaticFetcher {
            body: Bytes::from(body),
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let rows = runtime
            .block_on(load_datasets_server_rows_with(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                None,
                RowsPagePolicy {
                    decode: RowsPageDecode::Fused,
                    retention: WireRetention::Retain,
                    value_decode: RowValueDecode::Skip,
                },
                None,
            ))
            .unwrap();
        assert_eq!(rows.len(), 1);
        let wire = std::str::from_utf8(rows[0].wire.as_deref().unwrap()).unwrap();
        assert!(
            wire.contains(WIDE_HASH_TEXT),
            "the served row text must survive verbatim: {wire}"
        );
        assert_eq!(
            rows[0].value,
            Value::Null,
            "a wire-only row must not build a Value tree"
        );
    }

    /// A Dataset Viewer Hugging Face source reaches `load_raw_documents` as
    /// wire-only documents.
    ///
    /// This is the changed arm end to end: the `decode` knob threaded through
    /// `load_hugging_face_rows` → `load_datasets_server_rows` →
    /// `RowsPagePolicy`, plus the `raw_document_from_wire_only_row` glue. No
    /// other test calls `load_raw_documents` with a Hugging Face source, so
    /// swapping `Skip` for `Build` here would silently erase the measured win.
    #[test]
    fn hugging_face_viewer_raw_documents_are_wire_only() {
        let authored = format!("{{\"hash_ids\":[{WIDE_HASH_TEXT}]}}");
        let body = format!("{{\"num_rows_total\":1,\"rows\":[{{\"row\":{authored}}}]}}");
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = std::sync::Arc::new(StaticFetcher {
            body: Bytes::from(body),
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let documents = runtime
            .block_on(super::load_raw_documents(&config))
            .unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(
            documents[0].wire.as_ref(),
            authored.as_bytes(),
            "the document must be the served row text verbatim"
        );
        assert_eq!(
            documents[0].origin,
            RowOrigin::JsonPointer {
                path: None,
                pointer: "hf://org/ds/default/train/0".to_owned(),
            }
        );

        // The rows the acquisition produced carry no `Value` tree. This is
        // the same seam `load_raw_documents` uses, so swapping `Skip` for
        // `Build` there fails here.
        let rows = runtime
            .block_on(super::load_hugging_face_raw_document_rows(&config))
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].value,
            Value::Null,
            "a wire-only row must not build a Value tree"
        );
        assert_eq!(rows[0].wire.as_deref(), Some(authored.as_bytes()));
    }

    #[test]
    fn hugging_face_raw_documents_honor_the_loader_row_cap() {
        let body = Bytes::from_static(
            br#"{"num_rows_total":3,"rows":[{"row":{"text":"row-0"}},{"row":{"text":"row-1"}},{"row":{"text":"row-2"}}]}"#,
        );
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.max_rows = Some(1);
        config.fetcher = std::sync::Arc::new(StaticFetcher { body });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let documents = runtime
            .block_on(super::load_raw_documents(&config))
            .unwrap();
        assert_eq!(documents.len(), 1, "the recorded document count");
        assert_eq!(documents[0].wire.as_ref(), br#"{"text":"row-0"}"#);
    }

    /// A revision-pinned Hugging Face source reaches `load_raw_documents` as
    /// wire-only documents on the injected-fetcher artifact route.
    ///
    /// The production artifact route streams through `hf-hub` and
    /// `read_jsonl_head` (covered directly by
    /// `read_jsonl_head_wire_only_keeps_the_authored_line_without_a_value`);
    /// this drives the same `decode` threading through
    /// `load_hugging_face_revision_rows` and the whole-body fallback.
    #[test]
    fn hugging_face_revision_raw_documents_are_wire_only() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (config, _fetcher) = revision_source(None);

        let documents = runtime
            .block_on(super::load_raw_documents(&config))
            .unwrap();
        assert_eq!(documents.len(), 6);
        assert_eq!(
            documents[0].wire.as_ref(),
            br#"{"id":0,"text":"row 0"}"#,
            "the document must be the authored shard line verbatim"
        );
        assert_eq!(documents[5].wire.as_ref(), br#"{"id":5,"text":"row 5"}"#);

        let rows = runtime
            .block_on(super::load_hugging_face_raw_document_rows(&config))
            .unwrap();
        assert_eq!(rows.len(), 6);
        assert!(
            rows.iter().all(|row| row.value == Value::Null),
            "a wire-only acquisition must not build any Value tree"
        );
        assert_eq!(
            rows[0].wire.as_deref(),
            Some(br#"{"id":0,"text":"row 0"}"#.as_slice())
        );
    }

    /// Serves one fixed body and records every URL it was asked for, so a test
    /// can assert how many round trips a windowed start makes.
    struct CountingFetcher {
        body: Bytes,
        urls: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for CountingFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            self.urls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_owned());
            Ok(self.body.clone())
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            // An unpinned `/rows` page has no cache key, so the loader reaches
            // `fetch_uncached` through the default `fetch_retrying`. Record it
            // here too, or a test counting round trips sees none.
            self.urls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_owned());
            Ok(self.body.clone())
        }
    }

    /// A windowed start must learn `num_rows_total` from the page it already
    /// downloaded. Before this, it issued a second `/rows` request
    /// (`offset=0&length=1`) purely to read that member, paying a whole round
    /// trip for bytes the first page had already returned.
    #[test]
    fn windowed_start_reads_total_from_the_first_page_without_a_probe() {
        let page = r#"{"num_rows_total":250,"rows":[{"row":{"text":"a"}}]}"#;
        let fetcher = std::sync::Arc::new(CountingFetcher {
            body: Bytes::from(page.to_owned()),
            urls: std::sync::Mutex::new(Vec::new()),
        });
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let rows = runtime
            .block_on(load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        assert_eq!(rows.len(), 1);
        let urls = fetcher
            .urls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(
            urls.len(),
            1,
            "the windowed start must issue exactly one request, got {urls:?}"
        );
        assert!(
            !urls.iter().any(|url| url.ends_with("length=1")),
            "no separate num_rows_total probe may be issued: {urls:?}"
        );
        match cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .expect("the cursor continues while rows remain")
        {
            HfLoadCursor::Rest { total, offset, .. } => {
                assert_eq!(*total, Some(250), "the total comes from the page");
                assert_eq!(*offset, 1);
            }
            HfLoadCursor::Exhausted => {
                panic!("the Viewer start must leave a REST cursor, not an exhausted one")
            }
        }
    }

    /// A page that omits `num_rows_total` keeps the probe fallback, so an
    /// unknown total still pages until a short page rather than assuming the
    /// first window is the whole split.
    #[test]
    fn windowed_start_falls_back_to_the_probe_when_the_page_omits_the_total() {
        let page = r#"{"rows":[{"row":{"text":"a"}}]}"#;
        let fetcher = std::sync::Arc::new(CountingFetcher {
            body: Bytes::from(page.to_owned()),
            urls: std::sync::Mutex::new(Vec::new()),
        });
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime
            .block_on(load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        let urls = fetcher
            .urls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(
            urls.len(),
            2,
            "an absent total must fall back to the probe: {urls:?}"
        );
        assert!(
            urls.iter().any(|url| url.ends_with("length=1")),
            "the probe request is the fallback: {urls:?}"
        );
    }

    /// Run one page body through BOTH decoders and require the same outcome.
    ///
    /// Every acceptance test below therefore pins the fused walk against the
    /// three-pass walk it replaces, not just against the expected result.
    fn rows_page_bytes_result(body: &[u8]) -> Result<Vec<RawRow>> {
        let fused = rows_page_bytes_result_with(body, RowsPageDecode::Fused, WireRetention::Retain);
        let three_pass =
            rows_page_bytes_result_with(body, RowsPageDecode::ThreePass, WireRetention::Retain);
        match (&fused, &three_pass) {
            (Ok(fused_rows), Ok(three_pass_rows)) => {
                assert_eq!(fused_rows.len(), three_pass_rows.len(), "row count");
                for (index, (fused_row, three_pass_row)) in
                    fused_rows.iter().zip(three_pass_rows.iter()).enumerate()
                {
                    assert_eq!(fused_row.wire, three_pass_row.wire, "wire {index}");
                    assert_eq!(fused_row.value, three_pass_row.value, "value {index}");
                    assert_eq!(fused_row.origin, three_pass_row.origin, "origin {index}");
                }
            }
            (Err(_), Err(_)) => {}
            _ => panic!("acceptance parity: fused={fused:?} three_pass={three_pass:?}"),
        }
        fused
    }

    fn rows_page_result(body: &str) -> Result<Vec<RawRow>> {
        rows_page_bytes_result(body.as_bytes())
    }

    /// [`rows_page_result`] under an explicit wire retention, so the releasing
    /// public path can be compared against the retaining raw-document path.
    fn rows_page_result_with(body: &str, wire: WireRetention) -> Result<Vec<RawRow>> {
        rows_page_bytes_result_with(body.as_bytes(), RowsPageDecode::Fused, wire)
    }

    #[test]
    fn datasets_server_rows_refuse_a_partial_conversion() {
        let partial = r#"{"num_rows_total":1,"partial":true,"rows":[{"row":{"text":"ok"}}]}"#;
        let error = rows_page_result(partial).unwrap_err();
        assert!(
            error.to_string().contains("partial"),
            "a partial conversion must be refused: {error}"
        );

        // `partial: false` is a complete split and loads normally.
        let complete = r#"{"num_rows_total":1,"partial":false,"rows":[{"row":{"text":"ok"}}]}"#;
        assert_eq!(rows_page_result(complete).unwrap().len(), 1);

        // A non-boolean flag is a malformed page, not a silent acceptance.
        let malformed = r#"{"num_rows_total":1,"partial":"yes","rows":[{"row":{"text":"ok"}}]}"#;
        assert!(
            rows_page_result(malformed).is_err(),
            "a non-boolean partial flag must be rejected"
        );
    }

    #[test]
    fn rows_page_cache_key_is_revision_aware_and_never_caches_unpinned() {
        let identity = |revision, num_rows_total| RowsPageCacheIdentity {
            endpoint: "https://huggingface.co",
            dataset: "org/ds",
            subset: "default",
            split: "train",
            revision,
            num_rows_total,
        };
        assert_eq!(
            rows_page_cache_key(identity(None, Some(250)), 0, 100),
            None,
            "an unpinned page has no stable identity and must not be cached"
        );
        assert_eq!(
            rows_page_cache_key(identity(Some("abc"), None), 0, 100),
            None,
            "a page whose split size is unknown cannot be keyed"
        );
        let first = rows_page_cache_key(identity(Some("abc"), Some(250)), 0, 100).unwrap();
        let second = rows_page_cache_key(identity(Some("def"), Some(250)), 0, 100).unwrap();
        assert_ne!(first, second, "a revision change must be a cache miss");
        assert!(first.contains("abc"));
        // `x-revision` is the dataset revision, so a same-revision re-conversion
        // that changes the row count must also be a miss.
        let resized = rows_page_cache_key(identity(Some("abc"), Some(300)), 0, 100).unwrap();
        assert_ne!(
            first, resized,
            "a row-count change at the same revision must be a cache miss"
        );
    }

    #[test]
    fn hf_cache_identities_are_scoped_by_endpoint() {
        let public = "https://huggingface.co";
        let mirror = "https://mirror.example";
        let other_mirror = "https://other-mirror.example";

        let identity = |endpoint| RowsPageCacheIdentity {
            endpoint,
            dataset: "org/ds",
            subset: "default",
            split: "train",
            revision: Some("abc"),
            num_rows_total: Some(250),
        };
        assert_ne!(
            rows_page_cache_key(identity(public), 0, 100),
            rows_page_cache_key(identity(mirror), 0, 100),
            "the same Viewer coordinates on two authorities must not share rows"
        );
        assert_ne!(
            revision_cache_key(public, "org/ds", OLD_COMMIT),
            revision_cache_key(mirror, "org/ds", OLD_COMMIT),
            "commit-shaped metadata is only immutable within one authority"
        );
        let public_file = hf_file_cache_key(public, "org/ds", OLD_COMMIT, "train.json");
        let mirror_file = hf_file_cache_key(mirror, "org/ds", OLD_COMMIT, "train.json");
        assert_ne!(public_file, mirror_file);
        assert_eq!(
            mirror_file,
            hf_file_cache_key(
                "https://mirror.example/",
                "org/ds",
                OLD_COMMIT,
                "train.json",
            ),
            "a trailing slash must not fork an authority's cache"
        );
        assert!(!mirror_file.contains("mirror.example"));

        let base = std::path::Path::new("/hub");
        assert_eq!(hf_hub_cache_path_for_endpoint(base, public), base);
        assert_ne!(
            hf_hub_cache_path_for_endpoint(base, mirror),
            hf_hub_cache_path_for_endpoint(base, other_mirror),
            "streaming downloads from two mirrors must not share blobs"
        );
        assert_eq!(
            hf_hub_cache_path_for_endpoint(base, mirror),
            hf_hub_cache_path_for_endpoint(base, "https://mirror.example/"),
        );

        assert_eq!(
            dataset_viewer_url_for_endpoint(mirror, "info")
                .unwrap()
                .as_str(),
            "https://datasets-server.mirror.example/info",
            "the Viewer authority follows the Hub authority"
        );
    }

    #[test]
    fn dataset_viewer_url_changes_only_the_host_of_a_credential_bearing_endpoint() {
        for (endpoint, path, expected) in [
            (
                "https://review-user:review-password@huggingface.co",
                "info",
                "https://review-user:review-password@datasets-server.huggingface.co/info",
            ),
            (
                "https://review-user:review-password@mirror.example:8443/hub/",
                "rows",
                "https://review-user:review-password@datasets-server.mirror.example:8443/hub/rows",
            ),
            (
                "http://localhost:8080",
                "rows",
                "http://datasets-server.localhost:8080/rows",
            ),
        ] {
            assert_eq!(
                dataset_viewer_url_for_endpoint(endpoint, path)
                    .unwrap()
                    .as_str(),
                expected,
                "{endpoint}"
            );
        }
        assert!(
            dataset_viewer_url_for_endpoint("not a url", "info")
                .unwrap_err()
                .to_string()
                .contains("not a valid base URL")
        );
        let error = dataset_viewer_url_for_endpoint("http://127.0.0.1:8080", "info")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Dataset Viewer host cannot be derived")
                && !error.contains("not a valid base URL"),
            "a valid IP endpoint is not blamed as an invalid URL: {error}"
        );
    }

    #[test]
    fn windowed_rows_refuse_a_partial_conversion() {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = std::sync::Arc::new(StaticFetcher {
            body: Bytes::from_static(
                br#"{"num_rows_total":1,"partial":true,"rows":[{"row":{"text":"ok"}}]}"#,
            ),
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let result = runtime.block_on(fetch_rest_page(
            &config, "org/ds", "default", "train", None, None, true, 0, 100,
        ));
        assert!(result.is_err(), "a partial page must not become a load");
    }

    #[test]
    fn datasets_server_rows_retain_exact_served_row_text() {
        let page = format!(
            "{{\"num_rows_total\":1,\"rows\":[{{\"row\":{{\"hash_ids\":[{WIDE_HASH_TEXT}]}}}}]}}"
        );
        let rows = rows_page_result(&page).unwrap();
        assert_eq!(rows.len(), 1);
        assert_wire_exact_and_value_rounded(&rows[0]);
    }

    /// The public-format path asks for `Release`, so the served row text must
    /// not outlive acquisition. The decoded rows are identical either way —
    /// only the retained per-row copy differs — so a composer that reads
    /// `RawRow::value` produces the same dataset.
    #[test]
    fn datasets_server_rows_release_leaves_wire_empty_with_identical_values() {
        let page = concat!(
            r#"{"num_rows_total":2,"rows":["#,
            r#"{"row":{"text":"first","hash_ids":[123456789012345678901234567890]}},"#,
            r#"{"row":null}"#,
            r#"]}"#
        );
        let retained = rows_page_result_with(page, WireRetention::Retain).unwrap();
        let released = rows_page_result_with(page, WireRetention::Release).unwrap();

        assert_eq!(released.len(), 2);
        assert!(
            retained.iter().all(|row| row.wire.is_some()),
            "the retaining path keeps the served text"
        );
        assert!(
            released.iter().all(|row| row.wire.is_none()),
            "the releasing path must not keep a copy nothing reads"
        );
        let values =
            |rows: &[RawRow]| -> Vec<Value> { rows.iter().map(|row| row.value.clone()).collect() };
        assert_eq!(values(&retained), values(&released));
        let origins = |rows: &[RawRow]| -> Vec<RowOrigin> {
            rows.iter().map(|row| row.origin.clone()).collect()
        };
        assert_eq!(origins(&retained), origins(&released));
    }

    #[test]
    fn datasets_server_rows_validate_whole_envelope_before_raw_capture() {
        // An ignored envelope sibling that overflows f64 must fail the same
        // whole-page `Value` gate the baseline applied: raw capture alone
        // skips ignored members without numeric or depth checks.
        let page = r#"{"num_rows_total":1,"rows":[{"row":{"text":"ok"}}],"features":1e999}"#;
        assert!(
            rows_page_result(page).is_err(),
            "an out-of-range ignored sibling must be rejected"
        );

        // Depth parity with the baseline whole-page decoder: an over-depth
        // ignored sibling, and a row that fits the budget on its own but not
        // nested inside its envelope, are accepted exactly when the whole-page
        // `Value` parse accepts them. What is actually enforced (pinned
        // serde_json 1.0.151): `Deserializer::new` starts `remaining_depth`
        // at 128 and `disable_recursion_limit: false` even with the unified
        // `unbounded_depth` feature — the feature only exposes the opt-out
        // (de.rs:57-68,1356-1384) — so the budget applies here; the parity
        // oracle is the control, the level arithmetic its sanity pin.
        let deep_sibling = format!(
            r#"{{"num_rows_total":1,"rows":[{{"row":{{"text":"ok"}}}}],"features":{}}}"#,
            "[".repeat(512) + &"]".repeat(512)
        );
        let baseline = serde_json::from_slice::<Value>(deep_sibling.as_bytes());
        assert!(
            baseline.is_err(),
            "a 512-deep ignored sibling exceeds the whole-page depth budget"
        );
        assert_eq!(
            rows_page_result(&deep_sibling).is_ok(),
            baseline.is_ok(),
            "ignored-sibling depth acceptance must match the baseline gate"
        );

        let row_text = "[".repeat(126) + &"]".repeat(126);
        let deep_row = format!(r#"{{"num_rows_total":1,"rows":[{{"row":{row_text}}}]}}"#);
        let standalone = serde_json::from_str::<Value>(&row_text);
        let baseline = serde_json::from_slice::<Value>(deep_row.as_bytes());
        assert!(
            standalone.is_ok() && baseline.is_err(),
            "the row fits the depth budget alone but not inside its envelope"
        );
        assert_eq!(
            rows_page_result(&deep_row).is_ok(),
            baseline.is_ok(),
            "envelope-relative row depth must match the baseline gate"
        );

        // Duplicate envelope members keep their LAST occurrence, matching the
        // baseline `Value` map; the capture must not hard-reject them. The
        // totals differ observably: under first-wins the selected total (2)
        // would page a second time and return two rows, so one row proves
        // last-wins.
        let page = concat!(
            r#"{"num_rows_total":2,"num_rows_total":1,"#,
            r#""rows":[{"row":{"text":"stale"}}],"#,
            r#""rows":[{"row":{"text":"a"},"row":{"text":"b"}}]}"#
        );
        let rows = rows_page_result(page).unwrap();
        assert_eq!(
            rows.len(),
            1,
            "the selected last num_rows_total ends paging after one page"
        );
        assert_eq!(rows[0].wire.as_deref().unwrap(), br#"{"text":"b"}"#);
        assert_eq!(rows[0].value.get("text").unwrap(), "b");
    }

    /// Pin the depth boundary the wire-only Viewer route shifts.
    ///
    /// `check_recursion` decrements `remaining_depth` before it tests for zero
    /// (serde_json 1.0.151 `de.rs:1372-1378`), so the 128-level budget accepts
    /// at most 127 nested containers. The page envelope
    /// (`{"rows":[{"row":…}]}`) spends three of them before the row, capping a
    /// row at 124; a standalone decode starts the budget fresh and accepts 127.
    /// The wire-only Viewer route hands the row to the consumer standalone, so
    /// the 125–127 band is newly accepted there and 128 or more is still
    /// refused. Both sides of that boundary are pinned here.
    #[test]
    fn served_row_depth_budget_is_127_standalone_and_124_under_the_envelope() {
        // `containers` total: the row object plus `containers - 1` nested arrays.
        fn row(containers: usize) -> String {
            assert!(containers >= 2);
            format!(
                r#"{{"nested":{}}}"#,
                "[".repeat(containers - 1) + &"]".repeat(containers - 1)
            )
        }

        for accepted in [2, 124] {
            assert!(
                super::parse_served_row(&row(accepted)).is_ok(),
                "the envelope must accept a row nested {accepted} containers deep"
            );
        }
        println!("page envelope: accepted a row nested 124 containers deep");
        assert!(
            super::parse_served_row(&row(125)).is_err(),
            "the envelope must refuse a row nested 125 containers deep"
        );
        println!("page envelope: refused a row nested 125 containers deep");

        for accepted in [2, 127] {
            assert!(
                serde_json::from_str::<serde_json::Value>(&row(accepted)).is_ok(),
                "a standalone decode must accept a row nested {accepted} containers deep"
            );
        }
        println!("standalone: accepted a row nested 127 containers deep");
        for refused in [128, 129] {
            assert!(
                serde_json::from_str::<serde_json::Value>(&row(refused)).is_err(),
                "a standalone decode must refuse a row nested {refused} containers deep"
            );
        }
        println!("standalone: refused a row nested 128 containers deep");
    }

    /// Drive a 125-deep row through the fused Viewer route.
    ///
    /// The fused page gate captures `row` as a `Box<RawValue>`, so it is
    /// lexical and accepts the row; the envelope-relative depth check lives in
    /// [`super::parse_served_row`], which `Skip` bypasses. `Skip` must therefore
    /// acquire the row, and `Build` must refuse it. Keeping `Skip` while
    /// re-inserting a `parse_served_row` call would fail here, which the
    /// primitive-level assertions above cannot catch.
    #[test]
    fn viewer_wire_only_acquires_a_row_the_envelope_budget_would_refuse() {
        // 125 containers: the row object plus 124 nested arrays, one deeper
        // than the envelope-relative 124 cap.
        let deep = "[".repeat(124) + &"]".repeat(124);
        let body = format!(r#"{{"num_rows_total":1,"rows":[{{"row":{{"nested":{deep}}}}}]}}"#);

        let load = |value_decode| {
            let mut config = LoadConfig::new(DatasetSource::HuggingFace {
                dataset: "org/ds".into(),
                config: "default".into(),
                split: "train".into(),
                max_rows: None,
                revision: None,
            });
            config.fetcher = std::sync::Arc::new(StaticFetcher {
                body: Bytes::from(body.clone()),
            });
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(super::load_datasets_server_rows_with(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                None,
                super::RowsPagePolicy {
                    decode: super::RowsPageDecode::Fused,
                    retention: super::WireRetention::Retain,
                    value_decode,
                },
                None,
            ))
        };

        let skipped = load(super::RowValueDecode::Skip).unwrap();
        assert_eq!(skipped.len(), 1, "the wire-only walk must acquire the row");
        assert_eq!(
            skipped[0].value,
            Value::Null,
            "the wire-only walk must not build a Value tree"
        );
        assert!(
            skipped[0].wire.is_some(),
            "the wire-only walk must retain the authored row bytes"
        );

        assert!(
            load(super::RowValueDecode::Build).is_err(),
            "the envelope budget must refuse a 125-deep row on the Build path"
        );
    }

    #[test]
    fn datasets_server_rows_accept_served_null_row_with_exact_wire() {
        // A served `"row": null` is a present null row, not a missing member:
        // the baseline whole-page `Value` decode accepted it as `Value::Null`
        // (re-encoding to the same `null` wire), so the raw capture keeps the
        // null literal's exact authored text as wire.
        let rows = rows_page_result(r#"{"num_rows_total":1,"rows":[{"row":null}]}"#).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].value, Value::Null);
        assert_eq!(rows[0].wire.as_deref().unwrap(), b"null");

        // A duplicated `row` whose LAST occurrence is null is the same served
        // null row (last-wins, matching the acceptance gate's map).
        let rows =
            rows_page_result(r#"{"num_rows_total":1,"rows":[{"row":{"text":"a"},"row":null}]}"#)
                .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].value, Value::Null);
        assert_eq!(rows[0].wire.as_deref().unwrap(), b"null");

        // An ABSENT `row` member is still the per-field error.
        let result = rows_page_result(r#"{"num_rows_total":1,"rows":[{"idx":0}]}"#);
        assert!(
            result.is_err(),
            "an entry without a `row` member must be rejected"
        );
    }

    #[test]
    fn datasets_server_rows_type_check_only_selected_members() {
        // Overwritten earlier members are never typed: the whole-page gate
        // validates them (numeric/depth) and the baseline `Value` map selects
        // only the last occurrence. An earlier non-numeric `num_rows_total`,
        // an earlier non-array `rows`, and an earlier array holding a
        // non-object entry must not fail the load; the selected rows keep
        // their exact served wire, wide-hash and null texts included.
        let page = format!(
            r#"{{"num_rows_total":"junk","num_rows_total":2,"rows":false,"rows":[false],"rows":[{{"row":{{"hash_ids":[{WIDE_HASH_TEXT}]}}}},{{"row":null}}]}}"#
        );
        let rows = rows_page_result(&page).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0].wire.as_deref().unwrap(),
            format!("{{\"hash_ids\":[{WIDE_HASH_TEXT}]}}").as_bytes()
        );
        assert_wire_exact_and_value_rounded(&rows[0]);
        assert_eq!(rows[1].value, Value::Null);
        assert_eq!(rows[1].wire.as_deref().unwrap(), b"null");

        // A SELECTED last member with the wrong shape keeps the baseline
        // per-field refusals: non-array or null `rows` is the missing-array
        // error; a non-u64 `num_rows_total` is the missing-total error; a
        // non-object entry in the selected array has no `row` member.
        let result =
            rows_page_result(r#"{"num_rows_total":1,"rows":[{"row":{"text":"ok"}}],"rows":false}"#);
        assert!(
            result.is_err(),
            "a selected non-array rows member must be rejected"
        );
        let result = rows_page_result(r#"{"num_rows_total":1,"rows":null}"#);
        assert!(
            result.is_err(),
            "a selected null rows member must be rejected"
        );
        let result = rows_page_result(
            r#"{"num_rows_total":1,"num_rows_total":"junk","rows":[{"row":{"text":"ok"}}]}"#,
        );
        assert!(
            result.is_err(),
            "a selected non-u64 num_rows_total must be rejected"
        );
        let result = rows_page_result(r#"{"num_rows_total":1,"rows":[false]}"#);
        assert!(
            result.is_err(),
            "a non-object selected entry must be rejected"
        );
    }

    #[test]
    fn datasets_server_rows_fused_walk_validates_every_discarded_field() {
        // A discarded `row` (overwritten by a later duplicate) is still
        // validated: the three-pass gate rejected a numeric overflow anywhere
        // in the page, and the fused walk must not lose that.
        assert!(
            rows_page_result(r#"{"num_rows_total":1,"rows":[{"row":1e999,"row":{"text":"ok"}}]}"#)
                .is_err(),
            "an overwritten row must still be validated"
        );
        // Same for a lone surrogate in an overwritten `rows` member.
        assert!(
            rows_page_result(
                r#"{"num_rows_total":1,"rows":[{"row":{"text":"\uD800"}}],"rows":[{"row":{"text":"ok"}}]}"#
            )
            .is_err(),
            "an overwritten rows member must still be validated"
        );
        // A selected row is validated by the same parser.
        assert!(rows_page_result(r#"{"num_rows_total":1,"rows":[{"row":1e999}]}"#).is_err());
        assert!(
            rows_page_result(r#"{"num_rows_total":1,"rows":[{"row":{"text":"\uD800"}}]}"#).is_err()
        );
        // An unknown ENTRY member keeps the gate's validation: the value is
        // range-checked even though the key is skipped lexically.
        assert!(
            rows_page_result(r#"{"num_rows_total":1,"rows":[{"idx":1e999,"row":{"text":"ok"}}]}"#)
                .is_err()
        );
        // Invalid UTF-8 in a row is rejected.
        let mut invalid = br#"{"num_rows_total":1,"rows":[{"row":{"text":""#.to_vec();
        invalid.push(0xff);
        invalid.extend_from_slice(br#""}}]}"#);
        assert!(rows_page_bytes_result(&invalid).is_err());

        // Envelope-relative depth. The row fits serde_json's standalone budget
        // at every depth here, but the page decoder spends three levels before
        // it reaches the row, so 124 is the last accepted depth. The helper
        // also pins the fused walk against the three-pass walk at each depth.
        for depth in [123_usize, 124, 125, 126] {
            let row_text = "[".repeat(depth) + &"]".repeat(depth);
            let page = format!(r#"{{"num_rows_total":1,"rows":[{{"row":{row_text}}}]}}"#);
            assert!(
                serde_json::from_str::<Value>(&row_text).is_ok(),
                "depth {depth} must fit the standalone budget"
            );
            let baseline = serde_json::from_slice::<Value>(page.as_bytes());
            let actual = rows_page_result(&page);
            assert_eq!(actual.is_ok(), baseline.is_ok(), "depth {depth}");
            assert_eq!(actual.is_ok(), depth <= 124, "depth {depth} boundary");
        }
    }

    /// The fused walk must accept exactly what the three-pass gate accepted.
    ///
    /// [`EnvelopeGate`] is the immutable baseline: it is the visitor the
    /// three-pass walk ran over the whole page and it is still in the tree, so
    /// it can be compared against directly instead of restating its rules. A
    /// raw-value sentinel is where a stricter skip diverges — the gate skips
    /// keys lexically, so a sentinel object in a member the loader does not
    /// read was accepted with any payload, while `Value` (and therefore
    /// `ValidatedSkip`) requires a string payload.
    #[test]
    fn datasets_server_rows_keep_the_gate_acceptance_for_unread_members() {
        let bodies = [
            // An unselected page member.
            r#"{"num_rows_total":1,"rows":[{"row":null}],"metadata":{"$serde_json::private::RawValue":0}}"#,
            // An overwritten (discarded) `num_rows_total`.
            r#"{"num_rows_total":{"$serde_json::private::RawValue":0},"num_rows_total":1,"rows":[{"row":null}]}"#,
            // An overwritten (discarded) `partial`.
            r#"{"num_rows_total":1,"partial":{"$serde_json::private::RawValue":0},"partial":false,"rows":[{"row":null}]}"#,
            // An overwritten (discarded) `row` inside a selected entry.
            r#"{"num_rows_total":1,"rows":[{"row":{"$serde_json::private::RawValue":0},"row":null}]}"#,
            // An unknown entry member.
            r#"{"num_rows_total":1,"rows":[{"idx":{"$serde_json::private::RawValue":0},"row":null}]}"#,
            // An overwritten (discarded) `rows` member.
            r#"{"num_rows_total":1,"rows":[{"row":{"$serde_json::private::RawValue":0}}],"rows":[{"row":null}]}"#,
        ];
        for body in bodies {
            assert!(
                serde_json::from_str::<EnvelopeGate>(body).is_ok(),
                "the baseline gate accepted {body}"
            );
            assert!(
                rows_page_bytes_result(body.as_bytes()).is_ok(),
                "the page loader must keep the gate's acceptance for {body}"
            );
        }
    }

    /// A page that claims a huge `num_rows_total` must not size an allocation.
    ///
    /// `num_rows_total` is the Viewer's own claim, so a loader that reserved
    /// `min(cap, total)` up front would ask for `usize::MAX` rows before the
    /// first row arrived and abort. The output grows by what each page actually
    /// contributes instead.
    #[test]
    fn datasets_server_rows_do_not_reserve_the_viewers_claimed_total() {
        struct ClaimThenEmptyFetcher {
            calls: std::sync::atomic::AtomicUsize,
        }

        impl ClaimThenEmptyFetcher {
            fn page(&self) -> Bytes {
                if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    Bytes::from_static(
                        br#"{"num_rows_total":18446744073709551615,"rows":[{"row":{"text":"a"}}]}"#,
                    )
                } else {
                    Bytes::from_static(br#"{"num_rows_total":18446744073709551615,"rows":[]}"#)
                }
            }
        }

        #[async_trait::async_trait]
        impl crate::dataset::DatasetFetcher for ClaimThenEmptyFetcher {
            async fn fetch(
                &self,
                _url: &str,
                _cache_key: &str,
                _bearer_token: Option<&str>,
            ) -> crate::dataset::Result<Bytes> {
                Ok(self.page())
            }

            async fn fetch_uncached(
                &self,
                _url: &str,
                _bearer_token: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> crate::dataset::Result<Bytes> {
                Ok(self.page())
            }
        }

        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = std::sync::Arc::new(ClaimThenEmptyFetcher {
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let error = runtime
            .block_on(load_datasets_server_rows_with(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                Some(usize::MAX),
                RowsPagePolicy {
                    decode: RowsPageDecode::Fused,
                    retention: WireRetention::Retain,
                    value_decode: RowValueDecode::Build,
                },
                None,
            ))
            .expect_err("a huge claimed total must not allocate or make an empty page terminal");
        assert!(error.to_string().contains("empty page"), "{error}");
    }

    #[test]
    fn remote_jsonl_lines_keep_exact_wire_and_containers_stay_containers() {
        let authored = format!("{{\"hash_ids\":[{WIDE_HASH_TEXT}]}}");
        // A single-line `.jsonl` body is one row with exact wire: the
        // whole-document path accepts it as a single document and keeps the
        // same exact text.
        let rows = rows_from_remote_bytes(
            Bytes::from(format!("{authored}\n")),
            "https://example.invalid/traces.jsonl",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wire.as_deref().unwrap(), authored.as_bytes());
        assert_wire_exact_and_value_rounded(&rows[0]);

        // A `[`-led body is a JSON container, not JSONL: it still splits into
        // per-element rows, and each row keeps its exact authored text as
        // wire, wide hash digits included.
        let container = rows_from_remote_bytes(
            Bytes::from(format!("[{authored}]")),
            "https://example.invalid/traces.jsonl",
            None,
            None,
        )
        .unwrap();
        assert_eq!(container.len(), 1);
        assert_eq!(container[0].wire.as_deref().unwrap(), authored.as_bytes());
        assert_wire_exact_and_value_rounded(&container[0]);

        // A single-object body (no `data` array) is one row whose wire is the
        // exact authored document.
        let single = rows_from_remote_bytes(
            Bytes::from(format!("{{ \"hash_ids\": [{WIDE_HASH_TEXT}] }}")),
            "https://example.invalid/traces.json",
            None,
            None,
        )
        .unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(
            single[0].wire.as_deref().unwrap(),
            format!("{{ \"hash_ids\": [{WIDE_HASH_TEXT}] }}").as_bytes()
        );
        assert_wire_exact_and_value_rounded(&single[0]);
    }

    #[test]
    fn remote_jsonl_pretty_printed_object_keeps_whole_document_row() {
        // A `.jsonl` URL serving one pretty-printed JSON document (no `data`
        // array) is one row whose wire is the exact authored document — the
        // baseline whole-document acceptance. Its first line `{` is not valid
        // JSON, so a per-line-only read would reject the body.
        let authored = format!("{{\n  \"hash_ids\": [{WIDE_HASH_TEXT}]\n}}");
        let rows = rows_from_remote_bytes(
            Bytes::from(authored.clone()),
            "https://example.invalid/traces.jsonl",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wire.as_deref().unwrap(), authored.as_bytes());
        assert_wire_exact_and_value_rounded(&rows[0]);

        // Genuine multi-line JSONL still reads per line, each row keeping its
        // exact authored line bytes (trimmed like the shared JSONL loader).
        let first = format!("{{\"hash_ids\":[{WIDE_HASH_TEXT}]}}");
        let second = r#"{"text":"world"}"#;
        let rows = rows_from_remote_bytes(
            Bytes::from(format!("{first}\n{second}\n")),
            "https://example.invalid/traces.jsonl",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].wire.as_deref().unwrap(), first.as_bytes());
        assert_eq!(rows[1].wire.as_deref().unwrap(), second.as_bytes());
        assert_wire_exact_and_value_rounded(&rows[0]);
    }

    #[test]
    fn remote_jsonl_data_wrapper_keeps_whole_object_container_semantics() {
        // A `{"data": [...]}` whole-document body mislabeled as JSONL unwraps
        // into per-element rows, not one outer row, and each row's wire is its
        // exact authored text inside the container (interior spacing kept).
        let rows = rows_from_remote_bytes(
            Bytes::from(r#"{"data":[{"text":"hello"}, {"text":"world"}]}"#),
            "https://example.invalid/traces.jsonl",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].value.get("text").unwrap(), "hello");
        assert_eq!(rows[0].wire.as_deref().unwrap(), br#"{"text":"hello"}"#);
        assert_eq!(rows[1].value.get("text").unwrap(), "world");
        assert_eq!(rows[1].wire.as_deref().unwrap(), br#"{"text":"world"}"#);
    }

    #[test]
    fn remote_container_duplicate_data_keys_keep_last_selection_with_exact_wire() {
        // A duplicated `data` member selects the LAST occurrence, matching the
        // prior whole-body `Value` decode; the chosen rows keep their exact
        // authored text. 2^64 and 2^64+1 share one f64, so the decoded value
        // conflates them and only the wire tells them apart.
        let wide_a = "18446744073709551616";
        let wide_b = "18446744073709551617";
        let body = format!(
            r#"{{"data":[{{"text":"first"}}],"data":[{{"hash_ids":[{wide_a},{wide_b}]}}]}}"#
        );
        let rows = rows_from_remote_bytes(
            Bytes::from(body),
            "https://example.invalid/t.json",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        let wire = rows[0].wire.as_deref().unwrap();
        assert_eq!(
            wire,
            format!(r#"{{"hash_ids":[{wide_a},{wide_b}]}}"#).as_bytes()
        );
        let ids = rows[0].value["hash_ids"].as_array().unwrap();
        assert_eq!(
            ids[0], ids[1],
            "both adjacent ids round to the same f64 in the decoded value"
        );

        // Earlier array, later non-array: the whole object stays one row with
        // the exact authored document as wire.
        let body = r#"{"data":[{"text":"rows"}],"data":{"text":"object"}}"#;
        let rows = rows_from_remote_bytes(
            Bytes::from(body),
            "https://example.invalid/t.json",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wire.as_deref().unwrap(), body.as_bytes());
        assert!(rows[0].value.get("data").is_some());

        // Earlier non-array, later array: rows come from the later array.
        let body = r#"{"data":{"text":"object"},"data":[{"text":"rows"}]}"#;
        let rows = rows_from_remote_bytes(
            Bytes::from(body),
            "https://example.invalid/t.json",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wire.as_deref().unwrap(), br#"{"text":"rows"}"#);
    }

    #[test]
    fn remote_container_invalid_envelopes_follow_the_baseline_gate() {
        // The whole-body `Value` decode remains the acceptance authority: a
        // body it rejects must fall through to the per-line JSONL path (which
        // rejects the single-line document), never reach raw row capture.
        // `1e999` overflows f64 and fails that gate.
        let rows = rows_from_remote_bytes(
            Bytes::from(r#"{"data":[{"text":"ok"}],"meta":1e999}"#),
            "https://example.invalid/t.json",
            None,
            None,
        );
        assert!(rows.is_err(), "an out-of-range sibling must be rejected");

        // An overwritten earlier `data` member is validated too: the gate
        // rejects the body even though the surviving member is a valid array.
        let rows = rows_from_remote_bytes(
            Bytes::from(r#"{"data":[1e999],"data":[{"text":"ok"}]}"#),
            "https://example.invalid/t.json",
            None,
            None,
        );
        assert!(
            rows.is_err(),
            "an out-of-range overwritten member must be rejected"
        );

        // Depth parity: the container path accepts exactly when the
        // whole-body `Value` parse accepts. This build unifies
        // `unbounded_depth`, but `Deserializer::new` keeps the default
        // 128-level budget unless `disable_recursion_limit` is called
        // (serde_json 1.0.151 de.rs:57-68,1356-1384); the parity property is
        // the control, the level arithmetic its sanity pin.
        let deep = format!(
            r#"{{"meta":{},"data":[{{"text":"ok"}}]}}"#,
            "[".repeat(512) + &"]".repeat(512)
        );
        let baseline = serde_json::from_slice::<Value>(deep.as_bytes());
        let rows = rows_from_remote_bytes(
            Bytes::from(deep),
            "https://example.invalid/t.json",
            None,
            None,
        );
        assert_eq!(
            rows.is_ok(),
            baseline.is_ok(),
            "depth acceptance must match the baseline gate"
        );
    }

    #[test]
    fn remote_container_raw_value_token_shape_mismatch_is_refused() {
        // With the unified `raw_value` feature, a FIRST object key equal to
        // serde_json's reserved token makes the gate's `Value` decode that
        // member's string payload as the value (serde_json 1.0.151
        // value/de.rs:121-147, raw.rs:342), so the gate's container shape can
        // differ from the raw text. Each crafted body below passes the gate;
        // the raw capture must refuse — fail closed, never panic, never
        // re-encode rows that have no authored per-row text.
        //
        // (a) The gate sees an array; the raw text is an object.
        let body = r#"{"$serde_json::private::RawValue":"[{\"text\":\"a\"}]"}"#;
        let rows = rows_from_remote_bytes(
            Bytes::from(body),
            "https://example.invalid/t.json",
            None,
            None,
        );
        assert!(
            rows.is_err(),
            "a gate/raw shape mismatch must be refused, not panicked on"
        );

        // (b) The gate sees a `data` wrapper; the raw text has no `data`
        // member for the last-wins capture to select.
        let body = r#"{"$serde_json::private::RawValue":"{\"data\":[{\"text\":\"a\"}]}"}"#;
        let rows = rows_from_remote_bytes(
            Bytes::from(body),
            "https://example.invalid/t.json",
            None,
            None,
        );
        assert!(
            rows.is_err(),
            "a token-wrapped wrapper must be refused, not panicked on"
        );

        // (c) The gate sees an array `data`; the raw `data` text is an
        // object.
        let body = r#"{"data":{"$serde_json::private::RawValue":"[{\"text\":\"a\"}]"}}"#;
        let rows = rows_from_remote_bytes(
            Bytes::from(body),
            "https://example.invalid/t.json",
            None,
            None,
        );
        assert!(
            rows.is_err(),
            "a token-wrapped data member must be refused, not panicked on"
        );
    }

    /// A fetcher that replays a scripted sequence of page outcomes and counts
    /// calls, so the quiet-wait policy is pinned by attempt count rather than
    /// by timing.
    struct ScriptedFetcher {
        outcomes: std::sync::Mutex<std::collections::VecDeque<Result<Bytes>>>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl ScriptedFetcher {
        fn new(outcomes: Vec<Result<Bytes>>) -> Self {
            Self {
                outcomes: std::sync::Mutex::new(outcomes.into()),
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for ScriptedFetcher {
        async fn fetch(
            &self,
            _url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.outcomes
                .lock()
                .expect("scripted outcomes lock")
                .pop_front()
                .unwrap_or_else(|| {
                    Err(DatasetError::Validation(
                        "scripted fetcher exhausted".to_owned(),
                    ))
                })
        }

        async fn fetch_uncached(
            &self,
            _url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            self.fetch(_url, "", _bearer_token).await
        }
    }

    fn scripted_config(
        outcomes: Vec<Result<Bytes>>,
    ) -> (LoadConfig, std::sync::Arc<ScriptedFetcher>) {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        let fetcher = std::sync::Arc::new(ScriptedFetcher::new(outcomes));
        config.fetcher = fetcher.clone();
        (config, fetcher)
    }

    fn throttled() -> Result<Bytes> {
        Err(DatasetError::HttpStatus {
            status: 429,
            message: "Too Many Requests".to_owned(),
            error_code: None,
            error_type: "HttpError".to_owned(),
            public_message: None,
        })
    }

    fn run_page(config: &LoadConfig) -> Result<Bytes> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let outcome = runtime.block_on(fetch_viewer_page_outcome_with_quiet_wait(
            config,
            "https://example.invalid/rows",
            Some("hf-rows:test"),
            std::time::Duration::ZERO,
        ))?;
        outcome
            .bytes
            .ok_or_else(|| DatasetError::Validation("the scripted page had no body".to_owned()))
    }

    #[test]
    fn a_throttled_page_is_retried_exactly_once_after_the_quiet_wait() {
        let (config, fetcher) = scripted_config(vec![throttled(), Ok(Bytes::from_static(b"ok"))]);
        let body = run_page(&config).expect("the retry serves the page");
        assert_eq!(body.as_ref(), b"ok".as_slice());
        assert_eq!(fetcher.calls(), 2, "one failed attempt plus one retry");
    }

    #[test]
    fn a_page_still_throttled_after_the_quiet_wait_is_surfaced() {
        let (config, fetcher) = scripted_config(vec![
            throttled(),
            throttled(),
            Ok(Bytes::from_static(b"unused")),
        ]);
        let error = run_page(&config).expect_err("a second 429 is the verdict");
        assert!(matches!(
            error,
            DatasetError::HttpStatus { status: 429, .. }
        ));
        assert_eq!(fetcher.calls(), 2, "the retry is not repeated");
    }

    #[test]
    fn a_definite_answer_is_not_waited_on_or_retried() {
        let (config, fetcher) = scripted_config(vec![Err(DatasetError::HttpStatus {
            status: 404,
            message: "Not Found".to_owned(),
            error_code: None,
            error_type: "HttpError".to_owned(),
            public_message: None,
        })]);
        let error = run_page(&config).expect_err("a 404 is a definite answer");
        assert!(matches!(
            error,
            DatasetError::HttpStatus { status: 404, .. }
        ));
        assert_eq!(fetcher.calls(), 1, "no wait and no retry for a 404");
    }

    #[test]
    fn a_server_error_is_not_treated_as_the_throttle() {
        let (config, fetcher) = scripted_config(vec![Err(DatasetError::HttpStatus {
            status: 503,
            message: "Service Unavailable".to_owned(),
            error_code: None,
            error_type: "HttpError".to_owned(),
            public_message: None,
        })]);
        let error = run_page(&config).expect_err("a 5xx is surfaced as before");
        assert!(matches!(
            error,
            DatasetError::HttpStatus { status: 503, .. }
        ));
        assert_eq!(fetcher.calls(), 1, "only 429 earns the quiet wait");
    }

    /// The quiet wait must exceed the earliest observed recovery.
    ///
    /// Three trials on a single egress address all still probed `429` 45 s
    /// after the burst ended and all first answered `200` 105 s after it, with
    /// nothing probed in between. 105 s is therefore the shortest wait observed
    /// to recover; a wait at or below it (including 45 s) is not
    /// established to clear the block, and a throttled page whose one retry is
    /// still throttled fails the load. That the loaders actually wait this long
    /// is pinned separately by the throttled-load tests, which measure the wait
    /// on a paused clock.
    #[test]
    fn the_viewer_quiet_wait_keeps_margin_over_the_measured_recovery_window() {
        assert!(
            super::VIEWER_THROTTLE_QUIET_WAIT > std::time::Duration::from_secs(105),
            "recovery was first observed 105 s after the burst; the wait must exceed it, \
             got {:?}",
            super::VIEWER_THROTTLE_QUIET_WAIT
        );
    }

    /// A fetcher that serves a revision's metadata and its JSONL shards, and
    /// records which shards it was asked for.
    struct RevisionShardFetcher {
        metadata: Bytes,
        shards: Vec<(String, Bytes)>,
        fail: Vec<String>,
        fetched: std::sync::Mutex<Vec<String>>,
        fetch_tasks: std::sync::Mutex<Vec<Option<tokio::task::Id>>>,
        delay_first_failure: std::sync::atomic::AtomicBool,
        panic_on_fetch: std::sync::atomic::AtomicBool,
        failures: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for RevisionShardFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            if url.contains("/api/datasets/") {
                return Ok(self.metadata.clone());
            }
            for (path, body) in &self.shards {
                if url.ends_with(path.as_str()) {
                    self.fetched.lock().unwrap().push(path.clone());
                    self.fetch_tasks.lock().unwrap().push(tokio::task::try_id());
                    if self
                        .panic_on_fetch
                        .load(std::sync::atomic::Ordering::SeqCst)
                    {
                        panic!("private panic payload");
                    }
                    if self.fail.contains(path) {
                        if self
                            .delay_first_failure
                            .load(std::sync::atomic::Ordering::SeqCst)
                            && path == &self.shards[0].0
                        {
                            let mut later_failed = false;
                            for _ in 0..10_000 {
                                if !self.failures.lock().unwrap().is_empty() {
                                    later_failed = true;
                                    break;
                                }
                                tokio::task::yield_now().await;
                            }
                            assert!(later_failed, "a later shard must fail before shard zero");
                        }
                        self.failures.lock().unwrap().push(path.clone());
                        return Err(crate::dataset::DatasetError::Validation(format!(
                            "shard {path} failed"
                        )));
                    }
                    return Ok(body.clone());
                }
            }
            Err(crate::dataset::DatasetError::Validation(format!(
                "unexpected url {url}"
            )))
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            self.fetch(url, url, bearer_token).await
        }
    }

    const REVISION_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    /// A revision-pinned source over three JSONL shards of two rows each.
    fn revision_source(
        max_rows: Option<usize>,
    ) -> (LoadConfig, std::sync::Arc<RevisionShardFetcher>) {
        let mut siblings = Vec::new();
        let mut bodies = Vec::new();
        for index in 0..3 {
            let path = format!("data/train-{index:05}-of-00003.jsonl");
            let body = format!(
                "{{\"id\":{},\"text\":\"row {}\"}}\n{{\"id\":{},\"text\":\"row {}\"}}\n",
                index * 2,
                index * 2,
                index * 2 + 1,
                index * 2 + 1
            );
            siblings.push(serde_json::json!({ "rfilename": path }));
            bodies.push((path, Bytes::from(body)));
        }
        revision_source_with_shards(max_rows, bodies, Vec::new())
    }

    /// [`revision_source`] over an explicit shard set, optionally failing
    /// named shards.
    fn revision_source_with_shards(
        max_rows: Option<usize>,
        shards: Vec<(String, Bytes)>,
        fail: Vec<String>,
    ) -> (LoadConfig, std::sync::Arc<RevisionShardFetcher>) {
        let siblings = shards
            .iter()
            .map(|(path, _)| serde_json::json!({ "rfilename": path }))
            .collect::<Vec<_>>();
        let metadata = Bytes::from(
            serde_json::json!({ "sha": REVISION_COMMIT, "siblings": siblings }).to_string(),
        );
        let fetcher = std::sync::Arc::new(RevisionShardFetcher {
            metadata,
            shards,
            fail,
            fetched: std::sync::Mutex::new(Vec::new()),
            fetch_tasks: std::sync::Mutex::new(Vec::new()),
            delay_first_failure: std::sync::atomic::AtomicBool::new(false),
            panic_on_fetch: std::sync::atomic::AtomicBool::new(false),
            failures: std::sync::Mutex::new(Vec::new()),
        });
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows,
            revision: Some("rev".into()),
        });
        config.fetcher = fetcher.clone();
        (config, fetcher)
    }

    /// The capped revision read returns exactly the uncapped read's prefix.
    ///
    /// This is the invariant that lets a prefix loader's `max_rows` bound the
    /// source read: the registry truncates the loader's output to `max_rows`
    /// before the composer runs, so stopping the read at `max_rows` rows keeps
    /// the rows that truncation would keep — same values, same origins, same
    /// authored wire — and only skips the shards whose rows would be discarded.
    #[test]
    fn revision_read_cap_is_a_prefix_of_the_uncapped_read() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let (capped_config, capped_fetcher) = revision_source(Some(3));
        let capped = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &capped_config,
                "org/ds",
                "default",
                "train",
                Some(3),
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .unwrap();

        let (full_config, full_fetcher) = revision_source(None);
        let full = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &full_config,
                "org/ds",
                "default",
                "train",
                None,
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .unwrap();

        assert_eq!(capped.len(), 3, "the cap is honoured exactly");
        assert_eq!(full.len(), 6, "the uncapped read sees every shard");
        for (capped_row, full_row) in capped.iter().zip(full.iter()) {
            assert_eq!(capped_row.value, full_row.value, "row value");
            assert_eq!(capped_row.origin, full_row.origin, "row origin");
            assert_eq!(capped_row.wire, full_row.wire, "authored wire");
        }
        assert_eq!(
            capped_fetcher.fetched.lock().unwrap().as_slice(),
            [
                "data/train-00000-of-00003.jsonl",
                "data/train-00001-of-00003.jsonl"
            ],
            "the capped read downloads exactly the shards it reads, in order"
        );
        let mut full_fetched = full_fetcher.fetched.lock().unwrap().clone();
        full_fetched.sort();
        assert_eq!(
            full_fetched,
            [
                "data/train-00000-of-00003.jsonl",
                "data/train-00001-of-00003.jsonl",
                "data/train-00002-of-00003.jsonl"
            ],
            "the uncapped read downloads every shard"
        );
    }

    /// The uncapped fan-out is byte-identical to the serial read.
    ///
    /// A cap equal to the fixture's total row count keeps the serial loop and
    /// still reads every shard, so it is the serial reference the fan-out must
    /// reproduce: same values, same origins, same authored wire, same order.
    #[test]
    fn uncapped_fan_out_is_byte_identical_to_the_serial_read() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let (serial_config, _) = revision_source(Some(6));
        let serial = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &serial_config,
                "org/ds",
                "default",
                "train",
                Some(6),
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .unwrap();

        let (fan_out_config, _) = revision_source(None);
        let fan_out = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &fan_out_config,
                "org/ds",
                "default",
                "train",
                None,
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .unwrap();

        assert_eq!(serial.len(), 6, "the serial reference reads every shard");
        assert_eq!(fan_out.len(), serial.len(), "same row count");
        for (index, (serial_row, fan_out_row)) in serial.iter().zip(fan_out.iter()).enumerate() {
            assert_eq!(fan_out_row.value, serial_row.value, "row {index} value");
            assert_eq!(fan_out_row.origin, serial_row.origin, "row {index} origin");
            assert_eq!(fan_out_row.wire, serial_row.wire, "row {index} wire");
        }
    }

    /// Raw-document acquisition must preserve wire without rebuilding row trees
    /// on the uncapped multi-shard path, just as on the serial prefix path.
    #[test]
    fn uncapped_revision_raw_documents_skip_values_and_preserve_wire() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (config, fetcher) = revision_source(None);
        let raw = runtime
            .block_on(super::load_hugging_face_raw_document_rows(&config))
            .unwrap();
        let (serial_config, _) = revision_source(Some(6));
        let serial = runtime
            .block_on(super::load_raw_rows(&serial_config))
            .unwrap();
        assert_eq!(raw.len(), 6);
        assert_eq!(fetcher.fetched.lock().unwrap().len(), 3);
        for (raw, serial) in raw.iter().zip(&serial) {
            assert_eq!(raw.value, Value::Null);
            assert_eq!(raw.origin, serial.origin);
            assert_eq!(raw.wire, serial.wire);
            assert!(raw.wire.is_some());
        }
    }

    /// The uncapped shard fan-out preserves the serial read's row order and
    /// every per-shard row index.
    ///
    /// `files` is sorted, so the shards are consumed in that order even though
    /// they are read concurrently; each shard restarts its row index at zero,
    /// exactly as the serial loop's per-shard reader does.
    #[test]
    fn uncapped_revision_read_preserves_shard_order_and_per_shard_indices() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let (config, _fetcher) = revision_source(None);
        let rows = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .unwrap();

        assert_eq!(rows.len(), 6, "every shard contributes its rows");
        let ids = rows
            .iter()
            .map(|row| {
                row.value
                    .get("id")
                    .and_then(|value| value.as_u64())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(ids, [0, 1, 2, 3, 4, 5], "rows are in resolved shard order");
        // A line-delimited body read through the injected fetcher frames each
        // shard independently, so every shard restarts its line index at zero.
        let origins = rows
            .iter()
            .map(|row| match &row.origin {
                crate::dataset::loader::RowOrigin::Inline { index } => *index,
                other => panic!("expected an inline origin, got {other:?}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(
            origins,
            [0, 1, 0, 1, 0, 1],
            "per-shard row indices restart at zero and follow shard order"
        );
    }

    /// A single-shard uncapped read keeps the serial path and its exact rows.
    ///
    /// One shard has nothing to overlap, so the fan-out is skipped entirely;
    /// the read must still produce the serial reader's rows and fetch once.
    #[test]
    fn single_shard_uncapped_revision_read_keeps_the_serial_path() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let shard = "data/train-00000-of-00001.jsonl";
        let (config, fetcher) = revision_source_with_shards(
            None,
            vec![(
                shard.to_owned(),
                Bytes::from_static(b"{\"id\":0}\n{\"id\":1}\n"),
            )],
            Vec::new(),
        );
        let rows = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .unwrap();

        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].value, serde_json::json!({"id": 0}));
        assert_eq!(rows[1].value, serde_json::json!({"id": 1}));
        assert_eq!(
            fetcher.fetched.lock().unwrap().as_slice(),
            [shard],
            "the single shard is fetched exactly once"
        );
        assert_eq!(
            fetcher.fetch_tasks.lock().unwrap().as_slice(),
            [None],
            "a single shard must run in the caller future, not a spawned task"
        );
    }

    #[test]
    fn revision_shard_panic_is_an_internal_failure_with_shard_identity() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (config, fetcher) = revision_source(None);
        fetcher
            .panic_on_fetch
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let decoder: TypedRowDecoder =
            std::sync::Arc::new(|_, _| panic!("the fetch panic precedes typed decoding"));
        let error = runtime
            .block_on(super::load_public_rows_typed(&config, decoder))
            .unwrap_err();
        assert!(matches!(error, DatasetError::TaskFailed { .. }));
        let message = error.to_string();
        assert!(message.contains(&format!(
            "hf://org/ds@{REVISION_COMMIT}/data/train-00000-of-00003.jsonl"
        )));
        assert!(message.contains("task panicked"));
        assert!(!message.contains("private panic payload"));
    }

    #[test]
    fn cancelled_shard_task_is_not_a_row_validation_error() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let task = tokio::spawn(std::future::pending::<()>());
            task.abort();
            let error = shard_task_error(
                "hf://org/ds@revision/shard.jsonl".into(),
                task.await.unwrap_err(),
            );
            assert!(matches!(
                error,
                DatasetError::TaskFailed {
                    reason: "task was cancelled",
                    ..
                }
            ));
            assert!(error.to_string().contains("shard.jsonl"));
        });
    }

    /// The serial revision-source read names the shard a failed task reached.
    ///
    /// `load_revision_jsonl_source` is the route a recorded-trace load takes, so a panic or
    /// cancellation there must be the same internal `TaskFailed` with a shard
    /// coordinate that the fan-out publishes, not a malformed-row `Validation`.
    #[test]
    fn revision_source_task_failure_names_the_shard_it_was_reading() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let task = tokio::spawn(std::future::pending::<()>());
            task.abort();
            let labels = [
                "hf://org/ds@rev/data/train-00000-of-00002.jsonl".to_owned(),
                "hf://org/ds@rev/data/train-00001-of-00002.jsonl".to_owned(),
            ];
            let error = revision_source_task_error(
                &labels,
                1,
                "hf://org/ds@rev".to_owned(),
                task.await.unwrap_err(),
            );
            assert!(matches!(
                error,
                DatasetError::TaskFailed {
                    reason: "task was cancelled",
                    ..
                }
            ));
            let message = error.to_string();
            assert!(message.contains("train-00001-of-00002.jsonl"), "{message}");
            assert!(
                !message.starts_with("invalid dataset:"),
                "a task failure is not a row-contract violation: {message}"
            );

            let task = tokio::spawn(std::future::pending::<()>());
            task.abort();
            let error = revision_source_task_error(
                &[],
                0,
                "hf://org/ds@rev".to_owned(),
                task.await.unwrap_err(),
            );
            assert!(matches!(error, DatasetError::TaskFailed { .. }));
            assert!(error.to_string().contains("hf://org/ds@rev"));
        });
    }

    /// The first failing shard in read order is the published error.
    ///
    /// Shards are consumed in resolved order, so a later shard's failure never
    /// replaces an earlier one's even though both are read concurrently.
    #[test]
    fn first_failing_shard_in_read_order_wins() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let (config, fetcher) = revision_source_with_shards(
            None,
            vec![
                (
                    "data/train-00000-of-00003.jsonl".to_owned(),
                    Bytes::from_static(b"{\"id\":0}\n"),
                ),
                (
                    "data/train-00001-of-00003.jsonl".to_owned(),
                    Bytes::from_static(b"{\"id\":1}\n"),
                ),
                (
                    "data/train-00002-of-00003.jsonl".to_owned(),
                    Bytes::from_static(b"{\"id\":2}\n"),
                ),
            ],
            vec![
                "data/train-00002-of-00003.jsonl".to_owned(),
                "data/train-00000-of-00003.jsonl".to_owned(),
            ],
        );
        fetcher
            .delay_first_failure
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let error = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .expect_err("the first failing shard surfaces");

        assert!(
            error
                .to_string()
                .contains("shard data/train-00000-of-00003.jsonl failed"),
            "the earliest shard in read order wins, got: {error}"
        );
        assert_eq!(
            fetcher.failures.lock().unwrap().as_slice(),
            [
                "data/train-00002-of-00003.jsonl",
                "data/train-00000-of-00003.jsonl"
            ],
            "completion order must be the opposite of error publication order"
        );
    }

    /// A fetcher whose first shard fails once the window is full and whose
    /// remaining shards park until released, recording how many ever finished.
    ///
    /// The parked downloads are what distinguishes cancellation from
    /// detachment: dropping a `JoinHandle` leaves a detached task running, so
    /// releasing it after the load fails would let it finish and record a
    /// completion.
    struct CancellationProbeFetcher {
        metadata: Bytes,
        shards: Vec<(String, Bytes)>,
        started: std::sync::Mutex<Vec<String>>,
        completed: std::sync::atomic::AtomicUsize,
        release: tokio::sync::watch::Sender<bool>,
        fail_first: bool,
    }

    impl CancellationProbeFetcher {
        fn new(shards: Vec<(String, Bytes)>, fail_first: bool) -> Self {
            let siblings = shards
                .iter()
                .map(|(path, _)| serde_json::json!({ "rfilename": path }))
                .collect::<Vec<_>>();
            let metadata = Bytes::from(
                serde_json::json!({ "sha": REVISION_COMMIT, "siblings": siblings }).to_string(),
            );
            Self {
                metadata,
                shards,
                started: std::sync::Mutex::new(Vec::new()),
                completed: std::sync::atomic::AtomicUsize::new(0),
                release: tokio::sync::watch::channel(false).0,
                fail_first,
            }
        }

        fn started(&self) -> Vec<String> {
            self.started.lock().unwrap().clone()
        }

        fn completed(&self) -> usize {
            self.completed.load(std::sync::atomic::Ordering::SeqCst)
        }

        /// Let every parked download resume. An aborted task is gone and never
        /// sees this; a detached one wakes and records a completion.
        ///
        /// `send_replace` updates the stored value even when no receiver exists
        /// yet, so a detached task that subscribes after this call still
        /// observes the release instead of parking forever — which would make
        /// the test pass against a leaking implementation.
        fn release(&self) {
            self.release.send_replace(true);
        }
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for CancellationProbeFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            if url.contains("/api/datasets/") {
                return Ok(self.metadata.clone());
            }
            let path = self
                .shards
                .iter()
                .find(|(path, _)| url.ends_with(path.as_str()))
                .map(|(path, _)| path.clone())
                .ok_or_else(|| DatasetError::Validation(format!("unexpected url {url}")))?;
            self.started.lock().unwrap().push(path.clone());
            if self.fail_first && path == self.shards[0].0 {
                // Fail only once the window is genuinely in flight, so the test
                // covers cancellation of running reads rather than of tasks
                // that never started. Yielding (rather than sleeping) lets the
                // other spawned reads run on the current-thread test runtime.
                // Bounded so a regression that stops spawning fails the test
                // instead of hanging it.
                let window = configured_hf_shard_read_concurrency()?.min(self.shards.len());
                let mut filled = false;
                for _ in 0..10_000 {
                    if self.started.lock().unwrap().len() >= window {
                        filled = true;
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                if !filled {
                    return Err(DatasetError::Validation(
                        "the shard read window never filled".to_owned(),
                    ));
                }
                return Err(DatasetError::Validation(format!("shard {path} failed")));
            }
            // Park until the test releases the reads, then record that this one
            // actually ran to completion.
            let mut released = self.release.subscribe();
            let _ = released.wait_for(|released| *released).await;
            self.completed
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(self
                .shards
                .iter()
                .find(|(candidate, _)| *candidate == path)
                .map(|(_, body)| body.clone())
                .unwrap_or_default())
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            self.fetch(url, url, bearer_token).await
        }
    }

    #[test]
    fn shard_read_concurrency_override_is_bounded_and_validated() {
        assert_eq!(parse_hf_shard_read_concurrency(None).unwrap(), 8);
        assert_eq!(parse_hf_shard_read_concurrency(Some("")).unwrap(), 8);
        assert_eq!(parse_hf_shard_read_concurrency(Some("1")).unwrap(), 1);
        assert_eq!(parse_hf_shard_read_concurrency(Some("64")).unwrap(), 64);
        for invalid in ["0", "65", " 1", "1 ", "+1", "one"] {
            let error = parse_hf_shard_read_concurrency(Some(invalid)).unwrap_err();
            assert_eq!(error.var(), HF_SHARD_READ_CONCURRENCY_ENV);
        }
    }

    /// A one-read window prevents any second shard from starting before the
    /// first finishes, giving memory- or egress-constrained runs a real opt-out.
    #[test]
    fn shard_read_concurrency_one_disables_overlap() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::shard_read_concurrency_one_disables_overlap"
            ),
            &[(HF_SHARD_READ_CONCURRENCY_ENV, Some("1"))],
        ) {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let shards = (0..3)
            .map(|index| {
                (
                    format!("data/train-{index:05}-of-00003.jsonl"),
                    Bytes::from(format!("{{\"id\":{index}}}\n")),
                )
            })
            .collect();
        let probe = std::sync::Arc::new(CancellationProbeFetcher::new(shards, true));
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: Some("rev".into()),
        });
        config.fetcher = probe.clone();

        let error = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .expect_err("the first shard fails after proving the window width");
        assert!(error.to_string().contains("train-00000"), "{error}");
        assert_eq!(
            probe.started(),
            ["data/train-00000-of-00003.jsonl"],
            "width one must not prefetch a second shard"
        );
    }

    #[test]
    fn dropping_revision_load_aborts_the_awaited_async_shard_too() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let shards = (0..10)
            .map(|index| {
                (
                    format!("data/train-{index:05}-of-00010.jsonl"),
                    Bytes::from(format!("{{\"id\":{index}}}\n")),
                )
            })
            .collect();
        let probe = std::sync::Arc::new(CancellationProbeFetcher::new(shards, false));
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: Some("rev".into()),
        });
        config.fetcher = probe.clone();
        runtime.block_on(async {
            let load = tokio::spawn(async move { super::load_raw_rows(&config).await });
            for _ in 0..10_000 {
                if probe.started().len() == DEFAULT_HF_SHARD_READ_CONCURRENCY {
                    break;
                }
                tokio::task::yield_now().await;
            }
            load.abort();
            assert!(load.await.unwrap_err().is_cancelled());
            assert_eq!(probe.started().len(), DEFAULT_HF_SHARD_READ_CONCURRENCY);
            probe.release();
            for _ in 0..64 {
                tokio::task::yield_now().await;
            }
            assert_eq!(probe.completed(), 0, "the awaited read must not detach");
            assert_eq!(probe.started().len(), DEFAULT_HF_SHARD_READ_CONCURRENCY);
        });
    }

    /// A failed shard aborts the other prefetched async fetcher reads, not
    /// already-started streaming blocking work (covered in integration tests).
    ///
    /// Dropping a `JoinHandle` detaches its task, so the load would return while
    /// the remaining shards kept downloading and decoding. The parked reads make
    /// the difference observable: after the load fails they are released, and a
    /// detached read would wake and record a completion while an aborted one is
    /// already gone.
    #[test]
    fn failed_shard_aborts_the_other_prefetched_reads() {
        // A current-thread runtime makes the cancellation observable without
        // real time: spawned reads run only where the test yields, so the
        // ordering of "fill the window, fail, abort, release" is deterministic.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        // Ten shards so the failure happens while eight are in flight and two
        // more are still unstarted: a leaked prefetch would keep reading and
        // could start the tail too.
        let shards: Vec<(String, Bytes)> = (0..10)
            .map(|index| {
                (
                    format!("data/train-{index:05}-of-00010.jsonl"),
                    Bytes::from(format!("{{\"id\":{index}}}\n")),
                )
            })
            .collect();
        let probe = std::sync::Arc::new(CancellationProbeFetcher::new(shards, true));
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: Some("rev".into()),
        });
        config.fetcher = probe.clone();

        let error = runtime
            .block_on(super::load_hugging_face_revision_rows(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                "rev",
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .expect_err("the failing shard surfaces");
        assert!(
            error.to_string().contains("train-00000"),
            "the failing shard must be reported, got {error}"
        );

        let started = probe.started();
        assert_eq!(
            started.len(),
            DEFAULT_HF_SHARD_READ_CONCURRENCY,
            "the load must start exactly one read window, got {started:?}"
        );
        // Concurrent tasks record their start in scheduling order, so compare
        // the set rather than the arrival order.
        let mut sorted = started.clone();
        sorted.sort();
        let expected: Vec<String> = (0..DEFAULT_HF_SHARD_READ_CONCURRENCY)
            .map(|index| format!("data/train-{index:05}-of-00010.jsonl"))
            .collect();
        assert_eq!(
            sorted, expected,
            "the failed load must not start any shard beyond the window"
        );

        // Release the parked reads and let every woken task run. A detached
        // task would now finish and record a completion; an aborted one was
        // already dropped and never runs again. `yield_now` drives the runtime
        // without real time, so the assertion is deterministic rather than a
        // race.
        probe.release();
        runtime.block_on(async {
            for _ in 0..64 {
                tokio::task::yield_now().await;
            }
        });
        assert_eq!(
            probe.completed(),
            0,
            "a prefetched read must not run to completion after the load failed"
        );
        assert_eq!(
            probe.started().len(),
            DEFAULT_HF_SHARD_READ_CONCURRENCY,
            "no read may start after the load has failed"
        );
    }

    /// A stop flag raised before the window starts must keep every read from
    /// starting, and the window must fail closed naming the first unread shard
    /// rather than report the missing shards as an empty success.
    #[test]
    fn raised_stop_starts_no_read_and_fails_closed_on_unread_shards() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (config, fetcher) = revision_source(None);
        let files: Vec<String> = (0..3)
            .map(|index| format!("data/train-{index:05}-of-00003.jsonl"))
            .collect();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let error = runtime
            .block_on(super::read_revision_window(
                &config,
                "org/ds",
                REVISION_COMMIT,
                &files,
                &std::collections::BTreeMap::new(),
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
                stop,
            ))
            .unwrap_err();
        assert!(matches!(error, DatasetError::TaskFailed { .. }), "{error}");
        assert!(
            error.to_string().contains(&format!(
                "hf://org/ds@{REVISION_COMMIT}/data/train-00000-of-00003.jsonl"
            )),
            "{error}"
        );
        assert!(
            fetcher.fetched.lock().unwrap().is_empty(),
            "a raised stop flag must keep every read from starting"
        );
    }

    // ---- Concurrent bulk `/rows` paging -------------------------------------
    //
    // The bulk loader fetches pages concurrently but must reproduce the serial
    // loop's rows exactly: same values, same order, same per-row coordinate,
    // and the same first failure when a page fails.

    use super::{ROWS_PAGE_CONCURRENCY, RawRow, RowsPageDecode, RowsPagePolicy};
    use crate::dataset::DatasetFetcher;
    use crate::dataset::error::DatasetError;
    use crate::dataset::loader::RowOrigin;
    use bytes::Bytes;

    /// The `(offset, length)` a `/rows` request asks for.
    fn page_request(url: &str) -> (usize, usize) {
        page_request_opt(url).expect("a fixture request carries offset/length")
    }

    /// The `(offset, length)` a URL asks for, or `None` for a non-`/rows` URL.
    fn page_request_opt(url: &str) -> Option<(usize, usize)> {
        let parsed = url::Url::parse(url).ok()?;
        let mut offset = None;
        let mut length = None;
        for (key, value) in parsed.query_pairs() {
            match key.as_ref() {
                "offset" => offset = value.parse().ok(),
                "length" => length = value.parse().ok(),
                _ => {}
            }
        }
        Some((offset?, length?))
    }

    /// One `/rows` page body for `offset..offset + length` of a `total`-row
    /// split, in the Viewer's own envelope.
    fn paged_rows_body(total: usize, offset: usize, length: usize) -> Bytes {
        let end = offset.saturating_add(length).min(total);
        let mut body = format!("{{\"num_rows_total\":{total},\"rows\":[");
        for index in offset..end {
            if index > offset {
                body.push(',');
            }
            body.push_str(&format!(
                "{{\"row_idx\":{index},\"row\":{{\"text\":\"row-{index}\"}}}}"
            ));
        }
        body.push_str("]}");
        Bytes::from(body)
    }

    /// A synthetic `/rows` split served page by page, recording how the loader
    /// asked for it.
    struct PagedRowsFetcher {
        total: usize,
        /// `(offset, served_rows)` pairs: the page at `offset` serves fewer rows
        /// than requested, once.
        short_pages: std::sync::Mutex<Vec<(usize, usize)>>,
        /// Offsets that answer `429` on their first request.
        throttled_once: std::sync::Mutex<Vec<usize>>,
        /// Offsets that answer `429` on every request, however many are made.
        throttle_always: std::sync::Mutex<Vec<usize>>,
        /// Offsets that always fail with a definite error.
        fail_pages: std::sync::Mutex<Vec<usize>>,
        throttle_count: std::sync::atomic::AtomicUsize,
        in_flight: std::sync::atomic::AtomicUsize,
        max_in_flight: std::sync::atomic::AtomicUsize,
        requests: std::sync::Mutex<Vec<(usize, usize)>>,
        /// `(offset, in_flight_at_entry)` for every request, in arrival order,
        /// so a test can tell a serial page from a concurrent batch.
        observations: std::sync::Mutex<Vec<(usize, usize)>>,
    }

    impl PagedRowsFetcher {
        fn new(total: usize) -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                total,
                short_pages: std::sync::Mutex::new(Vec::new()),
                throttled_once: std::sync::Mutex::new(Vec::new()),
                throttle_always: std::sync::Mutex::new(Vec::new()),
                fail_pages: std::sync::Mutex::new(Vec::new()),
                throttle_count: std::sync::atomic::AtomicUsize::new(0),
                in_flight: std::sync::atomic::AtomicUsize::new(0),
                max_in_flight: std::sync::atomic::AtomicUsize::new(0),
                requests: std::sync::Mutex::new(Vec::new()),
                observations: std::sync::Mutex::new(Vec::new()),
            })
        }

        fn requests(&self) -> Vec<(usize, usize)> {
            self.requests
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }

        fn observations(&self) -> Vec<(usize, usize)> {
            self.observations
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }

        fn max_in_flight(&self) -> usize {
            self.max_in_flight.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn throttles(&self) -> usize {
            self.throttle_count
                .load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl DatasetFetcher for PagedRowsFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            self.fetch_uncached(url, bearer_token, None).await
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            use std::sync::atomic::Ordering;

            let (offset, length) = page_request(url);
            let in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(in_flight, Ordering::SeqCst);
            self.observations
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((offset, in_flight));
            self.requests
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((offset, length));
            // Yield once so a concurrent batch really overlaps. Without it each
            // in-memory page would finish on its first poll and the observed
            // in-flight count would always be one.
            tokio::task::yield_now().await;
            let result = if Self::take(&self.fail_pages, offset) {
                Err(DatasetError::Validation(format!("page {offset} failed")))
            } else if Self::contains(&self.throttle_always, offset)
                || Self::take(&self.throttled_once, offset)
            {
                self.throttle_count.fetch_add(1, Ordering::SeqCst);
                Err(DatasetError::HttpStatus {
                    status: 429,
                    message: String::new(),
                    error_code: None,
                    error_type: "HttpError".to_owned(),
                    public_message: None,
                })
            } else {
                let served = {
                    let mut short = self
                        .short_pages
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    match short.iter().position(|&(candidate, _)| candidate == offset) {
                        Some(position) => short.remove(position).1,
                        None => length,
                    }
                };
                Ok(paged_rows_body(self.total, offset, served))
            };
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            result
        }
    }

    impl PagedRowsFetcher {
        /// Remove `offset` from `matches`, reporting whether it was there.
        fn take(matches: &std::sync::Mutex<Vec<usize>>, offset: usize) -> bool {
            let mut matches = matches
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match matches.iter().position(|&candidate| candidate == offset) {
                Some(position) => {
                    matches.remove(position);
                    true
                }
                None => false,
            }
        }

        /// Whether `offset` is in `matches`, leaving the list untouched.
        fn contains(matches: &std::sync::Mutex<Vec<usize>>, offset: usize) -> bool {
            matches
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .contains(&offset)
        }
    }

    /// Load a synthetic split through the bulk `/rows` paging path.
    ///
    /// The throttle quiet wait is zero so the `429` policy runs without a real
    /// 120 s pause.
    fn load_paged_rows(
        fetcher: std::sync::Arc<dyn DatasetFetcher>,
        max_rows: Option<usize>,
        decode: RowsPageDecode,
    ) -> crate::dataset::Result<Vec<RawRow>> {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows,
            revision: None,
        });
        config.fetcher = fetcher;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(super::load_datasets_server_rows_paged(
            &config,
            "org/ds",
            "default",
            "train",
            None,
            max_rows,
            RowsPagePolicy {
                decode,
                retention: WireRetention::Retain,
                value_decode: RowValueDecode::Build,
            },
            None,
            std::time::Duration::ZERO,
        ))
    }

    /// Assert the loaded rows are `0..expected` of the synthetic split, in
    /// order, with the coordinate each row must carry.
    fn assert_rows_are_the_split(rows: &[RawRow], expected: usize) {
        assert_eq!(rows.len(), expected, "loaded row count");
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(
                row.value["text"],
                serde_json::json!(format!("row-{index}")),
                "row {index} value"
            );
            match &row.origin {
                // Viewer pages carry their position in the split, not a URL:
                // the row came from a `/rows` response, not from a file.
                RowOrigin::Inline { index: row_index } => {
                    assert_eq!(*row_index, index, "row {index} origin index")
                }
                RowOrigin::JsonPointer { pointer, .. } => assert_eq!(
                    pointer,
                    &format!("hf://org/ds/default/train/{index}"),
                    "row {index} origin"
                ),
                other => panic!("row {index} has unexpected origin {other:?}"),
            }
        }
    }

    // ---- Revision-keyed `/rows` page cache ---------------------------------

    /// A synthetic `/rows` split that reports an `x-revision` and keeps an
    /// in-memory exact-byte cache keyed by the loader's own page key, so the
    /// revision-keyed cache policy is exercised end to end.
    ///
    /// The fetcher models the production split of duties: `fetch_retrying_revisioned`
    /// only reads the cache or the network, and `persist_cache_entry` is the only
    /// writer. That is what lets a test prove the loader never persists a page
    /// it refuses.
    struct RevisionedRowsFetcher {
        total: usize,
        /// The revision every page reports; `None` models a Viewer that sends no
        /// `x-revision` and therefore cannot be cached.
        revision: std::sync::Mutex<Option<String>>,
        /// Per-offset revision override, for a mid-walk revision change.
        offset_revision: std::sync::Mutex<std::collections::HashMap<usize, Option<String>>>,
        /// Per-offset `num_rows_total` override, for a same-revision
        /// re-conversion that changes the row count.
        offset_total: std::sync::Mutex<std::collections::HashMap<usize, usize>>,
        /// Per-offset `partial` value: `Some(true)` emits `"partial":true`.
        partial: std::sync::Mutex<std::collections::HashMap<usize, bool>>,
        /// Offsets whose page emits a non-object `rows` entry (`rows:[5]`), which
        /// the fused decoder captures but `append_rows_page` refuses.
        non_object_rows: std::sync::Mutex<std::collections::HashSet<usize>>,
        /// Every page's signed-asset expiry spelling, when media is enabled.
        media_expiry: std::sync::Mutex<Option<&'static str>>,
        /// Per-offset raw responses for acceptance/persistence regression cases.
        body_overrides: std::sync::Mutex<std::collections::HashMap<usize, Bytes>>,
        /// Inject an optional-cache storage failure without failing the network.
        fail_persist: std::sync::atomic::AtomicBool,
        reject_persist: std::sync::atomic::AtomicBool,
        /// The exact-byte cache the loader's keys select.
        cache: std::sync::Mutex<std::collections::HashMap<String, Bytes>>,
        /// Every URL requested, in order, so a test can prove the revision
        /// fallback was not taken.
        requested: std::sync::Mutex<Vec<String>>,
        network: std::sync::atomic::AtomicUsize,
        hits: std::sync::atomic::AtomicUsize,
    }

    impl RevisionedRowsFetcher {
        fn new(total: usize, revision: Option<&str>) -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                total,
                revision: std::sync::Mutex::new(revision.map(str::to_owned)),
                offset_revision: std::sync::Mutex::new(std::collections::HashMap::new()),
                offset_total: std::sync::Mutex::new(std::collections::HashMap::new()),
                partial: std::sync::Mutex::new(std::collections::HashMap::new()),
                non_object_rows: std::sync::Mutex::new(std::collections::HashSet::new()),
                media_expiry: std::sync::Mutex::new(None),
                body_overrides: std::sync::Mutex::new(std::collections::HashMap::new()),
                fail_persist: std::sync::atomic::AtomicBool::new(false),
                reject_persist: std::sync::atomic::AtomicBool::new(false),
                cache: std::sync::Mutex::new(std::collections::HashMap::new()),
                requested: std::sync::Mutex::new(Vec::new()),
                network: std::sync::atomic::AtomicUsize::new(0),
                hits: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn set_revision(&self, revision: Option<&str>) {
            *self
                .revision
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = revision.map(str::to_owned);
        }

        fn set_offset_revision(&self, offset: usize, revision: Option<&str>) {
            self.offset_revision
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(offset, revision.map(str::to_owned));
        }

        fn set_offset_total(&self, offset: usize, total: usize) {
            self.offset_total
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(offset, total);
        }

        fn set_partial(&self, offset: usize, partial: bool) {
            self.partial
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(offset, partial);
        }

        fn set_non_object_rows(&self, offset: usize) {
            self.non_object_rows
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(offset);
        }

        fn set_media(&self) {
            self.set_media_expiry("2000000000");
        }

        fn set_media_expiry(&self, expiry: &'static str) {
            *self
                .media_expiry
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(expiry);
        }

        fn network(&self) -> usize {
            self.network.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn hits(&self) -> usize {
            self.hits.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn cached_entries(&self) -> usize {
            self.cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len()
        }

        fn requested(&self) -> Vec<String> {
            self.requested
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }

        fn body(&self, offset: usize, length: usize) -> Bytes {
            if let Some(body) = self
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&offset)
                .cloned()
            {
                return body;
            }
            let total = self
                .offset_total
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&offset)
                .copied()
                .unwrap_or(self.total);
            let partial = self
                .partial
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&offset)
                .copied();
            let media_expiry = *self
                .media_expiry
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let end = offset.saturating_add(length).min(total);
            let mut body = format!("{{\"num_rows_total\":{total}");
            if let Some(partial) = partial {
                body.push_str(&format!(",\"partial\":{partial}"));
            }
            if self
                .non_object_rows
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .contains(&offset)
            {
                // A non-object entry: the fused decoder captures it, but
                // `append_rows_page` refuses it when it reads the row.
                body.push_str(",\"rows\":[5]}");
                return Bytes::from(body);
            }
            body.push_str(",\"rows\":[");
            for index in offset..end {
                if index > offset {
                    body.push(',');
                }
                if let Some(expiry) = media_expiry {
                    body.push_str(&format!(
                        "{{\"row_idx\":{index},\"row\":{{\"src\":\"https://cdn.example/\
                         {index}.png?Expires={expiry}&Signature=sig\"}}}}"
                    ));
                } else {
                    body.push_str(&format!(
                        "{{\"row_idx\":{index},\"row\":{{\"text\":\"row-{index}\"}}}}"
                    ));
                }
            }
            body.push_str("]}");
            Bytes::from(body)
        }
    }

    #[async_trait::async_trait]
    impl DatasetFetcher for RevisionedRowsFetcher {
        async fn fetch(
            &self,
            url: &str,
            cache_key: &str,
            bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            Ok(self
                .fetch_retrying_revisioned(url, Some(cache_key), bearer_token)
                .await?
                .bytes
                .expect("a served page has a body"))
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            Ok(self
                .fetch_retrying_revisioned(url, None, bearer_token)
                .await?
                .bytes
                .expect("a served page has a body"))
        }

        async fn fetch_retrying_revisioned(
            &self,
            url: &str,
            cache_key: Option<&str>,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<crate::dataset::fetch::FetchOutcome> {
            use std::sync::atomic::Ordering;
            self.requested
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_owned());
            if let Some(key) = cache_key
                && let Some(bytes) = self
                    .cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(key)
                    .cloned()
            {
                self.hits.fetch_add(1, Ordering::SeqCst);
                return Ok(crate::dataset::fetch::FetchOutcome {
                    bytes: Some(bytes),
                    validator: None,
                    version: None,
                    revision: None,
                    from_cache: true,
                });
            }
            let Some((offset, length)) = page_request_opt(url) else {
                // A non-`/rows` request (the revision-artifact fallback) is not
                // part of this fixture; fail rather than panic, so a test can
                // still observe that the fallback was attempted.
                return Err(DatasetError::Validation(format!(
                    "fixture does not serve {url}"
                )));
            };
            self.network.fetch_add(1, Ordering::SeqCst);
            let revision = self
                .offset_revision
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&offset)
                .cloned()
                .unwrap_or_else(|| {
                    self.revision
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .clone()
                });
            Ok(crate::dataset::fetch::FetchOutcome {
                bytes: Some(self.body(offset, length)),
                validator: None,
                version: None,
                revision,
                from_cache: false,
            })
        }

        async fn persist_cache_entry(
            &self,
            cache_key: &str,
            bytes: &[u8],
        ) -> crate::dataset::Result<()> {
            if self.fail_persist.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied).into());
            }
            if self
                .reject_persist
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err(DatasetError::Validation("fixture cache refusal".into()));
            }
            self.cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(cache_key.to_owned(), Bytes::copy_from_slice(bytes));
            Ok(())
        }
    }

    #[test]
    fn learn_or_verify_revision_pins_and_refuses_a_change() {
        let mut learned = None;
        // First page with no header: no identity yet, so no caching.
        super::learn_or_verify_revision(&mut learned, None, false, "d", "c", "s").unwrap();
        assert_eq!(learned, None);
        super::learn_or_verify_revision(&mut learned, Some("r1"), false, "d", "c", "s").unwrap();
        assert_eq!(learned.as_deref(), Some("r1"));
        // A cache hit reports no revision and cannot contradict the walk.
        super::learn_or_verify_revision(&mut learned, None, true, "d", "c", "s").unwrap();
        super::learn_or_verify_revision(&mut learned, Some("r1"), false, "d", "c", "s").unwrap();
        let error = super::learn_or_verify_revision(&mut learned, Some("r2"), false, "d", "c", "s")
            .expect_err("a mid-walk revision change is refused");
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("changed revision mid-walk")),
            "unexpected error: {error:?}"
        );
        // A network page with no header cannot be verified once the walk is
        // pinned, so it is refused rather than silently accepted.
        let error = super::learn_or_verify_revision(&mut learned, None, false, "d", "c", "s")
            .expect_err("an unverifiable network page is refused");
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("no x-revision")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn wire_only_viewer_pages_preserve_skip_for_both_decoders() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for decode in [RowsPageDecode::Fused, RowsPageDecode::ThreePass] {
            let mut config = LoadConfig::new(DatasetSource::HuggingFace {
                dataset: "org/ds".into(),
                config: "default".into(),
                split: "train".into(),
                max_rows: None,
                revision: None,
            });
            config.fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
            let rows = runtime
                .block_on(super::load_datasets_server_rows_paged(
                    &config,
                    "org/ds",
                    "default",
                    "train",
                    None,
                    None,
                    RowsPagePolicy {
                        decode,
                        retention: WireRetention::Release,
                        value_decode: RowValueDecode::Skip,
                    },
                    None,
                    std::time::Duration::ZERO,
                ))
                .unwrap();
            assert_eq!(rows.len(), 250);
            for (index, row) in rows.iter().enumerate() {
                assert_eq!(row.value, Value::Null);
                assert_eq!(
                    row.wire.as_deref(),
                    Some(format!("{{\"text\":\"row-{index}\"}}").as_bytes())
                );
            }
        }
    }

    #[test]
    fn revision_keyed_cache_serves_the_same_rows_and_only_refetches_the_first_page() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        let first = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&first, 250);
        assert_eq!(fetcher.network(), 3, "a cold walk fetches every page");
        assert_eq!(fetcher.hits(), 0);

        let second = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&second, 250);
        assert_eq!(
            fetcher.network() - 3,
            1,
            "the first page is always fetched to confirm the revision"
        );
        assert_eq!(fetcher.hits(), 2, "pages 2..N are served from the cache");
    }

    #[test]
    fn a_revision_change_invalidates_the_page_cache() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_eq!(fetcher.hits(), 0);

        fetcher.set_revision(Some("rev-2"));
        let second = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&second, 250);
        assert_eq!(
            fetcher.network() - 3,
            3,
            "a new revision is a cache miss for every page"
        );
        assert_eq!(fetcher.hits(), 0, "no page from the old revision is served");
    }

    #[test]
    fn a_missing_revision_fails_closed_and_never_caches() {
        let fetcher = RevisionedRowsFetcher::new(250, None);
        load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_eq!(fetcher.hits(), 0, "an unpinned page is never cached");
        assert_eq!(fetcher.cached_entries(), 0, "nothing is written");
        assert_eq!(fetcher.network(), 6, "both walks fetch every page fresh");
    }

    #[test]
    fn a_revision_change_mid_walk_is_refused_and_leaves_no_cache_entry() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher.set_offset_revision(100, Some("rev-2"));
        let error = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused)
            .expect_err("a mid-walk revision change must not be mixed");
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("changed revision mid-walk")),
            "unexpected error: {error:?}"
        );
        // The mismatched page is refused before it is persisted, so the key it
        // would have occupied stays empty.
        assert_eq!(
            fetcher.cached_entries(),
            0,
            "a refused page must never be written under the pinned revision"
        );
    }

    #[test]
    fn a_same_revision_row_count_change_is_refused() {
        // `x-revision` is the dataset revision, so a re-conversion keeps it while
        // the row count changes. The walk bound must not silently follow the
        // later page.
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher.set_offset_total(100, 300);
        let error = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused)
            .expect_err("a row-count change at the same revision must be refused");
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("changed the split size")),
            "unexpected error: {error:?}"
        );
        assert_eq!(fetcher.cached_entries(), 0);
    }

    #[test]
    fn a_partial_page_is_refused_and_never_cached() {
        // Page 0 is complete; page 100 reports an in-progress conversion. The
        // load must refuse it and must not cache the refused bytes, so a later
        // run at the same revision cannot replay it.
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher.set_partial(100, true);
        let error = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused)
            .expect_err("a partial conversion is refused");
        assert!(
            matches!(&error, DatasetError::Validation(message) if message.contains("partial conversion")),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            fetcher.cached_entries(),
            0,
            "a page the decoder refused must not be persisted"
        );
    }

    #[test]
    fn a_bulk_page_refused_by_row_validation_is_not_persisted() {
        // The fused decoder validates the envelope's syntax only; a non-object
        // entry passes it and is refused later in `append_rows_page`. That
        // refusal must happen before the page is persisted.
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher.set_non_object_rows(100);
        let error = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused)
            .expect_err("a non-object row is refused");
        assert!(
            matches!(&error, DatasetError::Validation(message) if message.contains("row object")),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            fetcher.cached_entries(),
            0,
            "a page refused by row validation must not be persisted"
        );
    }

    #[test]
    fn a_malformed_bulk_page_is_not_cached_and_origin_recovery_is_observed() {
        for decode in [RowsPageDecode::Fused, RowsPageDecode::ThreePass] {
            for body in [
                br#"{"rows":[{"row":{"text":"bad"}}]}"#.as_slice(),
                br#"{"num_rows_total":"bad","rows":[]}"#.as_slice(),
                br#"{"num_rows_total":250}"#.as_slice(),
                br#"{"num_rows_total":250,"rows":[{"row_idx":100}]}"#.as_slice(),
                br#"{"num_rows_total":250,"rows":[{"row":{"n":1e9999}}]}"#.as_slice(),
            ] {
                let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
                fetcher
                    .body_overrides
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .insert(100, Bytes::copy_from_slice(body));
                assert!(
                    load_paged_rows(fetcher.clone(), None, decode).is_err(),
                    "accepted malformed page: {decode:?} {body:?}"
                );
                assert_eq!(fetcher.cached_entries(), 0, "refused page poisoned its key");
                fetcher
                    .body_overrides
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clear();
                let recovered = load_paged_rows(fetcher.clone(), None, decode)
                    .expect("a corrected origin page must be fetched, not the refused body");
                assert_rows_are_the_split(&recovered, 250);
                assert_eq!(fetcher.hits(), 0, "the refused page must not be replayed");
                assert_eq!(
                    fetcher.cached_entries(),
                    2,
                    "accepted later pages are cached"
                );
            }
        }
    }

    #[test]
    fn bulk_first_nonempty_page_past_total_is_refused_and_never_cached() {
        for decode in [RowsPageDecode::Fused, RowsPageDecode::ThreePass] {
            let fetcher = RevisionedRowsFetcher::new(1, Some("rev-1"));
            fetcher
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(
                    0,
                    Bytes::from_static(
                        br#"{"num_rows_total":1,"rows":[{"row":{"text":"a"}},{"row":{"text":"b"}}]}"#,
                    ),
                );
            let error = load_paged_rows(fetcher.clone(), None, decode)
                .expect_err("two first-page rows exceed the reported total of one");
            assert!(
                matches!(&error, DatasetError::Transient(message)
                    if message.contains("offset 2") && message.contains("past num_rows_total 1")),
                "{decode:?}: unexpected error: {error:?}"
            );
            assert_eq!(fetcher.cached_entries(), 0, "{decode:?}");
        }
    }

    #[test]
    fn bulk_mid_walk_nonempty_page_past_total_is_refused_before_caching() {
        for decode in [RowsPageDecode::Fused, RowsPageDecode::ThreePass] {
            let fetcher = RevisionedRowsFetcher::new(100, Some("rev-1"));
            {
                let mut overrides = fetcher
                    .body_overrides
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let first_rows: Vec<_> = (0..90)
                    .map(|index| {
                        serde_json::json!({"row_idx":index,"row":{"text":format!("row-{index}")}})
                    })
                    .collect();
                overrides.insert(
                    0,
                    Bytes::from(
                        serde_json::json!({"num_rows_total":100,"rows":first_rows}).to_string(),
                    ),
                );
                let over_total_rows: Vec<_> = (90..110)
                    .map(|index| {
                        serde_json::json!({"row_idx":index,"row":{"text":format!("row-{index}")}})
                    })
                    .collect();
                overrides.insert(
                    90,
                    Bytes::from(
                        serde_json::json!({"num_rows_total":100,"rows":over_total_rows})
                            .to_string(),
                    ),
                );
            }
            let error = load_paged_rows(fetcher.clone(), None, decode)
                .expect_err("20 rows at offset 90 advance beyond the total of 100");
            assert!(
                matches!(&error, DatasetError::Transient(message)
                    if message.contains("offset 110") && message.contains("past num_rows_total 100")),
                "{decode:?}: unexpected error: {error:?}"
            );
            assert_eq!(
                fetcher.cached_entries(),
                0,
                "{decode:?}: the out-of-range page must not be cached"
            );
        }
    }

    #[test]
    fn bulk_empty_page_before_total_is_an_error_and_is_never_cached() {
        for decode in [RowsPageDecode::Fused, RowsPageDecode::ThreePass] {
            let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
            let empty = Bytes::from_static(br#"{"num_rows_total":250,"rows":[]}"#);
            fetcher
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(100, empty);
            let error = load_paged_rows(fetcher.clone(), None, decode)
                .expect_err("an empty page before row 250 is not end-of-dataset");
            assert!(
                matches!(&error, DatasetError::Transient(message) if message.contains("empty")),
                "unexpected error: {error:?}"
            );
            assert_eq!(
                fetcher.cached_entries(),
                0,
                "a non-final empty page must not be persisted"
            );

            fetcher
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clear();
            let recovered = load_paged_rows(fetcher.clone(), None, decode)
                .expect("a later complete page completes the walk");
            assert_rows_are_the_split(&recovered, 250);
            assert_eq!(fetcher.hits(), 0, "the empty response was not replayed");
        }
    }

    #[test]
    fn windowed_empty_page_before_total_is_an_error_and_is_never_cached() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher
            .body_overrides
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                100,
                Bytes::from_static(br#"{"num_rows_total":250,"rows":[]}"#),
            );
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let cursor = std::sync::Mutex::new(None);
        let first = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        assert_eq!(first.len(), 100);
        let error = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .expect_err("an empty page before row 250 is not exhaustion");
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("empty")),
            "unexpected error: {error:?}"
        );
        assert_eq!(fetcher.cached_entries(), 0);

        fetcher
            .body_overrides
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        let recovered = load_revisioned_windowed_rows(fetcher.clone());
        assert_eq!(recovered.len(), 250);
        for (index, row) in recovered.iter().enumerate() {
            assert_eq!(row.value["text"], serde_json::json!(format!("row-{index}")));
        }
        assert_eq!(fetcher.hits(), 0, "the empty response was not replayed");
    }

    #[test]
    fn a_cache_hit_preserves_num_rows_total_and_partial_false() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher.set_partial(0, false);
        fetcher.set_partial(100, false);
        fetcher.set_partial(200, false);
        let first = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&first, 250);
        let second = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&second, 250);
        assert_eq!(fetcher.hits(), 2, "the cached pages were actually served");
    }

    #[test]
    fn a_media_bearing_page_is_never_cached() {
        // A page that embeds presigned asset URLs replays dead URLs on a later
        // run, so it is never cached even though it is otherwise cacheable.
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher.set_media();
        load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_eq!(fetcher.hits(), 0, "a media page is never served from cache");
        assert_eq!(fetcher.cached_entries(), 0, "a media page is never written");
        assert_eq!(fetcher.network(), 6, "both walks fetch every page fresh");
    }

    #[test]
    fn unreadable_asset_expiry_never_replays_a_bulk_or_windowed_page() {
        for expiry in ["", "soon", "-1", "+1", "999999999999999999999"] {
            let expected = format!("https://cdn.example/0.png?Expires={expiry}&Signature=sig");
            for decode in [RowsPageDecode::Fused, RowsPageDecode::ThreePass] {
                let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
                fetcher.set_media_expiry(expiry);
                for _ in 0..2 {
                    let rows = load_paged_rows(fetcher.clone(), None, decode).unwrap();
                    assert_eq!(rows.len(), 250);
                    assert_eq!(rows[0].value["src"], serde_json::json!(expected));
                }
                assert_eq!(fetcher.cached_entries(), 0, "{expiry:?} {decode:?}");
                assert_eq!(fetcher.hits(), 0, "{expiry:?} {decode:?}");
                assert_eq!(
                    fetcher.network(),
                    6,
                    "each bulk walk must fetch fresh pages"
                );
            }

            let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
            fetcher.set_media_expiry(expiry);
            let mut config = LoadConfig::new(DatasetSource::HuggingFace {
                dataset: "org/ds".into(),
                config: "default".into(),
                split: "train".into(),
                max_rows: None,
                revision: None,
            });
            config.fetcher = fetcher.clone();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            for _ in 0..2 {
                let cursor = std::sync::Mutex::new(None);
                let mut total = 0;
                for expected_len in [100, 100, 50] {
                    let rows = runtime
                        .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
                        .unwrap();
                    assert_eq!(rows.len(), expected_len);
                    if total == 0 {
                        assert_eq!(rows[0].value["src"], serde_json::json!(expected));
                    }
                    total += rows.len();
                }
                assert_eq!(total, 250);
            }
            assert_eq!(fetcher.cached_entries(), 0, "windowed {expiry:?}");
            assert_eq!(fetcher.hits(), 0, "windowed {expiry:?}");
            assert_eq!(
                fetcher.network(),
                6,
                "each windowed walk must fetch fresh pages"
            );
        }
    }

    #[test]
    fn excluded_legacy_hits_are_refetched_on_bulk_and_windowed_routes() {
        for windowed in [false, true] {
            let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
            let key = super::rows_page_cache_key(
                super::RowsPageCacheIdentity {
                    endpoint: "https://huggingface.co",
                    dataset: "org/ds",
                    subset: "default",
                    split: "train",
                    revision: Some("rev-1"),
                    num_rows_total: Some(250),
                },
                100,
                100,
            )
            .unwrap();
            let fresh = fetcher.body(100, 100);
            let mut stale: serde_json::Value = serde_json::from_slice(&fresh).unwrap();
            stale["rows"][0]["row"] = serde_json::json!({
                "src": "https://cdn.example/stale.png?Expires=soon&Signature=old"
            });
            fetcher
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(
                    key.clone(),
                    Bytes::from(serde_json::to_vec(&stale).unwrap()),
                );
            let rows = if windowed {
                load_revisioned_windowed_rows(fetcher.clone())
            } else {
                load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap()
            };
            assert_eq!(rows.len(), 250);
            for (index, row) in rows.iter().enumerate() {
                assert_eq!(row.value["text"], serde_json::json!(format!("row-{index}")));
                assert!(
                    row.value.get("src").is_none(),
                    "stale URL escaped the cache guard"
                );
            }
            assert_eq!(
                fetcher.hits(),
                1,
                "the excluded cache entry was actually probed"
            );
            assert_eq!(fetcher.network(), 3, "page 100 must be re-fetched uncached");
            assert_eq!(
                fetcher.cache.lock().unwrap().get(&key),
                Some(&fresh),
                "accepted fresh text replaces the excluded entry"
            );
        }
    }

    #[test]
    fn a_text_first_page_never_admits_a_later_media_page_to_the_cache() {
        for windowed in [false, true] {
            for expiry in ["2000000000", "soon", "999999999999999999999"] {
                let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
                let mut media: serde_json::Value =
                    serde_json::from_slice(&fetcher.body(100, 100)).unwrap();
                let asset = format!("https://cdn.example/x.png?Expires={expiry}&Signature=sig");
                media["rows"][0]["row"] = serde_json::json!({"src": asset});
                fetcher
                    .body_overrides
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .insert(100, Bytes::from(serde_json::to_vec(&media).unwrap()));
                for _ in 0..2 {
                    let rows = if windowed {
                        load_revisioned_windowed_rows(fetcher.clone())
                    } else {
                        load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap()
                    };
                    assert_eq!(rows.len(), 250);
                    assert_eq!(rows[0].value["text"], "row-0");
                    assert_eq!(rows[100].value["src"], serde_json::json!(asset));
                }
                assert_eq!(fetcher.cached_entries(), 1, "only page 200 is cacheable");
                assert_eq!(fetcher.hits(), 1, "only text page 200 may be reused");
                assert_eq!(
                    fetcher.network(),
                    5,
                    "page 100 must stay fresh on both walks"
                );
            }
        }
    }

    fn load_revisioned_windowed_rows(
        fetcher: std::sync::Arc<RevisionedRowsFetcher>,
    ) -> Vec<RawRow> {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let cursor = std::sync::Mutex::new(None);
        let mut rows = Vec::new();
        for expected_len in [100, 100, 50] {
            let page = runtime
                .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
                .unwrap();
            assert_eq!(page.len(), expected_len);
            rows.extend(page);
        }
        rows
    }

    #[test]
    fn windowed_route_serves_pages_from_the_revision_keyed_cache() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let walk = |cursor: &std::sync::Mutex<Option<super::HfLoadCursor>>| {
            let mut total = 0_usize;
            // Include two calls after the last page: exhaustion must be sticky,
            // not an implicit restart that duplicates the split.
            for _ in 0..5 {
                let rows = runtime
                    .block_on(super::load_public_rows_windowed(cursor, &config, 100))
                    .unwrap();
                if total >= 250 {
                    assert!(rows.is_empty(), "end-of-split must not restart the walk");
                }
                total += rows.len();
            }
            total
        };

        let first_cursor = std::sync::Mutex::new(None);
        assert_eq!(walk(&first_cursor), 250);
        assert_eq!(fetcher.network(), 3, "a cold walk fetches every page");
        assert_eq!(fetcher.hits(), 0);

        let second_cursor = std::sync::Mutex::new(None);
        assert_eq!(walk(&second_cursor), 250);
        assert_eq!(
            fetcher.network() - 3,
            1,
            "the windowed walk refetches only its first page"
        );
        assert_eq!(fetcher.hits(), 2, "the continuation pages are cache hits");
    }

    #[test]
    fn windowed_rest_windows_are_bounded_and_exhaustion_stays_terminal() {
        for total in [7, 20, 25] {
            let fetcher = PagedRowsFetcher::new(total);
            let mut config = LoadConfig::new(DatasetSource::HuggingFace {
                dataset: "org/ds".into(),
                config: "default".into(),
                split: "train".into(),
                max_rows: None,
                revision: None,
            });
            config.fetcher = fetcher.clone();
            let cursor = std::sync::Mutex::new(None);
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let mut actual = Vec::new();
            // Bounded negative control: enough calls for every page and two
            // terminal reads, without hanging a broken reader indefinitely.
            for call in 0..total.div_ceil(10) + 2 {
                let rows = runtime
                    .block_on(super::load_public_rows_windowed(&cursor, &config, 10))
                    .unwrap();
                assert!(rows.len() <= 10, "page {call} exceeded its window");
                if call >= total.div_ceil(10) {
                    assert!(rows.is_empty(), "terminal reads must not restart");
                }
                actual.extend(rows.into_iter().map(|row| row.value));
            }
            let expected: Vec<_> = (0..total)
                .map(|index| serde_json::json!({"text": format!("row-{index}")}))
                .collect();
            assert_eq!(actual, expected);
            assert_eq!(fetcher.requests().len(), total.div_ceil(10));
            assert!(fetcher.requests().iter().all(|&(_, length)| length <= 10));
        }
    }

    #[test]
    fn windowed_rest_pages_past_the_row_caps_for_a_conversation_bounded_consumer() {
        // Every consumer of the Viewer cursor bounds its output by
        // conversations and keeps paging to refill rows its composer drops
        // (`build_dataset_streaming_conversations`). A row cap therefore never
        // ends the walk early -- only the split total does -- but it DOES size
        // the first request, so a small cap does not pull a page it would
        // discard.
        let fetcher = PagedRowsFetcher::new(250);
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: Some(1),
            revision: None,
        });
        config.max_rows = Some(1);
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut rows = Vec::new();
        loop {
            let page = runtime
                .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
                .unwrap();
            if page.is_empty() {
                break;
            }
            rows.extend(page);
        }
        assert_eq!(rows.len(), 250, "the walk reaches the split total");
        assert_eq!(rows[0].value["text"], "row-0");
        assert_eq!(rows[249].value["text"], "row-249");
        // The cap sizes the first request only; the walk still pages the whole
        // split, so a conversation-bounded consumer can refill dropped rows.
        assert_eq!(
            fetcher.requests(),
            vec![(0, 1), (1, 100), (101, 100), (201, 49)]
        );
    }

    /// A page that omits `num_rows_total` leaves the walk with no total, and a
    /// later empty page that also carries no total is the only end-of-split
    /// signal it has: the walk terminates instead of refusing or restarting.
    #[test]
    fn windowed_unknown_total_empty_page_without_a_total_is_terminal_exhaustion() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        let rows: Vec<_> = (0..100)
            .map(|index| {
                serde_json::json!({"row_idx": index, "row": {"text": format!("row-{index}")}})
            })
            .collect();
        {
            let mut overrides = fetcher
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            // Page 0 omits `num_rows_total`, so the 1-row probe re-reads this
            // same body and cannot learn the split size either.
            let first_page = Bytes::from(serde_json::json!({"rows": rows}).to_string());
            overrides.insert(0, first_page);
            // Page 100 is empty and carries no total: with no bound to
            // contradict it, an empty page ends the walk.
            overrides.insert(100, Bytes::from_static(br#"{"rows":[]}"#));
        }
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let first = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        assert_eq!(first.len(), 100, "the first page serves its whole window");
        let second = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        assert!(
            second.is_empty(),
            "an unbounded empty page ends the walk: {second:?}"
        );
        let third = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        assert!(
            third.is_empty(),
            "end-of-source must stay sticky: {third:?}"
        );
        let requests: Vec<(usize, usize)> = fetcher
            .requested()
            .iter()
            .map(|url| page_request(url.as_str()))
            .collect();
        assert_eq!(
            requests,
            vec![(0, 100), (0, 1), (100, 100)],
            "the page, its total probe, and the empty continuation are the whole walk"
        );
    }

    /// The same unknown-total walk must refuse an empty page that reports a
    /// total beyond it: the page's own `num_rows_total` proves rows remain, so
    /// the empty page is a transient failure rather than end-of-source.
    #[test]
    fn windowed_unknown_total_empty_page_that_reports_a_total_is_not_exhaustion() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        let rows: Vec<_> = (0..100)
            .map(|index| {
                serde_json::json!({"row_idx": index, "row": {"text": format!("row-{index}")}})
            })
            .collect();
        {
            let mut overrides = fetcher
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let first_page = Bytes::from(serde_json::json!({"rows": rows}).to_string());
            overrides.insert(0, first_page);
            overrides.insert(
                100,
                Bytes::from_static(br#"{"num_rows_total":250,"rows":[]}"#),
            );
        }
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let first = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        assert_eq!(first.len(), 100, "the first page serves its whole window");
        let error = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .expect_err("an empty page before row 250 is not exhaustion");
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("empty")),
            "unexpected error: {error:?}"
        );
    }

    fn run_windowed_page_with_cursor(
        fetcher: std::sync::Arc<RevisionedRowsFetcher>,
        cursor_state: Option<HfLoadCursor>,
    ) -> Result<Vec<RawRow>> {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher;
        let cursor = std::sync::Mutex::new(cursor_state);
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
    }

    fn offset_100_cursor(total: Option<usize>) -> Option<HfLoadCursor> {
        Some(HfLoadCursor::Rest {
            dataset: "org/ds".into(),
            subset: "default".into(),
            split: "train".into(),
            offset: 100,
            total,
            revision: Some("rev-1".into()),
            cache_safe: true,
        })
    }

    #[test]
    fn windowed_unknown_total_empty_page_past_its_total_is_refused() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher
            .body_overrides
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                100,
                Bytes::from_static(br#"{"num_rows_total":50,"rows":[]}"#),
            );
        let error = run_windowed_page_with_cursor(fetcher.clone(), offset_100_cursor(None))
            .expect_err("offset 100 is already past a first-learned total of 50");
        assert!(
            matches!(&error, DatasetError::Transient(message)
                if message.contains("offset 100") && message.contains("past num_rows_total 50")),
            "unexpected error: {error:?}"
        );
        assert_eq!(fetcher.cached_entries(), 0);
    }

    #[test]
    fn windowed_nonempty_page_past_total_is_refused_before_caching() {
        for cursor_total in [None, Some(120)] {
            let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
            let rows: Vec<_> = (100..140)
                .map(|index| {
                    serde_json::json!({"row_idx": index, "row": {"text": format!("row-{index}")}})
                })
                .collect();
            fetcher
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(
                    100,
                    Bytes::from(serde_json::json!({"num_rows_total":120,"rows":rows}).to_string()),
                );
            let error =
                run_windowed_page_with_cursor(fetcher.clone(), offset_100_cursor(cursor_total))
                    .expect_err("40 rows at offset 100 advance beyond the total of 120");
            assert!(
                matches!(&error, DatasetError::Transient(message)
                    if message.contains("offset 140") && message.contains("past num_rows_total 120")),
                "cursor total {cursor_total:?}, unexpected error: {error:?}"
            );
            assert_eq!(
                fetcher.cached_entries(),
                0,
                "cursor total {cursor_total:?}: the out-of-range page must not be cached"
            );
        }
    }

    #[test]
    fn windowed_first_page_past_its_total_is_refused() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher
            .body_overrides
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                0,
                Bytes::from_static(
                    br#"{"num_rows_total":1,"rows":[{"row":{"text":"a"}},{"row":{"text":"b"}}]}"#,
                ),
            );
        let error = run_windowed_page_with_cursor(fetcher, None)
            .expect_err("two first-page rows exceed the reported total of one");
        assert!(
            matches!(&error, DatasetError::Transient(message)
                if message.contains("offset 2") && message.contains("past num_rows_total 1")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn windowed_unknown_total_short_page_that_reports_a_total_continues() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        {
            let mut overrides = fetcher
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let rows: Vec<_> = (0..100)
                .map(|index| {
                    serde_json::json!({"row_idx": index, "row": {"text": format!("row-{index}")}})
                })
                .collect();
            // Page 0 and the 1-row probe both omit `num_rows_total`, leaving the
            // cursor's total unknown.
            overrides.insert(
                0,
                Bytes::from(serde_json::json!({"rows": rows}).to_string()),
            );
            let rows: Vec<_> = (100..140)
                .map(|index| {
                    serde_json::json!({"row_idx": index, "row": {"text": format!("row-{index}")}})
                })
                .collect();
            // Page 100 is short and non-empty, but its own total proves that
            // rows remain after offset 140.
            overrides.insert(
                100,
                Bytes::from(serde_json::json!({"num_rows_total": 250, "rows": rows}).to_string()),
            );
        }
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut rows = Vec::new();
        loop {
            let page = runtime
                .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
                .unwrap();
            if page.is_empty() {
                break;
            }
            rows.extend(page);
        }
        // A short page is not end-of-split when its own total says rows remain:
        // the walk continues from offset 140 rather than stopping after 40 rows.
        assert_rows_are_the_split(&rows, 250);
        let requests: Vec<(usize, usize)> = fetcher
            .requested()
            .iter()
            .map(|url| page_request(url.as_str()))
            .collect();
        assert_eq!(
            requests,
            vec![(0, 100), (0, 1), (100, 100), (140, 100), (240, 10)],
            "the short page advances to its actual end, adopts its total, and the \
             final request asks only for the rows that remain"
        );
    }

    /// Once a page reports a total, the walk owns it — so a later page that
    /// reports a different one is refused instead of being mixed in.
    ///
    /// A walk that started with an unknown total adopts the first total a page
    /// reports and compares every later page against it, so two Viewer
    /// conversions under one revision are never stitched together: rows from
    /// the old split followed by rows from the new one.
    #[test]
    fn windowed_unknown_total_refuses_a_split_size_change_once_a_page_reports_one() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        {
            let mut overrides = fetcher
                .body_overrides
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let rows: Vec<_> = (0..100)
                .map(|index| {
                    serde_json::json!({"row_idx": index, "row": {"text": format!("row-{index}")}})
                })
                .collect();
            // Page 0 and the 1-row probe omit the total, so the walk starts
            // without one.
            overrides.insert(
                0,
                Bytes::from(serde_json::json!({"rows": rows}).to_string()),
            );
            let rows: Vec<_> = (100..200)
                .map(|index| {
                    serde_json::json!({"row_idx": index, "row": {"text": format!("row-{index}")}})
                })
                .collect();
            overrides.insert(
                100,
                Bytes::from(serde_json::json!({"num_rows_total": 250, "rows": rows}).to_string()),
            );
            let rows: Vec<_> = (200..250)
                .map(|index| {
                    serde_json::json!({"row_idx": index, "row": {"text": format!("row-{index}")}})
                })
                .collect();
            // The same revision now reports a different split size.
            overrides.insert(
                200,
                Bytes::from(serde_json::json!({"num_rows_total": 300, "rows": rows}).to_string()),
            );
        }
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut rows = Vec::new();
        let error = loop {
            match runtime.block_on(super::load_public_rows_windowed(&cursor, &config, 100)) {
                Ok(page) => {
                    if page.is_empty() {
                        panic!(
                            "the walk must refuse the changed split size, not finish with {} rows",
                            rows.len()
                        );
                    }
                    rows.extend(page);
                }
                Err(error) => break error,
            }
        };
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("changed the split size")),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            fetcher.cached_entries(),
            0,
            "the refused page must not be persisted under the old total"
        );
        assert_eq!(
            rows.len(),
            200,
            "the walk stops at the page that changed the split, keeping only the rows \
             the first conversion produced"
        );
    }

    /// A zero row cap is known before the walk starts, so it exhausts without
    /// spending a request — and the exhausted cursor stays silent afterwards.
    #[test]
    fn windowed_zero_row_cap_exhausts_without_issuing_a_request() {
        let fetcher = PagedRowsFetcher::new(250);
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: Some(0),
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let first = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        assert!(first.is_empty(), "a zero cap yields no rows: {first:?}");
        assert!(
            fetcher.requests().is_empty(),
            "a zero cap must not request a page: {:?}",
            fetcher.requests()
        );
        assert!(
            fetcher.observations().is_empty(),
            "a zero cap must not even reach the fetcher: {:?}",
            fetcher.observations()
        );
        let second = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .unwrap();
        assert!(
            second.is_empty(),
            "the exhausted cursor stays silent: {second:?}"
        );
        assert!(
            fetcher.requests().is_empty(),
            "the second call must not request a page: {:?}",
            fetcher.requests()
        );
        assert!(
            fetcher.observations().is_empty(),
            "the second call must not reach the fetcher: {:?}",
            fetcher.observations()
        );
    }

    /// With a known total, a short page must replan from where it actually
    /// ended: the speculative offset is dropped, no row is duplicated, and the
    /// walk still reaches the split's last row.
    #[test]
    fn windowed_rest_short_page_with_a_known_total_neither_stalls_nor_duplicates() {
        let fetcher = PagedRowsFetcher::new(250);
        {
            let mut short = fetcher.short_pages.lock().unwrap();
            short.push((0, 40));
            short.push((140, 60));
        }
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut actual = Vec::new();
        for _ in 0..6 {
            let page = runtime
                .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
                .unwrap();
            if page.is_empty() {
                break;
            }
            actual.extend(page.into_iter().map(|row| row.value));
        }
        let expected: Vec<_> = (0..250)
            .map(|index| serde_json::json!({"text": format!("row-{index}")}))
            .collect();
        assert_eq!(actual, expected, "every row exactly once, in order");
        assert_eq!(
            fetcher.requests(),
            vec![(0, 100), (40, 100), (140, 100), (200, 50)],
            "the walk replans from each short page's real end"
        );
    }

    #[test]
    fn windowed_rest_continues_with_info_resolved_coordinates() {
        struct ResolvingFetcher(std::sync::Arc<PagedRowsFetcher>);

        #[async_trait::async_trait]
        impl DatasetFetcher for ResolvingFetcher {
            async fn fetch(
                &self,
                url: &str,
                _cache_key: &str,
                bearer_token: Option<&str>,
            ) -> crate::dataset::Result<Bytes> {
                if url.contains("/info?") {
                    return Ok(Bytes::from(
                        serde_json::json!({"dataset_info": {"default": {"splits": {"train": {}}}}})
                            .to_string(),
                    ));
                }
                assert!(url.contains("config=default") && url.contains("split=train"));
                self.0.fetch_uncached(url, bearer_token, None).await
            }

            async fn fetch_uncached(
                &self,
                url: &str,
                bearer_token: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> crate::dataset::Result<Bytes> {
                self.fetch(url, "", bearer_token).await
            }
        }

        let pages = PagedRowsFetcher::new(7);
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: String::new(),
            split: String::new(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = std::sync::Arc::new(ResolvingFetcher(pages.clone()));
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut actual = Vec::new();
        for _ in 0..5 {
            actual.extend(
                runtime
                    .block_on(super::load_public_rows_windowed(&cursor, &config, 3))
                    .unwrap()
                    .into_iter()
                    .map(|row| row.value),
            );
        }
        let expected: Vec<_> = (0..7)
            .map(|index| serde_json::json!({"text": format!("row-{index}")}))
            .collect();
        assert_eq!(actual, expected);
        assert_eq!(pages.requests(), vec![(0, 3), (3, 3), (6, 1)]);
    }

    #[test]
    fn windowed_route_refuses_a_same_revision_row_count_change() {
        // The windowed continuation must compare the page's `num_rows_total`
        // against the cursor's, or a re-conversion would be accepted and its
        // bytes persisted under the old-total key.
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher.set_offset_total(100, 300);
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let cursor = std::sync::Mutex::new(None);
        let first = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .expect("the first window succeeds");
        assert_eq!(first.len(), 100);
        let error = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .expect_err("a same-revision row-count change is refused");
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("changed the split size")),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            fetcher.cached_entries(),
            0,
            "the mismatched windowed page must not be persisted"
        );
    }

    #[test]
    fn optional_page_cache_does_not_swallow_non_io_failures() {
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher
            .reject_persist
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let mut config = LoadConfig::new(DatasetSource::Bytes(Bytes::new()));
        config.fetcher = fetcher;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let error = runtime
            .block_on(super::persist_rows_page_cache(&config, "key", b"page"))
            .expect_err("only optional-storage I/O errors may be ignored");
        assert!(
            matches!(error, DatasetError::Validation(message) if message == "fixture cache refusal")
        );
    }

    #[test]
    fn cache_write_io_failure_preserves_bulk_and_windowed_rows() {
        for windowed in [false, true] {
            let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
            fetcher
                .fail_persist
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let mut config = LoadConfig::new(DatasetSource::HuggingFace {
                dataset: "org/ds".into(),
                config: "default".into(),
                split: "train".into(),
                max_rows: None,
                revision: None,
            });
            config.fetcher = fetcher.clone();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let rows = if windowed {
                let cursor = std::sync::Mutex::new(None);
                let mut rows = Vec::new();
                while rows.len() < 250 {
                    let page = runtime
                        .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
                        .expect("cache storage must not fail the windowed load");
                    assert!(!page.is_empty(), "the walk must reach all 250 rows");
                    rows.extend(page);
                }
                rows
            } else {
                runtime
                    .block_on(super::load_hugging_face_rows(
                        &config,
                        "org/ds",
                        "default",
                        "train",
                        None,
                        WireRetention::Retain,
                        None,
                        RowValueDecode::Build,
                    ))
                    .expect("cache storage must not change the bulk acquisition route")
            };
            if windowed {
                assert_eq!(rows.len(), 250);
                for (index, row) in rows.iter().enumerate() {
                    assert_eq!(row.value["text"], format!("row-{index}"));
                    assert_eq!(row.origin, RowOrigin::Inline { index });
                }
            } else {
                assert_rows_are_the_split(&rows, 250);
            }
            assert_eq!(fetcher.network(), 3);
            assert_eq!(fetcher.cached_entries(), 0);
            assert!(
                fetcher.requested().iter().all(|url| url.contains("/rows")),
                "cache storage failure must not select repository artifacts: {:?}",
                fetcher.requested()
            );
        }
    }

    #[test]
    fn a_revision_change_refusal_does_not_fall_back_to_revision_artifacts() {
        // A revision-change refusal is retryable, not a signal to take the
        // Parquet fallback (which changes the artifact).
        let fetcher = RevisionedRowsFetcher::new(250, Some("rev-1"));
        fetcher.set_offset_revision(100, Some("rev-2"));
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let error = runtime
            .block_on(super::load_hugging_face_rows(
                &config,
                "org/ds",
                "default",
                "train",
                None,
                WireRetention::Retain,
                None,
                RowValueDecode::Build,
            ))
            .expect_err("a revision change is refused");
        assert!(
            matches!(&error, DatasetError::Transient(message) if message.contains("changed revision mid-walk")),
            "unexpected error: {error:?}"
        );
        assert!(
            fetcher.requested().iter().all(|url| url.contains("/rows")),
            "the revision fallback must not run: {:?}",
            fetcher.requested()
        );
    }

    #[test]
    fn cache_disable_diagnostics_explain_missing_revision_and_expiry_like_text() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::cache_disable_diagnostics_explain_missing_revision_and_expiry_like_text"
            ),
            &[],
        ) {
            return;
        }
        let writer = aiperf_test_support::tracing_capture::CaptureWriter::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(writer.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::DEBUG)
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let missing = RevisionedRowsFetcher::new(250, None);
            assert_rows_are_the_split(
                &load_paged_rows(missing, None, RowsPageDecode::Fused).unwrap(),
                250,
            );
            // The detector is intentionally conservative even for plain text.
            assert!(!super::page_is_cacheable(
                br#"{"text":"quoted https://example.invalid/?Expires=2000000000&secret=sentinel"}"#
            ));
        });
        let logs = writer.contents();
        assert!(logs.contains("missing_x_revision"), "{logs}");
        assert!(logs.contains("expiry_query_marker"), "{logs}");
        assert!(logs.contains("including text"), "{logs}");
        assert!(!logs.contains("sentinel"), "content must not leak: {logs}");
        assert!(
            !logs.contains("example.invalid"),
            "URLs must not leak: {logs}"
        );
    }

    #[test]
    fn page_is_cacheable_requires_a_query_parameter_expiry() {
        // A signed asset URL in query-parameter position disables caching.
        assert!(!super::page_is_cacheable(
            br#"{"src":"https://cdn.example/x.png?Expires=2000000000&Signature=a"}"#
        ));
        assert!(!super::page_is_cacheable(
            br#"{"src":"https://cdn.example/x.png?a=1&Expires=2000000000"}"#
        ));
        // `&X-Amz-Expires=` is a duration, not an absolute expiry: the
        // `Expires=` is preceded by `-`, not `?`/`&`.
        assert!(super::page_is_cacheable(
            br#"{"src":"https://s3.example/x?X-Amz-Expires=60"}"#
        ));
        // A bare mention in prose is not a signed URL.
        assert!(super::page_is_cacheable(
            br#"{"note":"Expires=1000000000"}"#
        ));
        // An unreadable signature lifetime must not make a page cacheable.
        for expiry in [
            "",
            "soon",
            "-1",
            "+1",
            "999999999999999999999",
            "2000000000tail",
        ] {
            let body = format!("{{\"src\":\"https://cdn.example/x.png?Expires={expiry}\"}}");
            assert!(!super::page_is_cacheable(body.as_bytes()), "{expiry:?}");
        }
    }

    #[test]
    fn page_plan_follows_the_serial_length_formula() {
        assert_eq!(
            super::plan_rows_pages(0, 250, None, 8),
            vec![(0, 100), (100, 100), (200, 100)]
        );
        assert_eq!(
            super::plan_rows_pages(0, 250, Some(150), 8),
            vec![(0, 100), (100, 50)]
        );
        assert_eq!(super::plan_rows_pages(0, 250, Some(50), 8), vec![(0, 50)]);
        // An unknown total plans exactly one page: `num_rows_total` is only
        // learned from a page.
        assert_eq!(
            super::plan_rows_pages(0, usize::MAX, None, 1),
            vec![(0, 100)]
        );
        assert_eq!(
            super::plan_rows_pages(250, 250, None, 8),
            Vec::<(usize, usize)>::new()
        );
    }

    /// Both decoders must produce the serial loop's rows, in the serial loop's
    /// order, from the same page requests.
    #[test]
    fn bulk_rows_load_matches_the_serial_order_across_pages() {
        for decode in [RowsPageDecode::Fused, RowsPageDecode::ThreePass] {
            let fetcher = PagedRowsFetcher::new(250);
            let rows = load_paged_rows(fetcher.clone(), None, decode).unwrap();
            assert_rows_are_the_split(&rows, 250);
            assert_eq!(
                fetcher.requests(),
                vec![(0, 100), (100, 100), (200, 100)],
                "every page is requested once, in offset order"
            );
        }
    }

    /// The `max_rows` cap keeps the serial loop's page lengths: the last page
    /// asks only for the rows the cap still allows.
    #[test]
    fn bulk_rows_load_honours_the_row_cap_across_pages() {
        let fetcher = PagedRowsFetcher::new(250);
        let rows = load_paged_rows(fetcher.clone(), Some(150), RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&rows, 150);
        assert_eq!(fetcher.requests(), vec![(0, 100), (100, 50)]);

        let fetcher = PagedRowsFetcher::new(250);
        let rows = load_paged_rows(fetcher.clone(), Some(50), RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&rows, 50);
        assert_eq!(
            fetcher.requests(),
            vec![(0, 50)],
            "a cap inside one page is a single request"
        );
    }

    /// Pages are fetched concurrently, and never more than the bound.
    #[test]
    fn bulk_rows_load_keeps_pages_in_flight_up_to_the_bound() {
        // Ten pages: the first is fetched alone to learn `num_rows_total`, then
        // the remaining nine fill the window.
        let fetcher = PagedRowsFetcher::new(1000);
        let rows = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&rows, 1000);
        let observed = fetcher.max_in_flight();
        assert!(
            observed > 1,
            "pages must be fetched concurrently, observed {observed} in flight"
        );
        assert!(
            observed <= ROWS_PAGE_CONCURRENCY,
            "concurrency must stay bounded by {ROWS_PAGE_CONCURRENCY}, observed {observed}"
        );
        // Ten pages is enough to fill the window after the first page, so the
        // real fan-out width — not just "more than one" — is exercised.
        assert_eq!(
            observed, ROWS_PAGE_CONCURRENCY,
            "a ten-page split must reach the full {ROWS_PAGE_CONCURRENCY}-wide window"
        );
    }

    /// A page that serves fewer rows than requested moves the next offset, so
    /// the loader must replan from where the page actually ended instead of
    /// keeping the speculative plan.
    #[test]
    fn bulk_rows_load_replans_after_a_short_page() {
        let fetcher = PagedRowsFetcher::new(250);
        fetcher.short_pages.lock().unwrap().push((100, 60));
        let rows = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&rows, 250);
        assert_eq!(
            fetcher.requests(),
            vec![(0, 100), (100, 100), (200, 100), (160, 100)],
            "the page after a short page starts where it ended, and the \
             speculative pages after it are dropped"
        );
    }

    /// A failure must be attributed to the earliest page in offset order, not
    /// to whichever concurrent request happened to finish first.
    #[test]
    fn bulk_rows_load_reports_the_first_page_error_in_offset_order() {
        let fetcher = PagedRowsFetcher::new(1000);
        fetcher
            .fail_pages
            .lock()
            .unwrap()
            .extend([400_usize, 100_usize]);
        let error = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap_err();
        assert!(
            error.to_string().contains("page 100 failed"),
            "the earliest failing page must be the one reported, got {error}"
        );
    }

    /// A `429` must not poison the batch: the page is retried and the load
    /// finishes. The quiet wait that clears the Viewer's throttle is only
    /// silent when nothing else is in flight, so the loader quiesces the batch
    /// and then continues one page at a time.
    #[test]
    fn bulk_rows_load_recovers_from_a_throttled_page_and_continues_serially() {
        let fetcher = PagedRowsFetcher::new(250);
        fetcher.throttled_once.lock().unwrap().push(100);
        let rows = load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused).unwrap();
        assert_rows_are_the_split(&rows, 250);
        assert_eq!(fetcher.throttles(), 1, "exactly one page was throttled");
        assert_eq!(
            fetcher
                .requests()
                .iter()
                .filter(|&&(offset, _)| offset == 100)
                .count(),
            2,
            "the throttled page is retried once: {:?}",
            fetcher.requests()
        );
    }

    /// A short page must not hide a throttle reported by a later page of the
    /// same settled batch. The batch is latched serial before it is consumed,
    /// the quiet wait runs before the next request, and the rest of the load
    /// proceeds one page at a time.
    #[test]
    fn bulk_rows_load_latches_a_throttle_hidden_behind_a_short_page() {
        let fetcher = PagedRowsFetcher::new(1000);
        // Offset 100 serves 60 rows, so assembly replans from 160 and never
        // consumes the speculative page at 200 — the one that is throttled.
        fetcher.short_pages.lock().unwrap().push((100, 60));
        fetcher.throttled_once.lock().unwrap().push(200);
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused)
        });
        let rows = result.unwrap();
        assert_rows_are_the_split(&rows, 1000);
        assert_eq!(fetcher.throttles(), 1, "the speculative page was throttled");
        assert!(
            logs.contains("waiting quietly before the next page"),
            "the quiet wait must run before the next batch, captured: {logs:?}"
        );
        // The batch really was concurrent, so the serial tail below is a
        // property of the latch and not of a batch that was serial anyway.
        assert!(
            fetcher.max_in_flight() > 1,
            "the speculative batch must be concurrent, observed {} in flight",
            fetcher.max_in_flight()
        );
        // The short page ends at 160; the replan starts there and every request
        // from that point on is issued alone. Without the latch the loader
        // would re-enter concurrency and see more than one in flight.
        let observations = fetcher.observations();
        let replan_start = observations
            .iter()
            .position(|&(offset, _)| offset == 160)
            .expect("the replan starts at 160");
        for &(offset, in_flight) in &observations[replan_start..] {
            assert_eq!(
                in_flight, 1,
                "page {offset} must be fetched serially, saw {in_flight} in flight"
            );
        }
        // The speculative throttled page is requested once and discarded, not
        // retried: the replan from 160 supersedes it.
        assert_eq!(
            fetcher
                .requests()
                .iter()
                .filter(|&&(offset, _)| offset == 200)
                .count(),
            1,
            "the speculative throttled page is requested once: {:?}",
            fetcher.requests()
        );
    }

    /// A page that stays throttled must receive exactly ONE quiet wait, not two.
    ///
    /// An earlier throttle latches the load serial, so the page at the replan
    /// offset is fetched with `RowsPageFetch::QuietWait`, which already waits
    /// quietly and retries once inside the fetch. A `429` that survives that
    /// retry is exhausted: the outer handler must surface it rather than enter
    /// `AfterThrottle` and wait a second time. The wait count is asserted from
    /// the quiet-wait log lines, one per wait, and cross-checked by the request
    /// count (one initial request plus exactly one retry).
    #[test]
    fn bulk_rows_load_waits_once_for_a_persistently_throttled_serial_page() {
        let fetcher = PagedRowsFetcher::new(1000);
        // Offset 100 serves 60 rows, so assembly replans from 160 and drops the
        // speculative page at 200. That page's single `429` latches serial.
        fetcher.short_pages.lock().unwrap().push((100, 60));
        fetcher.throttled_once.lock().unwrap().push(200);
        // The page the replan actually requests never recovers.
        fetcher.throttle_always.lock().unwrap().push(160);
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            load_paged_rows(fetcher.clone(), None, RowsPageDecode::Fused)
        });
        assert!(
            result.is_err(),
            "a persistent 429 must fall back, got {result:?}"
        );
        // One wait for the latched speculative throttle, and exactly one for the
        // persistently throttled page. A second wait for the latter would add a
        // second "before one retry" line.
        assert_eq!(
            logs.matches("waiting quietly before one retry").count(),
            1,
            "the persistent page must wait exactly once, captured: {logs:?}"
        );
        assert_eq!(
            logs.matches("waiting quietly before the next page").count(),
            1,
            "the latched batch waits once before the replan, captured: {logs:?}"
        );
        assert_eq!(
            fetcher
                .requests()
                .iter()
                .filter(|&&(offset, _)| offset == 160)
                .count(),
            2,
            "one initial request plus exactly one retry: {:?}",
            fetcher.requests()
        );
    }
}

#[cfg(test)]
mod prefix_tests {
    use super::{PrefixScan, is_whole_document_json_url, prefix_document, rows_from_public_bytes};
    use crate::dataset::loader::WireRetention;
    use bytes::Bytes;

    fn complete(scan: PrefixScan) -> Bytes {
        match scan {
            PrefixScan::Complete(document) => document,
            PrefixScan::NeedMore { .. } => panic!("expected a complete document, got NeedMore"),
            PrefixScan::NotAnArray => panic!("expected a complete document, got NotAnArray"),
        }
    }

    /// A prefix cut at the cap is a valid array whose rows are the same rows the
    /// whole-document read produces for that cap.
    #[test]
    fn a_capped_prefix_yields_the_same_rows_as_the_whole_document() {
        let body = Bytes::from_static(
            b"[\n  {\"id\": \"a\", \"v\": [1, 2]},\n  {\"id\": \"b, \\\"]\"},\n  {\"id\": \"c\"}\n]",
        );
        let whole = rows_from_public_bytes(&body, "t.json", WireRetention::Retain, None).unwrap();
        assert_eq!(whole.len(), 3);

        let cut = complete(prefix_document(&body, 2));
        assert_eq!(
            cut.as_ref(),
            b"[\n  {\"id\": \"a\", \"v\": [1, 2]},\n  {\"id\": \"b, \\\"]\"}]"
        );
        let rows = rows_from_public_bytes(&cut, "t.json", WireRetention::Retain, None).unwrap();
        assert_eq!(rows.len(), 2);
        for (prefix_row, whole_row) in rows.iter().zip(whole.iter()) {
            assert_eq!(prefix_row.wire, whole_row.wire);
            assert_eq!(prefix_row.value, whole_row.value);
        }
    }

    /// A cap at or past the element count returns the whole array untouched.
    #[test]
    fn a_cap_past_the_end_returns_the_whole_array() {
        let body = Bytes::from_static(b" [ 1 , 2 ] ");
        let cut = complete(prefix_document(&body, 10));
        assert_eq!(cut.as_ref(), b" [ 1 , 2 ]");
    }

    /// A prefix that ends inside an element asks for a wider window.
    #[test]
    fn a_prefix_ending_inside_an_element_needs_more() {
        let body = Bytes::from_static(b"[{\"id\": \"a\"}, {\"id\": \"b\"");
        assert!(matches!(
            prefix_document(&body, 2),
            PrefixScan::NeedMore {
                complete_elements: 1
            }
        ));
        // The first element alone is complete, so a cap of one still cuts.
        assert_eq!(
            complete(prefix_document(&body, 1)).as_ref(),
            b"[{\"id\": \"a\"}]"
        );
    }

    /// A non-array representation is never cut.
    #[test]
    fn a_non_array_representation_is_not_cut() {
        assert!(matches!(
            prefix_document(b"{\"data\": [1, 2]}", 1),
            PrefixScan::NotAnArray
        ));
        assert!(matches!(
            prefix_document(b"{\"a\": 1}\n{\"a\": 2}\n", 1),
            PrefixScan::NotAnArray
        ));
    }

    /// A malformed element before the cap still fails, at the same position the
    /// whole-document read reports.
    #[test]
    fn a_malformed_element_before_the_cap_fails_at_the_same_position() {
        let body =
            Bytes::from_static(b"[{\"id\": \"a\"}, {\"bad\": }, {\"id\": \"c\"}, {\"id\": \"d\"}]");
        let cut = complete(prefix_document(&body, 3));
        assert_eq!(
            cut.as_ref(),
            b"[{\"id\": \"a\"}, {\"bad\": }, {\"id\": \"c\"}]"
        );
        let whole_error = rows_from_public_bytes(&body, "t.json", WireRetention::Release, None)
            .unwrap_err()
            .to_string();
        let prefix_error = rows_from_public_bytes(&cut, "t.json", WireRetention::Release, None)
            .unwrap_err()
            .to_string();
        assert_eq!(prefix_error, whole_error);
    }

    /// A malformed element after the cap is never read, so the capped prefix
    /// succeeds where the whole-document read fails. This is the error-precedence
    /// change the prefix route accepts.
    #[test]
    fn a_malformed_element_after_the_cap_is_never_read() {
        let body =
            Bytes::from_static(b"[{\"id\": \"a\"}, {\"id\": \"b\"}, {\"bad\": }, {\"id\": \"d\"}]");
        let cut = complete(prefix_document(&body, 2));
        assert!(rows_from_public_bytes(&cut, "t.json", WireRetention::Release, None).is_ok());
        assert!(rows_from_public_bytes(&body, "t.json", WireRetention::Release, None).is_err());
    }

    /// Only a `.json` URL takes the prefix route.
    #[test]
    fn only_json_urls_are_prefix_eligible() {
        assert!(is_whole_document_json_url(
            "https://huggingface.co/datasets/x/resolve/main/a.json"
        ));
        assert!(is_whole_document_json_url(
            "https://example.invalid/a.JSON?x=1"
        ));
        assert!(!is_whole_document_json_url(
            "https://example.invalid/a.jsonl"
        ));
        assert!(!is_whole_document_json_url("https://example.invalid/a"));
    }
}

#[cfg(test)]
mod hf_route_selector_tests {
    use super::*;
    use crate::dataset::DatasetFetcher;
    use aiperf_core::env::hf_route::HfRoute;
    use std::sync::{Arc, Mutex};

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    /// Serves both acquisition routes and records every URL it was asked for,
    /// so a test proves which route ran rather than inferring it from content.
    struct RouteFetcher {
        requested: Mutex<Vec<String>>,
        viewer_unavailable: bool,
        revision_unavailable: bool,
    }

    impl RouteFetcher {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                requested: Mutex::new(Vec::new()),
                viewer_unavailable: false,
                revision_unavailable: false,
            })
        }

        fn requested(&self) -> Vec<String> {
            self.requested
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }

        fn hit(&self, needle: &str) -> bool {
            self.requested().iter().any(|url| url.contains(needle))
        }
    }

    #[async_trait::async_trait]
    impl DatasetFetcher for RouteFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<Bytes> {
            self.requested
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_owned());
            if url.contains("/api/datasets/") {
                if self.revision_unavailable {
                    return Err(DatasetError::HttpStatus {
                        status: 404,
                        message: String::new(),
                        error_code: None,
                        error_type: "HttpError".to_owned(),
                        public_message: None,
                    });
                }
                return Ok(Bytes::from(
                    serde_json::json!({
                        "sha": COMMIT,
                        "siblings": [{ "rfilename": "data/train.jsonl" }],
                    })
                    .to_string(),
                ));
            }
            if url.contains("/info?") {
                return Ok(Bytes::from(
                    serde_json::json!({
                        "dataset_info": { "default": { "splits": { "train": {} } } },
                    })
                    .to_string(),
                ));
            }
            if url.contains("/rows") {
                if self.viewer_unavailable {
                    return Err(DatasetError::Validation(
                        "fixture Viewer unavailable".into(),
                    ));
                }
                return Ok(Bytes::from(
                    serde_json::json!({
                        "num_rows_total": 1,
                        "rows": [{ "row": { "id": 1, "text": "viewer row" } }],
                    })
                    .to_string(),
                ));
            }
            if url.ends_with("data/train.jsonl") {
                return Ok(Bytes::from("{\"id\":2,\"text\":\"artifact row\"}\n"));
            }
            Err(DatasetError::Validation(format!("unexpected url {url}")))
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<Bytes> {
            self.fetch(url, url, bearer_token).await
        }
    }

    #[test]
    fn info_resolution_uses_injected_endpoint_and_fresh_transport_on_every_load() {
        struct UncachedInfoOnly {
            calls: std::sync::atomic::AtomicUsize,
        }

        #[async_trait::async_trait]
        impl DatasetFetcher for UncachedInfoOnly {
            async fn fetch(
                &self,
                _url: &str,
                _cache_key: &str,
                _bearer_token: Option<&str>,
            ) -> crate::dataset::Result<Bytes> {
                panic!("Viewer /info must not use the persistent cache")
            }

            async fn fetch_uncached(
                &self,
                url: &str,
                _bearer_token: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> crate::dataset::Result<Bytes> {
                assert!(
                    url.starts_with("https://datasets-server.mirror.example/info?"),
                    "the load must use its injected endpoint: {url}"
                );
                self.calls
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(Bytes::from(
                    serde_json::json!({
                        "dataset_info": { "default": { "splits": { "train": {} } } },
                    })
                    .to_string(),
                ))
            }
        }

        let fetcher = Arc::new(UncachedInfoOnly {
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: String::new(),
            split: String::new(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher.clone();
        config.acquisition = crate::dataset::loader::AcquisitionPolicy::Network {
            hf_endpoint: "https://mirror.example".to_owned(),
            remote_cache_dir: None,
            ambient_netrc: true,
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime
            .block_on(async {
                resolve_hf_coordinates(&config, "org/ds", "", "").await?;
                resolve_hf_coordinates(&config, "org/ds", "", "").await
            })
            .unwrap();
        assert_eq!(fetcher.calls.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    /// One unpinned-or-pinned source under a selected route. `options` carries
    /// the format's media-column declaration for the `auto` cases.
    fn route_config(
        route: HfRoute,
        revision: Option<&str>,
        options: serde_json::Map<String, Value>,
    ) -> (LoadConfig, Arc<RouteFetcher>) {
        let fetcher = RouteFetcher::new();
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: revision.map(str::to_owned),
        });
        config.fetcher = fetcher.clone();
        config.hf_route = route;
        config.options = options;
        (config, fetcher)
    }

    fn load(config: &LoadConfig) -> Result<Vec<RawRow>> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(super::load_public_rows(config))
    }

    /// One source with explicit coordinates, so a test can leave them empty and
    /// exercise the Viewer's `/info` resolution.
    fn route_config_with_coordinates(
        route: HfRoute,
        revision: Option<&str>,
        subset: &str,
        split: &str,
    ) -> (LoadConfig, Arc<RouteFetcher>) {
        let fetcher = RouteFetcher::new();
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: subset.into(),
            split: split.into(),
            max_rows: None,
            revision: revision.map(str::to_owned),
        });
        config.fetcher = fetcher.clone();
        config.hf_route = route;
        (config, fetcher)
    }

    fn row_text(rows: &[RawRow]) -> String {
        rows[0]
            .value
            .get("text")
            .and_then(Value::as_str)
            .expect("the fixture row carries a text member")
            .to_owned()
    }

    /// The default is the Viewer: an unpinned source pages `/rows` and never
    /// touches the repository artifacts.
    #[test]
    fn default_route_is_viewer_for_an_unpinned_source() {
        let (config, fetcher) = route_config(HfRoute::Viewer, None, serde_json::Map::new());
        let rows = load(&config).expect("the viewer page loads");

        assert_eq!(row_text(&rows), "viewer row");
        assert!(fetcher.hit("/rows"), "{:?}", fetcher.requested());
        assert!(
            !fetcher.hit("/api/datasets/"),
            "the default must not read repository artifacts: {:?}",
            fetcher.requested()
        );
    }

    /// A configured revision still reads the artifacts under the default
    /// route, which is the pre-selector behaviour.
    #[test]
    fn default_route_honours_a_configured_revision() {
        let (config, fetcher) = route_config(HfRoute::Viewer, Some("rev"), serde_json::Map::new());
        let rows = load(&config).expect("the pinned artifact loads");

        assert_eq!(row_text(&rows), "artifact row");
        assert!(fetcher.hit("/api/datasets/"), "{:?}", fetcher.requested());
        assert!(
            fetcher.hit("/api/datasets/org/ds/revision/rev"),
            "the configured revision must appear in the artifact path: {:?}",
            fetcher.requested()
        );
        assert!(
            !fetcher.hit("/rows"),
            "a pinned revision must not page the Viewer: {:?}",
            fetcher.requested()
        );
    }

    /// `artifact` reads the pinned repository files for a pinned key.
    #[test]
    fn artifact_route_reads_the_pinned_repository_files() {
        let (config, fetcher) =
            route_config(HfRoute::Artifact, Some("rev"), serde_json::Map::new());
        let rows = load(&config).expect("the pinned artifact loads");

        assert_eq!(row_text(&rows), "artifact row");
        assert!(fetcher.hit("/api/datasets/"), "{:?}", fetcher.requested());
        assert!(
            fetcher.hit("/api/datasets/org/ds/revision/rev"),
            "the configured revision must appear in the artifact path: {:?}",
            fetcher.requested()
        );
        assert!(
            !fetcher.hit("/rows"),
            "the artifact route must not page the Viewer: {:?}",
            fetcher.requested()
        );
    }

    /// `artifact` on an unpinned source fails closed before any fetch, naming
    /// the variable and the missing pin rather than falling back to the Viewer.
    #[test]
    fn artifact_route_on_an_unpinned_source_fails_closed() {
        let (config, fetcher) = route_config(HfRoute::Artifact, None, serde_json::Map::new());
        let error = load(&config).expect_err("an unpinned artifact source must be refused");

        let text = error.to_string();
        assert!(
            text.contains("AIPERF_DATASET_HF_ROUTE=artifact"),
            "the error must name the selected route: {text}"
        );
        assert!(
            text.contains("pinned revision"),
            "the error must name the missing pin: {text}"
        );
        assert!(
            text.contains("org/ds") && text.contains("default") && text.contains("train"),
            "the error must name the dataset coordinates: {text}"
        );
        assert!(
            fetcher.requested().is_empty(),
            "the failure must precede every fetch: {:?}",
            fetcher.requested()
        );
    }

    /// An unavailable pin fails loudly and names the pin it could not resolve.
    ///
    /// The commit-pinned route has no Viewer fallback, so the origin's reply is
    /// the user's entire diagnostic. A catalog-pinned key therefore has to name
    /// the repository and revision it tried — and the `404` has to stay a
    /// `HttpStatus` with that status, because callers classify a definite
    /// answer separately from a transient failure.
    #[test]
    fn an_unavailable_pin_names_its_coordinates_and_keeps_the_http_status() {
        struct GoneFetcher;

        #[async_trait::async_trait]
        impl DatasetFetcher for GoneFetcher {
            async fn fetch(
                &self,
                _url: &str,
                _cache_key: &str,
                _bearer_token: Option<&str>,
            ) -> crate::dataset::Result<Bytes> {
                Err(DatasetError::HttpStatus {
                    status: 404,
                    message: String::new(),
                    error_code: None,
                    error_type: "HttpError".to_owned(),
                    public_message: None,
                })
            }

            async fn fetch_uncached(
                &self,
                url: &str,
                bearer_token: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> crate::dataset::Result<Bytes> {
                self.fetch(url, url, bearer_token).await
            }
        }

        let (mut config, _) = route_config(HfRoute::Artifact, Some(COMMIT), serde_json::Map::new());
        config.fetcher = Arc::new(GoneFetcher);
        let error = load(&config).expect_err("an unavailable pin must fail");

        assert!(
            matches!(error, DatasetError::HttpStatus { status: 404, .. }),
            "a definite 404 must keep its variant and status: {error:?}"
        );
        let text = error.to_string();
        assert!(
            text.contains(format!("pinned revision org/ds@{COMMIT}").as_str()),
            "the error must name the pin the user's key selected: {text}"
        );
    }

    /// A failed unpinned fallback reports no pin.
    ///
    /// The Viewer→artifact fallback reads `main` because the source configured
    /// no revision at all, so its failure must name the coordinates without
    /// calling them a pin: `pinned revision org/ds@main` would assert a pin the
    /// user never set — worse than the silent failure it replaced.
    #[test]
    fn an_unpinned_fallback_failure_does_not_claim_a_pin() {
        let (mut config, _) = route_config(HfRoute::Viewer, None, serde_json::Map::new());
        let fetcher = Arc::new(RouteFetcher {
            requested: Mutex::new(Vec::new()),
            viewer_unavailable: true,
            revision_unavailable: true,
        });
        config.fetcher = fetcher.clone();
        let error = load(&config).expect_err("both acquisitions fail");

        let text = error.to_string();
        // `unpinned revision` contains `pinned revision` as a substring, so the
        // negation is removed before looking for a pin claim.
        let claims_a_pin = text
            .replace("unpinned revision", "")
            .contains("pinned revision");
        assert!(
            !claims_a_pin,
            "a source with no pin must not report one: {text}"
        );
        assert!(
            text.contains("unpinned revision org/ds@main"),
            "the failure must still name what it read: {text}"
        );
        assert!(
            fetcher.hit("/api/datasets/org/ds/revision/main"),
            "the unpinned fallback reads `main`: {:?}",
            fetcher.requested()
        );
    }

    /// `auto` selects the artifacts for a text-only format with no media
    /// column, even when the source is unpinned (it reads `main`).
    #[test]
    fn auto_route_selects_artifacts_for_a_text_only_format() {
        let (config, fetcher) = route_config(HfRoute::Auto, None, serde_json::Map::new());
        let rows = load(&config).expect("the text-only artifact loads");

        assert_eq!(row_text(&rows), "artifact row");
        assert!(fetcher.hit("/api/datasets/"), "{:?}", fetcher.requested());
        assert!(
            fetcher.hit("/api/datasets/org/ds/revision/main"),
            "the unpinned auto route must resolve `main`: {:?}",
            fetcher.requested()
        );
        assert!(
            !fetcher.hit("/rows"),
            "auto must not page the Viewer for a text-only format: {:?}",
            fetcher.requested()
        );
    }

    /// `auto` keeps a media corpus on the Viewer: the artifact route inlines
    /// media as base64 `data:` URLs, so it is never selected automatically.
    #[test]
    fn auto_route_keeps_a_media_format_on_the_viewer() {
        for column in ["image_column", "video_column", "audio_column"] {
            let mut options = serde_json::Map::new();
            options.insert(column.to_owned(), Value::String("media".into()));
            let (config, fetcher) = route_config(HfRoute::Auto, None, options);
            let rows = load(&config).expect("the viewer page loads");

            assert_eq!(row_text(&rows), "viewer row", "{column}");
            assert!(fetcher.hit("/rows"), "{column}: {:?}", fetcher.requested());
            assert!(
                !fetcher.hit("/api/datasets/"),
                "auto must not select the artifact route for a {column} corpus: {:?}",
                fetcher.requested()
            );
        }
    }

    /// A format that defaults its media column declares media even when the
    /// authored options omit it (`hf_asr`'s `audio_column`, `mmvu`'s
    /// `video_column`), so `auto` keeps it on the Viewer.
    #[test]
    fn auto_route_honours_a_format_declared_media_column() {
        let (mut config, fetcher) = route_config(HfRoute::Auto, None, serde_json::Map::new());
        config.hf_format_declares_media = true;
        let rows = load(&config).expect("the viewer page loads");

        assert_eq!(row_text(&rows), "viewer row");
        assert!(fetcher.hit("/rows"), "{:?}", fetcher.requested());
        assert!(
            !fetcher.hit("/api/datasets/"),
            "auto must not select the artifact route for a format that declares media: {:?}",
            fetcher.requested()
        );
    }

    /// A configured revision on a media corpus still reads the artifacts under
    /// `auto`: the pin selected that route, not `auto`.
    #[test]
    fn auto_route_honours_a_pinned_media_corpus() {
        let mut options = serde_json::Map::new();
        options.insert("image_column".to_owned(), Value::String("media".into()));
        let (config, fetcher) = route_config(HfRoute::Auto, Some("rev"), options);
        let rows = load(&config).expect("the pinned artifact loads");

        assert_eq!(row_text(&rows), "artifact row");
        assert!(fetcher.hit("/api/datasets/"), "{:?}", fetcher.requested());
        assert!(
            !fetcher.hit("/rows"),
            "a pin must keep the artifact route even for a media corpus: {:?}",
            fetcher.requested()
        );
    }

    /// `auto` falls back to the Viewer when the source names no coordinates:
    /// the artifact route needs a concrete config/split, while the Viewer
    /// resolves them from `/info`. `auto` must never fail where `viewer`
    /// succeeds.
    #[test]
    fn auto_route_falls_back_to_viewer_when_coordinates_are_unresolved() {
        let (config, fetcher) = route_config_with_coordinates(HfRoute::Auto, None, "", "");
        let rows = load(&config).expect("the viewer resolves the coordinates");

        assert_eq!(row_text(&rows), "viewer row");
        assert!(fetcher.hit("/info?"), "{:?}", fetcher.requested());
        assert!(fetcher.hit("/rows"), "{:?}", fetcher.requested());
        assert!(
            !fetcher.hit("/api/datasets/"),
            "an unresolved source must not take the artifact route: {:?}",
            fetcher.requested()
        );
    }

    #[test]
    fn windowed_viewer_fallback_reads_once_then_stays_exhausted() {
        let (mut config, _) = route_config(HfRoute::Viewer, None, serde_json::Map::new());
        let fetcher = Arc::new(RouteFetcher {
            requested: Mutex::new(Vec::new()),
            viewer_unavailable: true,
            revision_unavailable: false,
        });
        config.fetcher = fetcher.clone();
        config.max_rows = Some(1);
        let cursor = Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let rows = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 10))
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(row_text(&rows), "artifact row");
        let requests = fetcher.requested().len();
        for _ in 0..2 {
            assert!(
                runtime
                    .block_on(super::load_public_rows_windowed(&cursor, &config, 10))
                    .unwrap()
                    .is_empty()
            );
        }
        assert_eq!(fetcher.requested().len(), requests);
    }

    /// The windowed path reads an artifact-routed source once and then reports
    /// exhaustion, so a windowed composer terminates instead of re-reading the
    /// same rows forever.
    #[test]
    fn windowed_artifact_route_reads_once_then_exhausts() {
        let (config, fetcher) =
            route_config(HfRoute::Artifact, Some("rev"), serde_json::Map::new());
        let cursor = std::sync::Mutex::new(None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let first = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .expect("the pinned artifact loads");
        assert_eq!(first.len(), 1);
        assert_eq!(row_text(&first), "artifact row");

        let second = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .expect("an exhausted window is not an error");
        assert!(
            second.is_empty(),
            "the artifact route must exhaust after one window"
        );
        // `Exhausted` is sticky: a third call must not re-read the split.
        let requests_after_second = fetcher.requested().len();
        let third = runtime
            .block_on(super::load_public_rows_windowed(&cursor, &config, 100))
            .expect("an exhausted window is not an error");
        assert!(
            third.is_empty(),
            "an exhausted cursor must stay exhausted on every later call"
        );
        assert_eq!(
            fetcher.requested().len(),
            requests_after_second,
            "the third call must not fetch anything: {:?}",
            fetcher.requested()
        );
        assert!(fetcher.hit("/api/datasets/"), "{:?}", fetcher.requested());
    }
}

#[cfg(test)]
mod cached_handle_tests {
    use super::*;

    const PUBLIC_ENDPOINT: &str = "https://huggingface.co";

    fn opened_shard(body: &[u8]) -> (tempfile::TempDir, std::fs::File, u64, std::path::PathBuf) {
        const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
        let root = tempfile::tempdir().unwrap();
        let hub = root.path().join("hub");
        let fetcher = crate::dataset::fetch::HttpDatasetFetcher::new(root.path().join("http"));
        let path = hub
            .join("datasets--org--corpus/snapshots")
            .join(COMMIT)
            .join("train.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        fetcher.seed_cache_entry(
            &revision_cache_key(PUBLIC_ENDPOINT, "org/corpus", COMMIT).unwrap(),
            serde_json::json!({"sha": COMMIT, "siblings": [{"rfilename": "train.json", "size": body.len()}]}).to_string().as_bytes(),
        ).unwrap();
        let source = DatasetSource::HuggingFace {
            dataset: "org/corpus".into(),
            config: "default".into(),
            split: "train".into(),
            revision: Some(COMMIT.into()),
            max_rows: None,
        };
        let planned = cached_revision_plan(PUBLIC_ENDPOINT, &hub, &fetcher, &source).unwrap();
        let length = planned.lengths[0];
        let file = open_cached_shard(
            &planned.revision.shards[0],
            length,
            "hf://org/corpus@commit/train.json",
        )
        .unwrap();
        (root, file, length, path)
    }

    #[cfg(unix)]
    #[test]
    fn whole_cached_shard_keeps_verified_inode_after_name_becomes_a_symlink() {
        let body = br#"[{"text":"verified"}]"#;
        let (root, file, length, path) = opened_shard(body);
        let secret = root.path().join("secret");
        std::fs::write(&secret, br#"[{"text":"not the dataset"}]"#).unwrap();
        std::fs::rename(&path, path.with_extension("held")).unwrap();
        std::os::unix::fs::symlink(&secret, &path).unwrap();
        let read = read_cached_body(file, length, "hf://org/corpus@commit/train.json").unwrap();
        assert_eq!(read.as_ref(), body);
        let rows = rows_from_remote_bytes_with(
            read,
            "hf://org/corpus@commit/train.json",
            None,
            WireRetention::Retain,
            None,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].value["text"], "verified");
        assert!(
            path.is_symlink(),
            "the substituted name is not changed or followed"
        );
    }

    #[test]
    fn whole_cached_shard_growth_is_refused_after_only_one_extra_byte() {
        use std::io::{Seek, Write};
        let body = br#"[{"text":"verified"}]"#;
        let (_root, file, length, path) = opened_shard(body);
        let mut cursor = file.try_clone().unwrap();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(&[b' '; 65536])
            .unwrap();
        let error = read_cached_body(file, length, "hf://org/corpus@commit/train.json")
            .unwrap_err()
            .to_string();
        assert!(error.contains("changed size"), "{error}");
        assert_eq!(cursor.stream_position().unwrap(), length + 1);
        assert!(!error.contains(&path.display().to_string()));
    }

    #[test]
    fn whole_cached_shard_shrink_is_refused_even_if_remaining_json_is_valid() {
        let body = br#"[{"text":"verified"}]"#;
        let (_root, file, length, path) = opened_shard(body);
        std::fs::write(path, b"[]").unwrap();
        let error = read_cached_body(file, length, "hf://org/corpus@commit/train.json")
            .unwrap_err()
            .to_string();
        assert!(error.contains("changed size"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn cache_only_shard_rejects_a_same_length_digest_mismatch() {
        use sha2::{Digest, Sha256};

        const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
        let root = tempfile::tempdir().unwrap();
        let hub = root.path().join("hub");
        let repo = hub.join("datasets--org--corpus");
        let original = br#"[{"text":"original"}]"#;
        let modified = br#"[{"text":"modified"}]"#;
        assert_eq!(original.len(), modified.len());
        let digest = format!("{:x}", Sha256::digest(original));
        let blob = repo.join("blobs").join(digest);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, original).unwrap();
        let snapshot = repo.join("snapshots").join(COMMIT).join("train.json");
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&blob, &snapshot).unwrap();

        let fetcher = crate::dataset::fetch::HttpDatasetFetcher::new(root.path().join("http"));
        fetcher
            .seed_cache_entry(
                &revision_cache_key(PUBLIC_ENDPOINT, "org/corpus", COMMIT).unwrap(),
                serde_json::json!({
                    "sha": COMMIT,
                    "siblings": [{"rfilename": "train.json", "size": original.len()}]
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap();
        let source = DatasetSource::HuggingFace {
            dataset: "org/corpus".into(),
            config: "default".into(),
            split: "train".into(),
            revision: Some(COMMIT.into()),
            max_rows: None,
        };
        let planned = cached_revision_plan(PUBLIC_ENDPOINT, &hub, &fetcher, &source).unwrap();
        let verified = open_cached_shard(
            &planned.revision.shards[0],
            original.len() as u64,
            "offline fixture",
        )
        .unwrap();
        let bytes = read_cached_body(verified, original.len() as u64, "offline fixture").unwrap();
        assert_eq!(
            bytes.as_ref(),
            original,
            "digest verification must rewind the reader"
        );

        std::fs::write(&blob, modified).unwrap();
        let error = open_cached_shard(
            &planned.revision.shards[0],
            original.len() as u64,
            "offline fixture",
        )
        .expect_err("the cache-only path must verify the digest as well as the length");
        assert!(error.to_string().contains("does not match"), "{error}");
    }
}

#[cfg(test)]
mod hub_failure_tests {
    use super::*;
    use hf_hub::api::sync::ApiError;

    fn status(code: u16) -> ApiError {
        ApiError::RequestError(Box::new(ureq::Error::StatusCode(code)))
    }

    #[test]
    fn hub_failures_classify_from_the_typed_client_error() {
        assert_eq!(
            HubFailure::of_request(&ureq::Error::StatusCode(401)),
            HubFailure::HttpStatus(401)
        );
        assert_eq!(
            HubFailure::of_request(&ureq::Error::ConnectionFailed),
            HubFailure::ConnectionFailed
        );
        assert_eq!(
            HubFailure::of_api(&ApiError::TooManyRetries(Box::new(ApiError::RequestError(
                Box::new(ureq::Error::ConnectionFailed)
            ),))),
            HubFailure::ConnectionFailed
        );
        assert_eq!(
            HubFailure::of_api(&status(403)),
            HubFailure::HttpStatus(403)
        );
        assert_eq!(
            HubFailure::of_api(&ApiError::TooManyRetries(Box::new(status(401)))),
            HubFailure::HttpStatus(401)
        );
        assert_eq!(
            HubFailure::of_api(&ApiError::IoError(std::io::Error::other("disk"))),
            HubFailure::Other
        );
        for (failure, authorization) in [
            (HubFailure::HttpStatus(401), true),
            (HubFailure::HttpStatus(403), true),
            (HubFailure::HttpStatus(404), false),
            (HubFailure::HttpStatus(500), false),
            (HubFailure::Offline, false),
            (HubFailure::Other, false),
        ] {
            assert_eq!(failure.is_authorization(), authorization, "{failure:?}");
        }
    }

    #[test]
    fn hub_connection_failure_survives_the_public_dataset_error_bridge() {
        let error = fetch_failure(
            "org/data",
            "trace.jsonl",
            HubFetchError {
                error: DatasetError::Validation("connection refused".into()),
                failure: HubFailure::ConnectionFailed,
            },
        );
        let DatasetError::Download(error) = error else {
            panic!("connection failure must retain its typed transport evidence");
        };
        assert!(error.connection_failed);
        assert_eq!(error.code, None);
        assert_eq!(error.error_type, "ConnectError");
    }

    /// Token guidance rides only a 401/403; an offline miss is returned
    /// verbatim; every other failure names the file without the advice.
    #[test]
    fn only_authorization_failures_get_token_guidance() {
        let fail = |failure| {
            fetch_failure(
                "org/data",
                "trace.jsonl",
                HubFetchError {
                    error: DatasetError::Validation("cause.".into()),
                    failure,
                },
            )
            .to_string()
        };
        let cause = DatasetError::Validation("cause.".into()).to_string();
        let cause = cause.trim_end_matches('.');
        for code in [401, 403] {
            let message = fail(HubFailure::HttpStatus(code));
            assert!(message.contains("HF_TOKEN"), "{code}: {message}");
            assert!(
                message.contains(&format!("'org/data': {cause}. If the dataset is gated")),
                "{message}"
            );
        }
        for failure in [
            HubFailure::HttpStatus(404),
            HubFailure::HttpStatus(500),
            HubFailure::Other,
        ] {
            let message = fail(failure);
            assert!(!message.contains("HF_TOKEN"), "{failure:?}: {message}");
            assert!(
                message.contains(&format!(
                    "Failed to download trace.jsonl from Hugging Face dataset 'org/data': {cause}."
                )),
                "{message}"
            );
        }
        assert_eq!(
            fail(HubFailure::Offline),
            DatasetError::Validation("cause.".into()).to_string()
        );
    }
}
