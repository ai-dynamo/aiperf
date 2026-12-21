// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private support shared by public dataset format families.

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::{
    DatasetSource, LoadConfig, RawRow, RowOrigin, SharegptMessage, SharegptRole, TypedRowPayload,
};
use crate::dataset::loaders::compose::{
    ComposeConfig, SessionIdGenerator, warn_on_short_conversation_cap,
};
use crate::dataset::media::frame_base64;
use crate::dataset::model::{ContentGroup, Conversation, Turn};
use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::{ContentMetadata, LayeredSegmentBuilder, MediaKind};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use rayon::prelude::*;
use serde_json::{Map, Value};
use smallvec::{SmallVec, smallvec};
use std::borrow::Cow;

/// One row's precomputed `(text, token count, dedup fingerprint)` triples.
///
/// A prompt-list row carries a handful of turns, so the list stays inline
/// instead of allocating a heap buffer per row. The token count is kept rather
/// than the token vector: composition stores the count and never reads the ids,
/// so retaining them would hold a corpus-sized `Vec<u32>` live across the whole
/// prepass for nothing. The fingerprint is the segment store's own dedup key,
/// computed here on the parallel fan-out instead of again in the serial intern
/// pass.
type PreparedRow<'a> = SmallVec<[(Cow<'a, str>, u32, u64); 2]>;

/// Apply the oracle's public-download diagnostic only to URL acquisition errors.
///
/// Local parsing, Hugging Face repository acquisition, and unrelated public
/// formats keep their existing errors. Response decoding stays outside this
/// diagnostic, and cancellation remains cancellation.
pub(super) async fn with_public_download_context<T>(
    config: &LoadConfig,
    tag: &'static str,
    load: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    let result = load.await;
    match (&config.source, result) {
        (
            DatasetSource::Url(_),
            Err(
                error @ (DatasetError::HttpStatus { .. }
                | DatasetError::Download(_)
                | DatasetError::NoResponseBody),
            ),
        ) => Err(error.into_public_download(tag, &config.source.redacted_label())),
        (_, result) => result,
    }
}

/// Build the generic row for an input a format's typed decode does not represent.
///
/// The error text matches [`crate::dataset::loader::rows_from_owned_bytes`]
/// exactly, so a malformed line reports the same message on both paths.
pub(super) fn generic_row(line: &[u8], origin: RowOrigin) -> Result<RawRow> {
    let value = serde_json::from_slice(line)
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

/// Rows at or above which the prompt-list prepass runs on the bounded pool.
///
/// A worker pool's thread startup costs more than the parallel win on a small
/// row set, so a short load stays on the calling thread and never starts a pool.
pub(super) const PARALLEL_PREPASS_MIN_ROWS: usize = 128;

/// Upper bound on prepass workers.
///
/// The prepass is per-row CPU work whose throughput saturates well before a
/// large host's core count: each row's encode is the dominant cost and the
/// tokenizer's per-thread rate is memory-bound, so extra workers only add
/// scheduling and allocator contention. Running the prepass on the process-wide
/// pool instead makes a small load pay that pool's full-core startup inside the
/// first build and oversubscribes the work. Measured on a 128-core host over the
/// 300-row `mt_bench` load: the first build took 26.8 ms on the 128-thread
/// global pool and 7.8 ms on a 16-thread pool, with the warm median 3.45 ms
/// against 2.56 ms.
const MAX_PREPASS_THREADS: usize = 16;

/// The bounded pool the prompt-list prepass runs on.
///
/// `None` when the pool could not be started; the caller then runs the prepass
/// serially rather than falling back to the unbounded process-wide pool.
fn prepass_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        // `available_parallelism` honors the affinity mask and cgroup CPU
        // quota, so a CPU-limited pod does not size the pool from node CPUs.
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = cpus.clamp(1, MAX_PREPASS_THREADS);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("aiperf-dataset-prepass-{index}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Precompute one row's ordered `(text, count, fingerprint)` triples.
///
/// Tokenizing a turn touches only the row's own JSON, never the shared segment
/// pool or the session-id generator, so it is safe to run off the calling
/// thread. Turn order is preserved by the caller's ordered collect.
///
/// `segments` is borrowed only for its dedup key: the fingerprint is a pure
/// function of the metadata and bytes this row will intern, so computing it on
/// this fan-out moves the interning path's only per-byte compute off the serial
/// pass. It never reads or mutates the open write layer.
fn prepare_prompt_row<'a>(
    row: &'a RawRow,
    field: &str,
    multi_turn: bool,
    tokenizer: &dyn TextTokenizer,
    segments: &LayeredSegmentBuilder,
) -> Result<PreparedRow<'a>> {
    let mut prepared = SmallVec::new();
    // The loader already decoded the prompt column for a local JSONL split;
    // there is no `Value` tree to walk. Every other producer (whole-document
    // JSON, Parquet, CSV, remote and Hugging Face sources) still hands over the
    // decoded row.
    if let Some(turns) = typed_prompt_turns(row) {
        let selected = if multi_turn {
            turns
        } else {
            &turns[..turns.len().min(1)]
        };
        for turn in selected {
            // The decode reached these bytes through a `str`, so they are valid
            // UTF-8; a failure is reported rather than assumed away.
            let text = std::str::from_utf8(turn).map_err(|_| {
                DatasetError::Validation("prompt-list turn is not valid UTF-8".into())
            })?;
            let text = aiperf_core::cpython_compat::repr::python_strip(text);
            if text.is_empty() {
                continue;
            }
            push_prompt_turn(&mut prepared, Cow::Borrowed(text), tokenizer, segments)?;
        }
        return Ok(prepared);
    }
    let Some(turns) = row.value.get(field).and_then(Value::as_array) else {
        return Ok(SmallVec::new());
    };
    let selected = if multi_turn {
        turns.as_slice()
    } else {
        &turns[..turns.len().min(1)]
    };
    for value in selected {
        let text = trimmed_text_cow(value);
        if text.is_empty() {
            continue;
        }
        push_prompt_turn(&mut prepared, text, tokenizer, segments)?;
    }
    Ok(prepared)
}

/// The prompt turns a typed prompt-list row already carries, if it has them.
///
/// `spec_bench` and `mt_bench` both compose through [`compose_prompt_lists`] and
/// both loaders can hand over the selected column as zero-copy slices of the
/// corpus buffer. A row without a typed payload — every non-JSONL source, and
/// any row a typed decode could not represent — keeps the generic `Value` read.
fn typed_prompt_turns(row: &RawRow) -> Option<&[Bytes]> {
    match row.typed.as_ref()? {
        TypedRowPayload::SpecBench(typed) => Some(&typed.turns),
        TypedRowPayload::MtBench(typed) => Some(&typed.prompts),
        _ => None,
    }
}

/// Count one selected turn and fingerprint exactly the node it will intern.
fn push_prompt_turn<'a>(
    prepared: &mut PreparedRow<'a>,
    text: Cow<'a, str>,
    tokenizer: &dyn TextTokenizer,
    segments: &LayeredSegmentBuilder,
) -> Result<()> {
    let count = tokenizer.count(&text)?;
    let token_count = u32::try_from(count)
        .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?;
    let fingerprint = segments.content_fingerprint(
        ContentMetadata::Text {
            role: "user",
            token_count,
        },
        Some(text.as_bytes()),
    );
    prepared.push((text, token_count, fingerprint));
    Ok(())
}

/// Combined byte length of the text turns [`compose_prompt_lists`] will encode.
///
/// The prepass states this total to the tokenizer before it starts, so a
/// backend whose one-time encode-path setup is only repaid by the whole batch
/// can publish it once instead of per text. The sum counts exactly the turns
/// the prepass selects and contributes nothing for the empty ones it would
/// skip, so it is the batch's own size rather than an upper bound.
///
/// It is deliberately infallible: measuring the batch must not surface a row
/// error before the per-row pass would, because the prepass preserves the
/// first failing row's error. The shared prompt-cell renderer applies Python
/// truthiness and spelling, so the prepass counts exactly the accepted text.
///
/// The typed channel keeps no [`Value`] tree, so it must be measured from its
/// own turns. Reading the column out of `row.value` would state a zero total
/// for a whole typed corpus, which silently withholds the batch from the seam
/// and leaves every encode on the backend's unprepared path.
fn prompt_list_total_bytes(rows: &[RawRow], field: &str, multi_turn: bool) -> usize {
    let mut total = 0_usize;
    for row in rows {
        if let Some(turns) = typed_prompt_turns(row) {
            let selected = if multi_turn {
                turns
            } else {
                &turns[..turns.len().min(1)]
            };
            for turn in selected {
                // The decode reached these bytes through a `str`, so they are
                // valid UTF-8; measuring must not error even if that invariant
                // were ever violated, so an unreadable turn contributes nothing.
                let text = aiperf_core::cpython_compat::repr::python_strip(
                    std::str::from_utf8(turn).unwrap_or_default(),
                );
                total = total.saturating_add(text.len());
            }
            continue;
        }
        let Some(turns) = row.value.get(field).and_then(Value::as_array) else {
            continue;
        };
        let selected = if multi_turn {
            turns.as_slice()
        } else {
            &turns[..turns.len().min(1)]
        };
        for value in selected {
            let len = trimmed_text_cow(value).len();
            total = total.saturating_add(len);
        }
    }
    total
}

/// Effective worker count of the prompt-list prepass for `row_count` rows.
///
/// Mirrors the branch in [`compose_prompt_lists`]: a row set below
/// [`PARALLEL_PREPASS_MIN_ROWS`], or a pool that failed to start, runs serially
/// on the calling thread. This is the width stated to
/// [`TextTokenizer::prepare_batch_for`]. It must be this prepass's own pool and
/// not the process-wide rayon pool, which would overstate the width and defer a
/// preparation this build could repay.
pub(super) fn prepass_width(row_count: usize) -> usize {
    if row_count < PARALLEL_PREPASS_MIN_ROWS {
        return 1;
    }
    prepass_pool().map_or(1, |pool| pool.current_num_threads())
}

pub(super) fn compose_prompt_lists(
    rows: Vec<RawRow>,
    field: &str,
    multi_turn: bool,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::with_capacity(rows.len());

    // Tokenizing every non-empty text turn is the dominant per-row cost and
    // touches only the row's own JSON, not the shared segment pool or the
    // session-id generator - precompute the ordered (text, count, fingerprint)
    // list for every row in parallel, preserving turn order, then do the
    // sequential intern pass.
    //
    // A prompt-list row carries a handful of turns, so each row's prepared
    // list stays inline instead of allocating a heap buffer per row.
    //
    // The parallel pass runs on a bounded pool, not the process-wide one: a
    // short load would otherwise pay a full-core pool startup inside its first
    // build, and the extra workers only contend once the tokenizer saturates.
    //
    // The batch total is stated before the first encode, so a cold build whose
    // corpus repays a backend's one-time encode-path setup publishes it once
    // here instead of running every text on the unprepared path. The seam owns
    // the break-even: it scales the publication bound by the width the caller
    // states, because the walk is serial on the calling thread while the
    // unprepared path it replaces is divided across the pool. The width is this
    // prepass's own pool, not the process-wide one, so a bounded prepass does
    // not overstate it. A backend without such a setup (the default) pays
    // nothing.
    tokenizer.prepare_batch_for(
        prompt_list_total_bytes(&rows, field, multi_turn),
        prepass_width(rows.len()),
    );

    // The dedup fingerprint is the interning path's only per-byte compute, and
    // it is a pure function of the node each row will intern. Borrow the
    // builder's key for the fan-out so that compute lands on the same workers
    // as the token counts instead of on the serial intern pass below.
    let fingerprint_source: &LayeredSegmentBuilder = &*segments;
    let prepared_rows: Vec<PreparedRow<'_>> = if rows.len() < PARALLEL_PREPASS_MIN_ROWS {
        rows.iter()
            .map(|row| prepare_prompt_row(row, field, multi_turn, tokenizer, fingerprint_source))
            .collect::<Result<Vec<_>>>()?
    } else if let Some(pool) = prepass_pool() {
        pool.install(|| {
            rows.par_iter()
                .map(|row| {
                    prepare_prompt_row(row, field, multi_turn, tokenizer, fingerprint_source)
                })
                .collect::<Result<Vec<_>>>()
        })?
    } else {
        rows.iter()
            .map(|row| prepare_prompt_row(row, field, multi_turn, tokenizer, fingerprint_source))
            .collect::<Result<Vec<_>>>()?
    };

    let mut skipped = 0_usize;
    for prepared in prepared_rows {
        if prepared.is_empty() {
            skipped += 1;
            continue;
        }
        let mut conversation = Conversation::new(session_ids.next_id());

        for (text, token_count, fingerprint) in prepared {
            let input_tokens = Some(u64::from(token_count));
            let handle = segments.intern_text_str_with_fingerprint(
                "user",
                &text,
                token_count,
                fingerprint,
            )?;

            let mut turn = Turn {
                input_tokens,
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![handle],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                ..Turn::default()
            };
            finalizer.finalize_turn(&mut turn)?;
            conversation.turns.push(turn);
        }
        if !conversation.turns.is_empty() {
            conversations.push(conversation);
        }
    }
    warn_on_short_conversation_cap(config, rows.len(), conversations.len(), skipped);
    Ok(conversations)
}

#[derive(Debug, Clone)]
pub(super) struct AuthoredMedia<'a> {
    pub(super) kind: MediaKind,
    pub(super) name: String,
    /// Authored references. A plain JSON string is borrowed from the row so the
    /// resolver can hand the same bytes to the store; only content this crate
    /// actually produces (an encoded audio/image payload) is owned.
    pub(super) contents: Vec<Cow<'a, str>>,
}

/// Compose one turn from authored text/media groups.
///
/// `precomputed_text_tokens` carries the token count already measured for the
/// first text group, so a caller that had to tokenize that text for a budget
/// check does not pay for a second encode. It is consumed by the first text
/// content and ignored for media groups.
pub(super) fn compose_media_turn(
    groups: Vec<AuthoredMedia<'_>>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    finalizer: &mut crate::dataset::loaders::compose::TurnFinalizer<'_>,
    max_tokens: Option<u32>,
    precomputed_text_tokens: Option<u32>,
) -> Result<Turn> {
    let mut turn = Turn {
        max_tokens,
        ..Turn::default()
    };
    let mut precomputed_text_tokens = precomputed_text_tokens;

    for group in groups {
        let mut handles = SmallVec::new();
        for content in group.contents {
            let handle = if group.kind == MediaKind::Text {
                let token_count = match precomputed_text_tokens.take() {
                    Some(tokens) => tokens,
                    None => u32::try_from(tokenizer.count(&content)?).map_err(|_| {
                        DatasetError::Validation("text token count exceeds u32".into())
                    })?,
                };
                turn.input_tokens = Some(
                    turn.input_tokens
                        .unwrap_or(0)
                        .checked_add(u64::from(token_count))
                        .ok_or_else(|| DatasetError::Validation("input token overflow".into()))?,
                );
                // `content` is an owned `String` and therefore already valid
                // UTF-8; the byte-taking entry point would re-validate the
                // whole group text and wrap it in a `Bytes` only to hand the
                // bytes straight back. The `&str` entry point stores the
                // identical node without either.
                segments.intern_text_str("user", &content, token_count)?
            } else {
                let resolved = config.media_resolver.resolve(group.kind, &content)?;
                segments.intern_media(group.kind, resolved)?
            };

            handles.push(handle);
        }
        if !handles.is_empty() {
            turn.content.push(ContentGroup {
                kind: group.kind,
                name: group.name.into(),
                handles,
                uuids: SmallVec::new(),
                intentional_empty: false,
            });
        }
    }
    finalizer.finalize_turn(&mut turn)?;
    Ok(turn)
}

/// One media-branch row whose per-row work is already done.
///
/// A flat instruction row with a media column is exactly one text group (its
/// prompt) followed by the authored image/video/audio groups. The text encode
/// and every media resolution touch only the row's own JSON, so a caller can
/// run them off the ordered intern pass; the prompt token count and the
/// endpoint-ready media bytes are what the intern pass then consumes.
pub(super) struct PreparedMediaRow {
    pub(super) prompt: String,
    pub(super) prompt_token_count: u32,
    pub(super) groups: Vec<PreparedMediaGroup>,
}

/// One authored media group with its contents already resolved.
pub(super) struct PreparedMediaGroup {
    pub(super) kind: MediaKind,
    pub(super) name: String,
    pub(super) contents: Vec<Bytes>,
}

/// Intern one prepared media row, preserving authored order.
///
/// The text group is interned first, then each media group in the order the
/// columns were authored, so the segment store receives exactly the sequence
/// [`compose_media_turn`] would have produced from the same row. Only the
/// identity assignment is serial here; the encode and the media resolution
/// already happened in the caller's prepass.
pub(super) fn intern_prepared_media_row(
    row: PreparedMediaRow,
    segments: &mut LayeredSegmentBuilder,
    finalizer: &mut crate::dataset::loaders::compose::TurnFinalizer<'_>,
    max_tokens: Option<u32>,
) -> Result<Turn> {
    let mut turn = Turn {
        max_tokens,
        ..Turn::default()
    };
    let text_handle = segments.intern_text_str("user", &row.prompt, row.prompt_token_count)?;
    turn.input_tokens = Some(u64::from(row.prompt_token_count));
    turn.content.push(ContentGroup {
        kind: MediaKind::Text,
        name: "".into(),
        handles: smallvec![text_handle],
        uuids: SmallVec::new(),
        intentional_empty: false,
    });
    for group in row.groups {
        let mut handles = SmallVec::new();
        for content in group.contents {
            handles.push(segments.intern_media(group.kind, content)?);
        }
        if !handles.is_empty() {
            turn.content.push(ContentGroup {
                kind: group.kind,
                name: group.name.into(),
                handles,
                uuids: SmallVec::new(),
                intentional_empty: false,
            });
        }
    }
    finalizer.finalize_turn(&mut turn)?;
    Ok(turn)
}

/// Compose a single text-only turn straight from the authored text.
///
/// This is the shape of every flat instruction row and of a conversation turn
/// with no media column: building an [`AuthoredMedia`] group and its `Vec` of
/// contents only to iterate it once is two allocations per turn for nothing.
/// `precomputed_text_tokens` carries a token count already measured by the
/// caller, so a budget prepass does not pay for a second encode.
pub(super) fn compose_text_turn(
    text: &str,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    finalizer: &mut crate::dataset::loaders::compose::TurnFinalizer<'_>,
    max_tokens: Option<u32>,
    precomputed_text_tokens: Option<u32>,
) -> Result<Turn> {
    let token_count = match precomputed_text_tokens {
        Some(tokens) => tokens,
        None => u32::try_from(tokenizer.count(text)?)
            .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?,
    };
    // `text` is already a `&str`, so UTF-8 validity is established by the type.
    // The byte-taking entry point would revalidate it over the whole prompt.
    let handle = segments.intern_text_str("user", text, token_count)?;
    let mut turn = Turn {
        input_tokens: Some(u64::from(token_count)),
        max_tokens,
        content: smallvec![ContentGroup {
            kind: MediaKind::Text,
            name: "".into(),
            handles: smallvec![handle],
            uuids: smallvec![],
            intentional_empty: false,
        }],
        ..Turn::default()
    };
    finalizer.finalize_turn(&mut turn)?;
    Ok(turn)
}

pub(super) fn media_from_value<'a>(
    value: Option<&'a Value>,
    kind: MediaKind,
) -> Result<Vec<AuthoredMedia<'a>>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    // Fill the content list directly instead of collecting the references into
    // one `Vec`, mapping into a second, and flattening into a third: a single
    // media reference is the common shape, and each of those buffers was
    // allocated and dropped per row.
    let mut contents = Vec::new();
    match value.as_array() {
        Some(values) => {
            for value in values {
                if let Some(content) = media_content(value, kind)? {
                    contents.push(content);
                }
            }
        }
        None => {
            if let Some(content) = media_content(value, kind)? {
                contents.push(content);
            }
        }
    }
    Ok(if contents.is_empty() {
        Vec::new()
    } else {
        vec![AuthoredMedia {
            kind,
            name: String::new(),
            contents,
        }]
    })
}

fn media_content<'a>(value: &'a Value, kind: MediaKind) -> Result<Option<Cow<'a, str>>> {
    match value {
        Value::String(value) if !value.is_empty() => Ok(Some(Cow::Borrowed(value.as_str()))),
        Value::Object(object) => {
            if kind == MediaKind::Audio
                && object.get("array").is_some()
                && object.get("sampling_rate").is_some()
            {
                return encode_hf_audio_array(object).map(|content| Some(Cow::Owned(content)));
            }
            // A present-but-falsy HF bytes cell contributes no media. This is
            // oracle parity, not a security rule: the oracle gates on `bytes`
            // truthiness (`base_hf_dataset.py:117` image, `:147` video) and
            // reads neither `src` nor `url`, so falling through to a sibling
            // was a divergence. Reference-only dictionaries (no `bytes` key)
            // still attach below.
            if let Some(bytes) = object.get("bytes") {
                if !value_is_truthy(bytes) {
                    return Ok(None);
                }
                let raw = decode_hf_bytes(bytes)?;
                return encode_hf_media_bytes(
                    kind,
                    &raw,
                    object.get("path").and_then(Value::as_str),
                )
                .map(|content| Some(Cow::Owned(content)));
            }
            // Reference-only dictionaries are a native extension,
            // not the oracle's HF bytes-dictionary extraction behavior.
            Ok(object
                .get("src")
                .or_else(|| object.get("url"))
                .or_else(|| object.get("path"))
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(Cow::Borrowed))
        }
        _ => Ok(None),
    }
}

/// The base64 text of an HF bytes string, without a `data:...;base64,` prefix.
fn hf_base64_text(encoded: &str) -> &str {
    encoded
        .split_once(',')
        .filter(|(prefix, _)| prefix.contains("base64"))
        .map_or(encoded, |(_, encoded)| encoded)
}

/// Encoded bytes decoded to find an image header. Most formats put their
/// header first, but a PNG parses every chunk before its first `IDAT` and a
/// JPEG every segment before its frame header, so a cell whose header does not
/// fit is estimated from the whole cell instead, by the caller's serial pass.
const HF_IMAGE_HEADER_PREFIX_BYTES: usize = 64 * 1024;

/// One row's image estimate: the bytes its HF image byte cells hold at once
/// while they normalize, and the data-URL bytes they leave behind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct HfRowImageEstimate {
    pub(super) working_set_bytes: u64,
    pub(super) retained_bytes: u64,
}

/// Estimate the HF image byte cells in `value`, visited as
/// [`media_from_value`] visits them: one cell, or one level of cells in an
/// array.
///
/// Each cell's header is read from a decoded prefix of at most
/// [`HF_IMAGE_HEADER_PREFIX_BYTES`]. When that is not enough, `allow_whole`
/// decides: with it, the whole cell is decoded and read; without it, the row
/// returns `None` so a caller estimating rows concurrently can revisit it one
/// at a time instead of holding whole sources on every worker. Cells in one
/// row normalize one after another while their outputs accumulate, so the
/// row's working set is the largest cell's plus the outputs before it, which
/// the sum bounds. A string reference (URL or path) is resolved elsewhere and
/// weighs nothing, as does a cell whose header cannot be read at all: its
/// normalization then fails without decoding pixels.
pub(super) fn hf_image_cells_estimate(
    value: Option<&Value>,
    allow_whole: bool,
) -> Option<HfRowImageEstimate> {
    let mut total = HfRowImageEstimate::default();
    let cells: &[Value] = match value {
        Some(Value::Array(values)) => values,
        Some(cell @ Value::Object(_)) => std::slice::from_ref(cell),
        _ => return Some(total),
    };
    for cell in cells {
        let Some(bytes) = cell
            .as_object()
            .and_then(|object| object.get("bytes"))
            .filter(|bytes| value_is_truthy(bytes))
        else {
            continue;
        };
        let estimate = hf_image_cell_estimate(bytes, allow_whole)?;
        total.working_set_bytes = total
            .working_set_bytes
            .saturating_add(estimate.working_set_bytes);
        total.retained_bytes = total.retained_bytes.saturating_add(estimate.retained_bytes);
    }
    Some(total)
}

fn hf_image_cell_estimate(bytes: &Value, allow_whole: bool) -> Option<HfRowImageEstimate> {
    use aiperf_core::transport_http_wire::transport::inline_media::jpeg_normalization_estimate;
    let unreadable = Some(HfRowImageEstimate::default());
    let (prefix, source_len, is_whole) = match bytes {
        Value::String(encoded) => {
            // Slice the text's bytes, not the `str`: a non-ASCII character is
            // invalid base64, and the decode below reports it instead of a
            // char-boundary panic. Four base64 characters carry three bytes,
            // so a prefix cut on that boundary decodes without padding.
            let text = hf_base64_text(encoded).as_bytes();
            let prefix_chars = (HF_IMAGE_HEADER_PREFIX_BYTES / 3 * 4).min(text.len() / 4 * 4);
            let Ok(prefix) = STANDARD.decode(&text[..prefix_chars]) else {
                return unreadable;
            };
            let source_len = (text.len() as u64 / 4).saturating_mul(3);
            (prefix, source_len, prefix_chars == text.len())
        }
        Value::Array(values) => {
            let prefix = values
                .iter()
                .take(HF_IMAGE_HEADER_PREFIX_BYTES)
                .map(|value| value.as_u64().and_then(|value| u8::try_from(value).ok()))
                .collect::<Option<Vec<u8>>>();
            let Some(prefix) = prefix else {
                return unreadable;
            };
            (
                prefix,
                values.len() as u64,
                values.len() <= HF_IMAGE_HEADER_PREFIX_BYTES,
            )
        }
        _ => return unreadable,
    };
    let from = |estimate: aiperf_core::transport_http_wire::transport::inline_media::JpegNormalizationEstimate| {
        HfRowImageEstimate {
            working_set_bytes: estimate.working_set_bytes,
            retained_bytes: estimate.retained_bytes,
        }
    };
    if let Some(estimate) = jpeg_normalization_estimate(&prefix, source_len) {
        return Some(from(estimate));
    }
    if is_whole {
        return unreadable;
    }
    if !allow_whole {
        return None;
    }
    drop(prefix);
    Some(
        decode_hf_bytes(bytes)
            .ok()
            .and_then(|whole| jpeg_normalization_estimate(&whole, whole.len() as u64))
            .map_or_else(HfRowImageEstimate::default, from),
    )
}

fn decode_hf_bytes(value: &Value) -> Result<Vec<u8>> {
    match value {
        Value::String(encoded) => {
            let encoded = hf_base64_text(encoded);
            STANDARD.decode(encoded).map_err(|error| {
                DatasetError::Validation(format!("invalid Hugging Face media bytes: {error}"))
            })
        }
        Value::Array(bytes) => bytes
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|value| u8::try_from(value).ok())
                    .ok_or_else(|| {
                        DatasetError::Validation(
                            "Hugging Face media byte arrays must contain u8 values".into(),
                        )
                    })
            })
            .collect(),
        _ => Err(DatasetError::Validation(
            "Hugging Face media bytes must be base64 text or a u8 array".into(),
        )),
    }
}

fn encode_hf_media_bytes(kind: MediaKind, raw: &[u8], path: Option<&str>) -> Result<String> {
    match kind {
        MediaKind::Text => std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|error| {
                DatasetError::Validation(format!("invalid UTF-8 text bytes: {error}"))
            }),
        MediaKind::Image => {
            // Unlike local files, the HF path has no PNG/JPEG admission enum:
            // decode each enabled source codec and normalize it to JPEG.
            let encoded =
                aiperf_core::transport_http_wire::transport::inline_media::reencode_hf_image_as_jpeg(
                    raw,
                )
                .map_err(|error| {
                    DatasetError::Validation(format!("invalid Hugging Face image bytes: {error}"))
                })?;
            Ok(frame_base64("data:image/jpeg;base64,", &encoded))
        }
        MediaKind::Audio => {
            let (wav, _) = crate::dataset::synthesis::generator::transcode_audio_to_wav(raw)?;
            Ok(frame_base64("wav,", &wav))
        }
        MediaKind::Video => {
            let prefix = if path
                .and_then(|path| path.rsplit_once('.').map(|(_, extension)| extension))
                .is_some_and(|extension| extension.eq_ignore_ascii_case("webm"))
            {
                "data:video/webm;base64,"
            } else {
                "data:video/mp4;base64,"
            };
            Ok(frame_base64(prefix, raw))
        }
    }
}

fn encode_hf_audio_array(object: &Map<String, Value>) -> Result<String> {
    let sample_rate = object
        .get("sampling_rate")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| {
            DatasetError::Validation(
                "Hugging Face audio sampling_rate must be a positive u32".into(),
            )
        })?;
    let values = object
        .get("array")
        .and_then(Value::as_array)
        .ok_or_else(|| DatasetError::Validation("Hugging Face audio array is invalid".into()))?;
    let (channels, samples) = if values.iter().all(Value::is_number) {
        (1_u16, values.iter().collect::<Vec<_>>())
    } else {
        let frames = values
            .iter()
            .map(|frame| frame.as_array())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                DatasetError::Validation(
                    "Hugging Face audio array must contain numbers or numeric frames".into(),
                )
            })?;
        let channels = frames.first().map_or(0, |frame| frame.len());
        if channels == 0 || frames.iter().any(|frame| frame.len() != channels) {
            return Err(DatasetError::Validation(
                "Hugging Face audio frames must have a consistent non-zero channel count".into(),
            ));
        }
        (
            u16::try_from(channels).map_err(|_| {
                DatasetError::Validation("Hugging Face audio channel count exceeds u16".into())
            })?,
            frames.into_iter().flatten().collect(),
        )
    };
    let data_len = samples
        .len()
        .checked_mul(2)
        .and_then(|length| u32::try_from(length).ok())
        .ok_or_else(|| DatasetError::Validation("Hugging Face WAV exceeds 4 GiB".into()))?;
    let block_align = channels
        .checked_mul(2)
        .ok_or_else(|| DatasetError::Validation("Hugging Face WAV alignment overflow".into()))?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| DatasetError::Validation("Hugging Face WAV byte-rate overflow".into()))?;
    let riff_len = 36_u32
        .checked_add(data_len)
        .ok_or_else(|| DatasetError::Validation("Hugging Face WAV size overflow".into()))?;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_len.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        let sample = sample
            .as_f64()
            .filter(|sample| sample.is_finite())
            .ok_or_else(|| {
                DatasetError::Validation("Hugging Face audio samples must be finite numbers".into())
            })?;
        let pcm = (sample.clamp(-1.0, 1.0) * f64::from(i16::MAX)).round() as i16;
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    Ok(format!("wav,{}", STANDARD.encode(wav)))
}

/// Borrowed pairs stay inline for rows containing at most two usable pairs.
pub(super) type ShareGptPairs<'a> = SmallVec<[(Cow<'a, str>, Cow<'a, str>); 2]>;

pub(super) fn sharegpt_pairs(messages: &[Value]) -> ShareGptPairs<'_> {
    // A ShareGPT row is a short conversation, so the borrowed message list
    // stays inline. Collecting it into a `Vec` allocated once per row only to
    // be dropped at the end of the call.
    let messages = messages
        .iter()
        .filter_map(Value::as_object)
        .collect::<SmallVec<[&Map<String, Value>; 8]>>();
    if messages.len() < 2 {
        return SmallVec::new();
    }
    let uses_roles = messages.iter().any(|message| is_sharegpt_member(message));
    if !uses_roles {
        return match (
            messages[0].get("value").and_then(Value::as_str),
            messages[1].get("value").and_then(Value::as_str),
        ) {
            (Some(prompt), Some(completion)) if !prompt.is_empty() && !completion.is_empty() => {
                smallvec![(Cow::Borrowed(prompt), Cow::Borrowed(completion))]
            }
            _ => SmallVec::new(),
        };
    }
    adjacent_pairs(
        &messages,
        "from",
        ("human", "gpt"),
        // The oracle keeps only the two participating roles before walking
        // adjacency (`role_msgs = [c for c in message_dicts if c.get("from")
        // in ("human", "gpt")]`), so a message authored with any other role
        // between a human turn and its reply does not break the pair.
        is_sharegpt_member,
        str_eq,
        |message| raw_message_text(message, "value"),
        std::convert::identity,
    )
}

/// The oracle uses the same exact membership test for branch selection and
/// filtering before pairing. Keep those decisions coupled.
fn is_sharegpt_member(message: &Map<String, Value>) -> bool {
    matches!(
        message.get("from").and_then(Value::as_str),
        Some("human" | "gpt")
    )
}

/// The typed representation's equivalent membership test.
fn is_typed_sharegpt_member(message: &SharegptMessage) -> bool {
    matches!(message.role, SharegptRole::Human | SharegptRole::Gpt)
}

/// Exact role comparison, matching the oracle's `c.get("from") == "human"`.
fn str_eq(role: &str, expected: &str) -> bool {
    role == expected
}

/// [`sharegpt_pairs`] over a row the loader already decoded into owned fields.
///
/// The rules — and therefore the pairs — are identical to the borrowed `Value`
/// form; only the representation differs. Keeping both on [`pair_adjacent`] and
/// applying the same non-empty text rule in each extractor guarantees that.
pub(super) fn sharegpt_pairs_owned(messages: &[SharegptMessage]) -> ShareGptPairs<'_> {
    if messages.len() < 2 {
        return SmallVec::new();
    }
    let uses_roles = messages.iter().any(is_typed_sharegpt_member);
    if !uses_roles {
        return match (
            messages[0].content.as_deref(),
            messages[1].content.as_deref(),
        ) {
            (Some(prompt), Some(completion)) if !prompt.is_empty() && !completion.is_empty() => {
                smallvec![(Cow::Borrowed(prompt), Cow::Borrowed(completion))]
            }
            _ => SmallVec::new(),
        };
    }
    pair_adjacent(
        messages.len(),
        // The oracle keeps only the two participating roles before walking
        // adjacency; a non-`human`/`gpt` message between a prompt and its
        // reply must not break the pair.
        |index| is_typed_sharegpt_member(&messages[index]),
        |index| messages[index].role == SharegptRole::Human,
        |index| messages[index].role == SharegptRole::Gpt,
        |index| {
            messages[index]
                .content
                .as_deref()
                .filter(|text| !text.is_empty())
                .map(Cow::Borrowed)
        },
        std::convert::identity,
    )
}

/// The non-empty message objects of a conversation column, borrowed from the
/// row's own JSON. A caller reads roles and text out of these and immediately
/// owns the strings it keeps, so cloning the maps here would only copy every
/// message of every row.
pub(super) fn normalize_hf_messages(messages: &[Value]) -> Vec<&Map<String, Value>> {
    messages
        .iter()
        .filter_map(|value| {
            let value = value
                .as_array()
                .and_then(|values| values.first())
                .unwrap_or(value);
            value.as_object().filter(|object| !object.is_empty())
        })
        .collect()
}

/// The first requester turn's text, borrowed from the row's own JSON.
///
/// A caller that only measures text keeps the borrow when normalization needs
/// no rewrite; trimming or stripping markers can still require owned text.
pub(super) fn first_user_message_text<'a>(
    messages: &[&'a Map<String, Value>],
    content_key: &str,
) -> Option<Cow<'a, str>> {
    messages
        .iter()
        .find(|message| {
            // Compare case-insensitively in place: `to_ascii_lowercase` would
            // allocate a `String` for every message scanned.
            message
                .get("role")
                .or_else(|| message.get("from"))
                .and_then(Value::as_str)
                .is_some_and(|role| {
                    role.eq_ignore_ascii_case("user") || role.eq_ignore_ascii_case("human")
                })
        })
        .or_else(|| messages.first())
        .and_then(|message| message_text(message, content_key))
}

pub(super) fn first_user_message(
    messages: &[&Map<String, Value>],
    content_key: &str,
) -> Option<String> {
    first_user_message_text(messages, content_key).map(Cow::into_owned)
}

/// Adjacent prompt/completion pairs, borrowed from the row's own JSON.
///
/// Shares [`hf_message_pairs`]'s role selection, so a caller that only measures
/// the pairs cannot drift from the caller that encodes them.
pub(super) fn hf_message_pairs_borrowed<'a>(
    messages: &[&'a Map<String, Value>],
    content_key: &str,
) -> Vec<(Cow<'a, str>, Cow<'a, str>)> {
    hf_message_pairs_with(messages, content_key, |text| text)
}

pub(super) fn hf_message_pairs(
    messages: &[&Map<String, Value>],
    content_key: &str,
) -> Vec<(String, String)> {
    hf_message_pairs_with(messages, content_key, Cow::into_owned)
}

/// Share role selection between the measuring and encoding callers without
/// collecting an intermediate borrowed-pair vector.
fn hf_message_pairs_with<'a, T>(
    messages: &[&'a Map<String, Value>],
    content_key: &str,
    convert: impl Fn(Cow<'a, str>) -> T,
) -> Vec<(T, T)> {
    let pairs: Vec<_> = adjacent_pairs(
        messages,
        "from",
        ("human", "gpt"),
        is_sharegpt_member,
        str_eq,
        |message| message_text(message, content_key),
        &convert,
    );
    // The oracle tests the pair list's truthiness, not just the presence of
    // ShareGPT roles (hf_conversation.py:177-180). An orphaned
    // or empty-text `from` pair must not hide usable OpenAI-style pairs (pinned ai-dynamo/aiperf @ 62510dc2b).
    if !pairs.is_empty() {
        return pairs;
    }
    adjacent_pairs(
        messages,
        "role",
        ("user", "assistant"),
        // The oracle drops `system` messages before the walk
        // (`chat_messages = [msg for msg in messages if (msg.get("role")
        // or "").lower() != "system"]`), so a system message between a
        // user turn and its reply does not break the pair.
        |message| {
            !message
                .get("role")
                .and_then(Value::as_str)
                .is_some_and(|role| role.eq_ignore_ascii_case("system"))
        },
        // The oracle lowercases both roles before comparing them.
        |role, expected| role.eq_ignore_ascii_case(expected),
        |message| message_text(message, content_key),
        convert,
    )
}

/// Adjacent prompt/completion pairs, converting each extracted text with
/// `convert`.
///
/// The text extractor is a parameter because the two formats that pair messages
/// disagree on normalization: `hf_conversation` strips the `<image>` marker and
/// trims (`hf_conversation.py:96`), while `sharegpt` keeps each authored `value`
/// byte-for-byte (`sharegpt.py:190-213`). Extracting the rule at the call site
/// keeps one adjacency walk while letting each format apply its own.
///
/// A caller that only reads the text (ShareGPT tokenizes and interns it) can
/// keep the borrow and skip the per-pair copies; a caller that stores the text
/// owns it by passing [`Cow::into_owned`].
fn adjacent_pairs<'a, T, C: Default + Extend<(T, T)>>(
    messages: &[&'a Map<String, Value>],
    role_key: &str,
    (prompt_role, completion_role): (&str, &str),
    keep: impl Fn(&Map<String, Value>) -> bool,
    role_matches: impl Fn(&str, &str) -> bool,
    text: impl Fn(&'a Map<String, Value>) -> Option<Cow<'a, str>>,
    convert: impl Fn(Cow<'a, str>) -> T,
) -> C {
    pair_adjacent(
        messages.len(),
        |index| keep(messages[index]),
        |index| {
            messages[index]
                .get(role_key)
                .and_then(Value::as_str)
                .is_some_and(|role| role_matches(role, prompt_role))
        },
        |index| {
            messages[index]
                .get(role_key)
                .and_then(Value::as_str)
                .is_some_and(|role| role_matches(role, completion_role))
        },
        |index| text(messages[index]),
        convert,
    )
}

/// Member-subsequence walk shared by the borrowed `Value` messages and the owned typed
/// rows.
///
/// Only members participate: a message the caller excludes (a `system`, `tool`
/// or otherwise non-participating turn) neither pairs nor breaks the adjacency
/// of the members around it. A prompt followed by the next member as a
/// completion consumes both and advances past them; every other position
/// advances to the next member. Both callers must produce identical pairs, so
/// the walk lives here once.
fn pair_adjacent<'a, T, C: Default + Extend<(T, T)>>(
    message_count: usize,
    is_member: impl Fn(usize) -> bool,
    is_prompt: impl Fn(usize) -> bool,
    is_completion: impl Fn(usize) -> bool,
    text: impl Fn(usize) -> Option<Cow<'a, str>>,
    convert: impl Fn(Cow<'a, str>) -> T,
) -> C {
    /// The next index at or after `from` that participates in the walk.
    fn next_member(
        message_count: usize,
        from: usize,
        is_member: &impl Fn(usize) -> bool,
    ) -> Option<usize> {
        (from..message_count).find(|&index| is_member(index))
    }

    let mut pairs = C::default();
    let Some(mut index) = next_member(message_count, 0, &is_member) else {
        return pairs;
    };
    while let Some(following) = next_member(message_count, index + 1, &is_member) {
        if is_prompt(index)
            && is_completion(following)
            && let (Some(prompt), Some(completion)) = (text(index), text(following))
        {
            pairs.extend(std::iter::once((convert(prompt), convert(completion))));
            match next_member(message_count, following + 1, &is_member) {
                Some(next) => index = next,
                None => break,
            }
        } else {
            index = following;
        }
    }
    pairs
}

/// One message's authored text, byte-for-byte, or `None` when it is absent,
/// not a string, or empty.
///
/// This is the ShareGPT rule. `ShareGPTLoader._sharegpt_prompt_completion_pairs`
/// pairs the raw `value` strings and admits a pair whenever both are non-empty
/// (`sharegpt.py:190-213`); it never strips an `<image>` marker and never trims.
/// Only `hf_conversation` normalizes message text (`hf_conversation.py:96`), so
/// routing this path through [`normalized_message_text`] would rewrite the
/// prompt the user authored and give it a different input length than the
/// oracle's for the same file.
fn raw_message_text<'a>(
    message: &'a Map<String, Value>,
    content_key: &str,
) -> Option<Cow<'a, str>> {
    message
        .get(content_key)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(Cow::Borrowed)
}

/// One message's normalized text, borrowed from the source when the marker
/// strip and trim rewrite nothing.
fn message_text<'a>(message: &'a Map<String, Value>, content_key: &str) -> Option<Cow<'a, str>> {
    normalized_message_text(message.get(content_key).and_then(Value::as_str)?)
}

/// One message text normalized for pairing: the `<image>` marker stripped and
/// surrounding whitespace trimmed.
///
/// This is the `hf_conversation` rule only (`hf_conversation.py:96`). ShareGPT
/// must not use it — see [`raw_message_text`].
fn normalized_message_text(text: &str) -> Option<Cow<'_, str>> {
    // The marker strip is the only rewrite. When the source carries neither
    // the marker nor surrounding whitespace, no copy is needed at all; the
    // `replace(...).trim().to_string()` spelling copies the text twice.
    if !text.contains("<image>") {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        return Some(if trimmed.len() == text.len() {
            Cow::Borrowed(text)
        } else {
            Cow::Owned(trimmed.to_owned())
        });
    }
    let replaced = text.replace("<image>", "");
    let trimmed = replaced.trim();
    (!trimmed.is_empty()).then(|| Cow::Owned(trimmed.to_owned()))
}

pub(super) fn format_template(
    template: &str,
    values: &Map<String, Value>,
    origin: &impl std::fmt::Display,
) -> Result<String> {
    // Parse the template into borrowed parts before writing any bytes, so the
    // output buffer can be sized once. A template that embeds a whole source
    // file otherwise grows through several reallocations, each copying
    // everything already written, and rendering each field through an owned
    // `String` copies it a second time on the way into the output.
    enum Part<'a> {
        Literal(&'a str),
        Field(&'a Value),
    }
    let mut parts: SmallVec<[Part<'_>; 8]> = SmallVec::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        parts.push(Part::Literal(&rest[..open]));
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            DatasetError::Validation(format!("{origin}: unmatched '{{' in prompt_template"))
        })?;
        let key = &after[..close];
        if key.is_empty() || key.contains(['{', '}']) {
            return Err(DatasetError::Validation(format!(
                "{origin}: invalid prompt_template field {key:?}"
            )));
        }
        let value = values.get(key).ok_or_else(|| {
            DatasetError::Validation(format!(
                "{origin}: prompt_template references missing column {key:?}"
            ))
        })?;
        parts.push(Part::Field(value));
        rest = &after[close + 1..];
    }
    if rest.contains('}') {
        return Err(DatasetError::Validation(format!(
            "{origin}: unmatched '}}' in prompt_template"
        )));
    }
    parts.push(Part::Literal(rest));

    // Text fields dominate; a non-text value is serialized while writing and
    // contributes nothing here, which only forgoes the pre-size for that part.
    let capacity = parts
        .iter()
        .map(|part| match part {
            Part::Literal(text) => text.len(),
            Part::Field(Value::String(text)) => text.len(),
            Part::Field(_) => 0,
        })
        .sum();
    let mut output = String::with_capacity(capacity);
    for part in parts {
        match part {
            Part::Literal(text) => output.push_str(text),
            Part::Field(Value::String(text)) => output.push_str(text),
            Part::Field(Value::Null) => {}
            Part::Field(value) => output.push_str(&value_text(value)?),
        }
    }
    Ok(output)
}

pub(super) fn value_text(value: &Value) -> Result<String> {
    match value {
        Value::String(value) => Ok(value.clone()),
        Value::Null => Ok(String::new()),
        value => serde_json::to_string(value).map_err(DatasetError::from),
    }
}

/// [`value_text`] with surrounding whitespace removed.
///
/// The `value_text(value)?.trim().to_string()` spelling copies a string value
/// twice (once into the owned text, once into the trimmed result); this copies
/// once when the value is already trimmed, which is the common prompt-list
/// case.
#[cfg(test)]
pub(super) fn trimmed_value_text(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => {
            let trimmed = text.trim();
            Ok(if trimmed.len() == text.len() {
                text.clone()
            } else {
                trimmed.to_owned()
            })
        }
        Value::Null => Ok(String::new()),
        value => {
            let serialized = serde_json::to_string(value)?;
            let trimmed = serialized.trim();
            Ok(if trimmed.len() == serialized.len() {
                serialized
            } else {
                trimmed.to_owned()
            })
        }
    }
}

/// The oracle's `str(t).strip() if t else ""` for prompt-list cells.
///
/// Borrow string cells until interning copies them; use the shared CPython
/// spelling for truthy non-strings and drop every Python-falsy JSON value.
///
/// Infallible: every arm has an answer, so a caller never has to invent an
/// error for a cell the oracle renders as text.
fn trimmed_text_cow(value: &Value) -> Cow<'_, str> {
    use aiperf_core::cpython_compat::repr::{python_strip, value_is_truthy, value_str};

    if !value_is_truthy(value) {
        return Cow::Borrowed("");
    }
    match value {
        Value::String(text) => Cow::Borrowed(python_strip(text)),
        value => {
            let rendered = value_str(value);
            let trimmed = python_strip(&rendered);
            if trimmed.len() == rendered.len() {
                Cow::Owned(rendered)
            } else {
                Cow::Owned(trimmed.to_owned())
            }
        }
    }
}

pub(super) fn validate_message_values(
    messages: &[Value],
    origin: &impl std::fmt::Display,
) -> Result<()> {
    if messages.is_empty()
        || messages.iter().any(|message| {
            !message.is_object() || !message.get("role").is_some_and(Value::is_string)
        })
    {
        return Err(DatasetError::Validation(format!(
            "{origin}: messages must be non-empty objects with roles"
        )));
    }
    Ok(())
}

pub(super) fn require_object<'a>(
    value: &'a Value,
    origin: &impl std::fmt::Display,
) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| DatasetError::Validation(format!("{origin}: dataset row must be an object")))
}

pub(super) fn required_string<'a>(
    object: &'a Map<String, Value>,
    field: &str,
    origin: &impl std::fmt::Display,
) -> Result<&'a str> {
    object
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            DatasetError::Validation(format!("{origin}: {field} must be a non-empty string"))
        })
}

pub(super) fn string_option(config: &ComposeConfig, key: &str) -> Option<String> {
    config
        .format_options
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// [`string_option`] over a loader's own option map.
///
/// A loader that chooses its decode shape from a format option reads the same
/// map the composer later reads through [`ComposeConfig::format_options`], so
/// the two always agree on the column names.
pub(super) fn load_string_option(
    config: &crate::dataset::loader::LoadConfig,
    key: &str,
) -> Option<String> {
    config
        .options
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
}

pub(super) fn bool_option(config: &ComposeConfig, key: &str, default: bool) -> Result<bool> {
    config
        .format_options
        .get(key)
        .map(|value| {
            // An authored Config-v2 option is a JSON boolean, while a
            // `--dataset-filter key=value` pair always merges a JSON string
            // (`merge_dataset_filters`). Accept both so the filter channel —
            // the only way a file dataset can carry a loader option — reaches
            // the composer instead of failing type validation.
            value
                .as_bool()
                .or_else(|| {
                    value
                        .as_str()
                        .and_then(|text| text.trim().parse::<bool>().ok())
                })
                .ok_or_else(|| {
                    DatasetError::Validation(format!("format option {key} must be boolean"))
                })
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

pub(super) fn usize_option(config: &ComposeConfig, key: &str, default: usize) -> Result<usize> {
    config
        .format_options
        .get(key)
        .map(|value| {
            // An authored Config-v2 option is a JSON number, while a
            // `--dataset-filter key=value` pair always merges a JSON string
            // (`merge_dataset_filters`). Accept both, the same way
            // `HfAutoComposer` already accepts `output_len` in either form: the
            // filter channel is the only way a file dataset can carry a loader
            // option, and the documented `--dataset-filter
            // max_prompt_tokens=8192` example would otherwise fail type
            // validation before the budget was ever consulted.
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .or_else(|| {
                    value
                        .as_str()
                        .and_then(|text| text.trim().parse::<usize>().ok())
                })
                .ok_or_else(|| {
                    DatasetError::Validation(format!("format option {key} must be usize"))
                })
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

/// Per-row token-length admission bounds shared by the public dataset
/// composers. Rows whose prompt (and, for pair formats, completion) fall
/// outside these are dropped. Defaults reproduce the per-composer literals:
/// 4 / 1024 / 2048.
pub(super) struct TokenBudget {
    min_length: usize,
    max_prompt: usize,
    max_total: usize,
}

impl TokenBudget {
    pub(super) fn from_config(config: &ComposeConfig) -> Result<Self> {
        Ok(Self {
            min_length: usize_option(config, "min_sequence_tokens", 4)?,
            max_prompt: usize_option(config, "max_prompt_tokens", 1024)?,
            max_total: usize_option(config, "max_total_tokens", 2048)?,
        })
    }

    /// Whether the prompt length is within `[min_length, max_prompt]`.
    pub(super) fn prompt_ok(&self, prompt_len: usize) -> bool {
        prompt_len >= self.min_length && prompt_len <= self.max_prompt
    }

    /// Whether prompt + output stays within `max_total`.
    pub(super) fn total_ok(&self, prompt_len: usize, output_len: usize) -> bool {
        prompt_len + output_len <= self.max_total
    }

    /// Full prompt/completion-pair admission (ShareGPT / multi-turn semantics):
    /// prompt bounds, the total cap, and — unless `skip_min_output` (an authored
    /// output-length distribution overrides it) — a completion minimum length.
    pub(super) fn pair_ok(
        &self,
        prompt_len: usize,
        completion_len: usize,
        skip_min_output: bool,
    ) -> bool {
        self.prompt_ok(prompt_len)
            && (skip_min_output || completion_len >= self.min_length)
            && self.total_ok(prompt_len, completion_len)
    }
}

/// A JSON member a composer never reads, checked under the rules a whole-row
/// `Value` decode applied and then discarded.
///
/// `serde::de::IgnoredAny` skips numbers and nesting without the range and
/// recursion limits `Value` enforces, which would widen what a load accepts.
/// Every typed row decoder that keeps one column and drops the rest uses this
/// for the dropped members so its acceptance set stays identical to the
/// borrowed `Value` path's.
pub(super) struct ValidatedIgnored;

impl<'de> serde::Deserialize<'de> for ValidatedIgnored {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct IgnoredVisitor;
        impl<'de> serde::de::Visitor<'de> for IgnoredVisitor {
            type Value = ValidatedIgnored;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("any valid JSON value")
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedIgnored)
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedIgnored)
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedIgnored)
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedIgnored)
            }
            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedIgnored)
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(ValidatedIgnored)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut values: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                drain_seq(&mut values)?;
                Ok(ValidatedIgnored)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut members: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                // `Value` interprets a first key of [`RAW_VALUE_KEY`] as
                // embedded JSON and parses the string it carries. Skipping that
                // string unread would accept a document the `Value` reader
                // rejects. Returning without draining the map leaves any
                // trailing entries for the parser to reject, which is also what
                // `Value` does.
                if let Some(key) = members.next_key::<IgnoredKey>()? {
                    if key.is_raw_value {
                        let embedded: String = members.next_value()?;
                        serde_json::from_str::<Value>(&embedded)
                            .map_err(serde::de::Error::custom)?;
                        return Ok(ValidatedIgnored);
                    }
                    members.next_value::<ValidatedIgnored>()?;
                }
                drain_map(&mut members)?;
                Ok(ValidatedIgnored)
            }
        }
        deserializer.deserialize_any(IgnoredVisitor)
    }
}

/// The first-position key `serde_json::Value` treats as embedded JSON when its
/// `raw_value` feature is enabled.
pub(super) const RAW_VALUE_KEY: &str = "$serde_json::private::RawValue";

/// A map key classified by whether it is the first-position raw-value sentinel.
struct IgnoredKey {
    is_raw_value: bool,
}

impl<'de> serde::Deserialize<'de> for IgnoredKey {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct KeyVisitor;
        impl<'de> serde::de::Visitor<'de> for KeyVisitor {
            type Value = IgnoredKey;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string key")
            }

            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<IgnoredKey, E> {
                Ok(IgnoredKey {
                    is_raw_value: value == RAW_VALUE_KEY,
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

/// Drain a sequence of [`ValidatedIgnored`] elements.
pub(super) fn drain_seq<'de, A: serde::de::SeqAccess<'de>>(
    values: &mut A,
) -> std::result::Result<(), A::Error> {
    while values.next_element::<ValidatedIgnored>()?.is_some() {}
    Ok(())
}

/// Drain a map of [`ValidatedIgnored`] members.
pub(super) fn drain_map<'de, A: serde::de::MapAccess<'de>>(
    members: &mut A,
) -> std::result::Result<(), A::Error> {
    while members
        .next_entry::<ValidatedIgnored, ValidatedIgnored>()?
        .is_some()
    {}
    Ok(())
}

/// A JSON string that borrows from the input when the reader can lend it.
///
/// The blanket `Deserialize` impl for `Cow` always allocates, so a typed row
/// that keeps a prompt column would copy every string. This is the visitor
/// `#[serde(borrow)]` generates, available to the hand-written row decoders
/// that cannot use the derive.
pub(super) struct BorrowedStr<'a>(pub(super) Cow<'a, str>);

impl<'de> serde::Deserialize<'de> for BorrowedStr<'de> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BorrowedStrVisitor;

        impl<'de> serde::de::Visitor<'de> for BorrowedStrVisitor {
            type Value = BorrowedStr<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string")
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                value: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Borrowed(value)))
            }

            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(value.to_owned())))
            }

            fn visit_string<E: serde::de::Error>(
                self,
                value: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(value)))
            }
        }

        deserializer.deserialize_str(BorrowedStrVisitor)
    }
}

/// Whether a local path is read with JSONL framing rather than the whole-
/// document, Parquet, or CSV readers.
///
/// `to_string_lossy`, not `to_str`: a non-UTF-8 path would otherwise yield
/// `None` and be routed to JSONL framing, where the generic router had
/// accepted it as CSV/Parquet by splitting its lossy string form.
pub(super) fn uses_jsonl_framing(path: &std::path::Path) -> bool {
    let extension = path
        .to_string_lossy()
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase());
    !matches!(extension.as_deref(), Some("json" | "parquet" | "csv"))
}

/// Whether this source yields authored per-row JSON, so the shared public
/// reader can offer each row to a format's typed decoder.
///
/// Parquet and CSV are decoded column-wise into `Value`s and never expose an
/// authored row line, so a typed decoder cannot run on them. Every other
/// source — a JSONL/JSON path, an in-memory body, a URL, or a Hugging Face
/// `/rows` page or revision artifact — does.
///
/// This is the source half of a public format's typed-decode gate. The other
/// half is the format's own row shape (see each loader's predicate), and the
/// two are combined by the predicate the production-path reachability guard
/// (`crate::dataset::public_formats::production_path_tests`) asks.
pub(super) fn source_yields_authored_rows(source: &DatasetSource) -> bool {
    match source {
        DatasetSource::Path(path) => {
            let extension = path
                .to_string_lossy()
                .rsplit_once('.')
                .map(|(_, extension)| extension.to_ascii_lowercase());
            !matches!(extension.as_deref(), Some("parquet" | "csv"))
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::media::{InlineMediaResolver, MediaResolver};
    use serde_json::json;

    #[tokio::test]
    async fn public_url_error_uses_the_tag_and_redacted_source() {
        let config = LoadConfig::new(DatasetSource::Url(
            "https://user:password@example.invalid/data?api_key=secret".to_owned(),
        ));
        let error = with_public_download_context(&config, "ShareGPT", async {
            Err::<(), _>(DatasetError::HttpStatus {
                status: 503,
                message: "controlled failure".to_owned(),
                error_code: None,
                error_type: "Service Unavailable".to_owned(),
                public_message: None,
            })
        })
        .await
        .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("Failed to download ShareGPT dataset from https://"),
            "{message}"
        );
        assert!(
            message.contains("HTTP 503 Service Unavailable: controlled failure"),
            "{message}"
        );
        for secret in ["user:password", "password", "api_key=secret", "secret"] {
            assert!(!message.contains(secret), "leaked {secret:?}: {message}");
        }
        assert!(
            message.contains(aiperf_core::model::exchange::redact::REDACTED_VALUE),
            "the redaction marker must replace URL credentials: {message}"
        );
    }

    #[test]
    fn hf_mpo_bytes_are_inlined_as_single_frame_primary_jpeg() {
        let encoded = encode_hf_media_bytes(
            MediaKind::Image,
            &aiperf_test_support::media::two_frame_mpo(),
            Some("photo.mpo"),
        )
        .unwrap();
        assert!(encoded.starts_with("data:image/jpeg;base64,"));
        let payload = encoded.split_once(',').unwrap().1;
        let decoded = STANDARD.decode(payload).unwrap();
        aiperf_test_support::media::assert_single_frame_primary_jpeg(&decoded);
    }

    #[test]
    fn prompt_list_cells_follow_python_truthiness_and_string_spelling() {
        for value in [
            json!(0),
            json!(-0.0),
            json!(false),
            Value::Null,
            json!([]),
            json!({}),
        ] {
            assert_eq!(trimmed_text_cow(&value), "", "{value:?}");
        }
        for (value, expected) in [
            (json!(true), "True"),
            (json!(1), "1"),
            (json!([false, "x"]), "[False, 'x']"),
            (json!({"x": false}), "{'x': False}"),
            (json!("\u{1c} prompt \u{1f}"), "prompt"),
        ] {
            assert_eq!(trimmed_text_cow(&value), expected);
        }
    }

    /// A non-participating message between a prompt and its reply must not
    /// break the pair.
    ///
    /// The oracle filters to the participating roles before walking adjacency —
    /// `role_msgs = [c for c in messages if c.get("from") in ("human", "gpt")]`
    /// (`hf_conversation.py:131`) and `chat_messages = [msg for msg in messages
    /// if (msg.get("role") or "").lower() != "system"]`
    /// (`hf_conversation.py:152-154`) — so an interleaved `system` message is
    /// skipped rather than ending the walk. In the `from` branch every
    /// non-`human`/`gpt` role is skipped; in the `role` branch only `system`
    /// is, so a `tool` message stays a member and still breaks adjacency
    /// (pinned by `hf_message_pairs_keep_role_branch_tool_messages_as_members`).
    #[test]
    fn hf_message_pairs_skip_non_participating_messages() {
        let from_row: Value = json!([
            {"from": "human", "value": "q"},
            {"from": "system", "value": "you are helpful"},
            {"from": "gpt", "value": "a"}
        ]);
        let from_messages: Vec<&Map<String, Value>> = from_row
            .as_array()
            .expect("array")
            .iter()
            .map(|value| value.as_object().expect("object"))
            .collect();
        assert_eq!(
            hf_message_pairs(&from_messages, "value"),
            vec![("q".to_owned(), "a".to_owned())]
        );

        let role_row: Value = json!([
            {"role": "user", "content": "q"},
            {"role": "system", "content": "you are helpful"},
            {"role": "assistant", "content": "a"}
        ]);
        let role_messages: Vec<&Map<String, Value>> = role_row
            .as_array()
            .expect("array")
            .iter()
            .map(|value| value.as_object().expect("object"))
            .collect();
        assert_eq!(
            hf_message_pairs(&role_messages, "content"),
            vec![("q".to_owned(), "a".to_owned())]
        );

        // The oracle lowercases both roles before comparing them.
        let cased_row: Value = json!([
            {"role": "User", "content": "q"},
            {"role": "Assistant", "content": "a"}
        ]);
        let cased_messages: Vec<&Map<String, Value>> = cased_row
            .as_array()
            .expect("array")
            .iter()
            .map(|value| value.as_object().expect("object"))
            .collect();
        assert_eq!(
            hf_message_pairs(&cased_messages, "content"),
            vec![("q".to_owned(), "a".to_owned())]
        );
    }

    #[test]
    fn hf_message_pairs_fall_back_only_when_from_pairs_are_empty() {
        let openai = json!([
            {"role": "user", "content": "openai prompt"},
            {"role": "System", "content": "skip me"},
            {"role": "assistant", "content": "openai answer"}
        ]);
        for (from, expected) in [
            (json!([{"from": "human", "content": "orphan"}]), "openai"),
            (
                json!([
                    {"from": "human", "content": " "},
                    {"from": "gpt", "content": "from answer"}
                ]),
                "openai",
            ),
            (
                json!([
                    {"from": "human", "content": "from prompt"},
                    {"from": "gpt", "content": "from answer"}
                ]),
                "from",
            ),
        ] {
            let mut row = from.as_array().expect("array").clone();
            row.extend(openai.as_array().expect("array").iter().cloned());
            let messages = normalize_hf_messages(&row);
            assert_eq!(
                hf_message_pairs(&messages, "content"),
                vec![(format!("{expected} prompt"), format!("{expected} answer"))]
            );
        }
    }

    /// Unlike OpenAI `role`, ShareGPT `from` is case-sensitive in both the
    /// membership filter and the pair comparison (oracle hf_conversation.py:128-137).
    #[test]
    fn hf_message_pairs_keep_from_roles_case_sensitive() {
        assert!(!str_eq("Human", "human"));
        assert!(!str_eq("GPT", "gpt"));
        for (human, gpt) in [("Human", "gpt"), ("human", "GPT"), ("Human", "GPT")] {
            let row = json!([
                {"from": human, "value": "q"},
                {"from": gpt, "value": "a"}
            ]);
            let messages = normalize_hf_messages(row.as_array().expect("array"));
            assert!(
                hf_message_pairs(&messages, "value").is_empty(),
                "mixed-case from roles must not form a pair: {human}/{gpt}"
            );
        }
    }

    /// The oracle lowercases each role before comparing it to `system`
    /// (`hf_conversation.py:152-154`), so an interposed `System` or `SYSTEM`
    /// message is skipped exactly like lowercase `system`.
    ///
    /// The implementation matches with `eq_ignore_ascii_case`; this pins the
    /// case variants the oracle admits, asserting the complete pair list for a
    /// corpus that carries a second pair after the interposed message.
    #[test]
    fn hf_message_pairs_skip_case_variant_system_messages() {
        for system_role in ["System", "SYSTEM", "sYsTeM"] {
            let row: Value = json!([
                {"role": "user", "content": "q1"},
                {"role": system_role, "content": "you are helpful"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "a2"}
            ]);
            let messages: Vec<&Map<String, Value>> = row
                .as_array()
                .expect("array")
                .iter()
                .map(|value| value.as_object().expect("object"))
                .collect();
            assert_eq!(
                hf_message_pairs(&messages, "content"),
                vec![
                    ("q1".to_owned(), "a1".to_owned()),
                    ("q2".to_owned(), "a2".to_owned()),
                ],
                "an interposed {system_role:?} must be skipped, not end the walk"
            );
        }
    }

    /// An OpenAI-style `tool` message still breaks adjacency in the `role`
    /// branch, matching the oracle.
    ///
    /// The oracle's `role` arm drops only `system` messages
    /// (`hf_conversation.py:152-154`), so a `tool` message stays in
    /// `chat_messages` and ends the `user`/`assistant` adjacency; the pair is
    /// not formed. The `from` arm instead filters to `from in {human, gpt}`
    /// (`hf_conversation.py:131`), so the same `tool` message there is skipped
    /// and the pair survives. Both behaviours are pinned so a later widening of
    /// the `role`-branch keep predicate cannot silently start pairing across a
    /// tool result.
    #[test]
    fn hf_message_pairs_keep_role_branch_tool_messages_as_members() {
        let role_row: Value = json!([
            {"role": "user", "content": "q"},
            {"role": "tool", "content": "{\"result\":\"Paris\"}"},
            {"role": "assistant", "content": "a"}
        ]);
        let role_messages: Vec<&Map<String, Value>> = role_row
            .as_array()
            .expect("array")
            .iter()
            .map(|value| value.as_object().expect("object"))
            .collect();
        assert!(
            hf_message_pairs(&role_messages, "content").is_empty(),
            "a role-branch tool message must still break the pair"
        );

        let from_row: Value = json!([
            {"from": "human", "value": "q"},
            {"from": "tool", "value": "{\"result\":\"Paris\"}"},
            {"from": "gpt", "value": "a"}
        ]);
        let from_messages: Vec<&Map<String, Value>> = from_row
            .as_array()
            .expect("array")
            .iter()
            .map(|value| value.as_object().expect("object"))
            .collect();
        assert_eq!(
            hf_message_pairs(&from_messages, "value"),
            vec![("q".to_owned(), "a".to_owned())],
            "the from branch filters to human/gpt before walking, so tool is skipped"
        );
    }

    fn estimate_of(header: &[u8], source_len: u64) -> HfRowImageEstimate {
        let estimate =
            aiperf_core::transport_http_wire::transport::inline_media::jpeg_normalization_estimate(
                header, source_len,
            )
            .expect("a readable header");
        HfRowImageEstimate {
            working_set_bytes: estimate.working_set_bytes,
            retained_bytes: estimate.retained_bytes,
        }
    }

    fn sum(a: HfRowImageEstimate, b: HfRowImageEstimate) -> HfRowImageEstimate {
        HfRowImageEstimate {
            working_set_bytes: a.working_set_bytes + b.working_set_bytes,
            retained_bytes: a.retained_bytes + b.retained_bytes,
        }
    }

    /// The row estimate matches the header estimate for every HF bytes shape
    /// `media_from_value` normalizes, sums a row's cells, visits only the one
    /// level of cells the loader visits, and weighs references and unreadable
    /// cells as nothing.
    #[test]
    fn hf_image_cells_estimate_follows_every_bytes_cell_shape() {
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::new(40, 30))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let encoded = STANDARD.encode(&png);
        let whole = estimate_of(&png, png.len() as u64);
        // The base64 length rounds the source to whole quanta.
        let from_text = estimate_of(&png, (encoded.len() as u64 / 4) * 3);

        let cell = json!({ "bytes": encoded });
        assert_eq!(hf_image_cells_estimate(Some(&cell), false), Some(from_text));
        let data_url = json!({ "bytes": format!("data:image/png;base64,{encoded}") });
        assert_eq!(
            hf_image_cells_estimate(Some(&data_url), false),
            Some(from_text)
        );
        let array = json!({ "bytes": png.iter().map(|byte| u64::from(*byte)).collect::<Vec<_>>() });
        assert_eq!(hf_image_cells_estimate(Some(&array), false), Some(whole));
        let row = json!([cell.clone(), array.clone(), "https://example.invalid/x.png"]);
        assert_eq!(
            hf_image_cells_estimate(Some(&row), false),
            Some(sum(from_text, whole)),
            "a row's cells accumulate; a URL reference weighs nothing"
        );
        // `media_from_value` reads one level of cells; a nested array is not
        // normalized, so it must not size the prepass.
        let nested = json!([[cell.clone()]]);
        assert_eq!(
            hf_image_cells_estimate(Some(&nested), false),
            Some(HfRowImageEstimate::default())
        );

        for nothing in [
            json!("https://example.invalid/x.png"),
            json!({ "path": "/data/x.png" }),
            json!({ "bytes": "" }),
            json!({ "bytes": null }),
            json!({ "bytes": "!!not base64!!" }),
            json!({ "bytes": STANDARD.encode(b"not an image") }),
            json!({ "bytes": [1, 2, 300] }),
        ] {
            assert_eq!(
                hf_image_cells_estimate(Some(&nothing), true),
                Some(HfRowImageEstimate::default()),
                "{nothing}"
            );
        }
        assert_eq!(
            hf_image_cells_estimate(None, true),
            Some(HfRowImageEstimate::default())
        );
    }

    /// Non-ASCII text in a bytes cell is invalid base64, not a reason to
    /// panic: the prefix is cut on bytes, so a cut inside a multi-byte
    /// character still reaches the base64 decoder, which rejects it.
    #[test]
    fn hf_image_cells_estimate_tolerates_non_ascii_bytes_text() {
        // "€€" is six UTF-8 bytes; a four-byte cut lands inside the second
        // character, where slicing the `str` panics.
        for text in ["€€", "abcéx", "data:image/png;base64,€€€€€€€€"] {
            let cell = json!({ "bytes": text });
            assert_eq!(
                hf_image_cells_estimate(Some(&cell), true),
                Some(HfRowImageEstimate::default()),
                "{text}"
            );
        }
    }

    /// A JPEG whose frame header lies past the decoded prefix (behind two
    /// maximal metadata segments) is deferred by a prefix-only pass and
    /// estimated from the whole cell when the caller allows it.
    #[test]
    fn hf_image_cells_estimate_defers_headers_past_the_prefix() {
        use aiperf_core::transport_http_wire::transport::inline_media::jpeg_normalization_estimate;
        let mut jpeg = Vec::new();
        image::DynamicImage::ImageRgb8(image::RgbImage::new(48, 16))
            .write_to(
                &mut std::io::Cursor::new(&mut jpeg),
                image::ImageFormat::Jpeg,
            )
            .unwrap();
        // Insert two APP15 segments of the maximum length right after SOI.
        let mut padded = jpeg[..2].to_vec();
        for _ in 0..2 {
            padded.extend_from_slice(&[0xFF, 0xEF, 0xFF, 0xFF]);
            padded.extend(std::iter::repeat_n(0_u8, 0xFFFF - 2));
        }
        padded.extend_from_slice(&jpeg[2..]);
        assert!(padded.len() > HF_IMAGE_HEADER_PREFIX_BYTES * 2);
        assert_eq!(
            jpeg_normalization_estimate(
                &padded[..HF_IMAGE_HEADER_PREFIX_BYTES],
                padded.len() as u64
            ),
            None,
            "control: the prefix alone must not reach the frame header"
        );
        let whole = estimate_of(&padded, padded.len() as u64);

        let array =
            json!({ "bytes": padded.iter().map(|byte| u64::from(*byte)).collect::<Vec<_>>() });
        let text = json!({ "bytes": STANDARD.encode(&padded) });
        for cell in [&array, &text] {
            assert_eq!(
                hf_image_cells_estimate(Some(cell), false),
                None,
                "a prefix-only pass defers the whole-cell read"
            );
            assert_eq!(hf_image_cells_estimate(Some(cell), true), Some(whole));
        }
    }

    // The allocation probe below reads `aiperf_core::host_probe::allocation_probe`,
    // which the crate's unit-test binary already feeds through the
    // `#[global_allocator]` installed in `crate::test_counting_allocator`
    // (`lib.rs`). Installing a second counting allocator here would collide
    // ("cannot define multiple global allocators"); this test needs no local
    // one because that crate-level allocator counts the same allocations.

    /// A media reference is interned without an intermediate copy per row.
    ///
    /// One URL costs three allocations per row as measured here; a copying
    /// path would add a cloned `String` in `AuthoredMedia.contents` and a
    /// `Bytes` copy out of it. `media_from_value` borrows the row's string
    /// and the inline resolver returns a slice of it. This test measures
    /// a multi-row fixture through the real borrow-and-resolve path, so the
    /// bound separates the three-per-row cost from a copying path's five.
    #[test]
    fn media_references_are_interned_without_an_intermediate_copy() {
        const ROWS: u64 = 16;
        let values: Vec<Value> = (0..ROWS)
            .map(|row| Value::String(format!("https://example.invalid/{row}.mp4")))
            .collect();

        let probe = aiperf_core::host_probe::allocation_probe::AllocationProbe::start();
        for value in &values {
            let groups = media_from_value(Some(value), MediaKind::Video).expect("media");
            for group in groups {
                for content in group.contents {
                    let resolved = InlineMediaResolver
                        .resolve(group.kind, &content)
                        .expect("resolve");
                    assert_eq!(resolved.as_ref(), content.as_bytes());
                }
            }
        }
        let sample = probe.finish();

        // Measured: three allocations per row after the change, five before.
        // Four leaves headroom in both directions, so a future unrelated change
        // cannot make this pass by drifting the per-row container count.
        assert!(
            sample.allocation_count <= 4 * ROWS,
            "a media reference still costs an extra copy: {} allocations for \
             {ROWS} rows",
            sample.allocation_count
        );
    }

    /// The arena receives exactly the authored reference bytes.
    ///
    /// Borrowing must not change what is interned: a URL string and an
    /// object-form reference have to reach the content-addressed store as the
    /// same bytes they authored. Interning the resolver's result and the
    /// authored bytes under the same media kind must produce the same handle,
    /// which is the store's own statement that content and metadata agree.
    #[test]
    fn media_arena_holds_the_authored_reference_bytes() {
        let values = [
            json!("https://example.invalid/clips/00000.mp4"),
            json!({"src": "https://example.invalid/clips/00001.mp4"}),
            json!({"url": "https://example.invalid/clips/00002.mp4"}),
        ];
        let mut segments = LayeredSegmentBuilder::new();
        for value in &values {
            let groups = media_from_value(Some(value), MediaKind::Video).expect("media");
            assert_eq!(groups.len(), 1, "{value}");
            for group in groups {
                for content in group.contents {
                    let resolved = InlineMediaResolver
                        .resolve(group.kind, &content)
                        .expect("resolve");
                    let from_resolver = segments
                        .intern_media(group.kind, resolved.as_ref())
                        .expect("intern resolved");
                    let from_authored = segments
                        .intern_media(group.kind, content.as_bytes())
                        .expect("intern authored");
                    assert_eq!(from_resolver, from_authored, "{value}");
                }
            }
        }
    }

    fn message(content: Value) -> Map<String, Value> {
        json!({"role": "user", "content": content})
            .as_object()
            .expect("message object")
            .clone()
    }

    /// The single-copy fast path keeps the oracle's
    /// `replace("<image>", "").trim()` semantics on every shape.
    #[test]
    fn message_text_strips_the_marker_and_surrounding_whitespace() {
        for (content, expected) in [
            (json!("plain text"), Some("plain text")),
            (json!("  padded  "), Some("padded")),
            (json!("<image>marker"), Some("marker")),
            (json!("a<image>b"), Some("ab")),
            (json!("  <image>  "), None),
            (json!("   "), None),
            (json!(""), None),
            (json!(7), None),
        ] {
            assert_eq!(
                message_text(&message(content.clone()), "content").as_deref(),
                expected,
                "{content}"
            );
        }
    }

    #[test]
    fn hf_message_pairs_filter_from_roles_before_testing_fallback() {
        for content_key in ["content", "value"] {
            for stranger_from in [json!(null), json!("tool"), json!("Human"), json!(7)] {
                let row = json!([
                    {"from": "human", "role": "user", (content_key): "from prompt"},
                    {"from": stranger_from, "role": "user", (content_key): "wrong prompt"},
                    {"from": "gpt", "role": "assistant", (content_key): "from answer"}
                ]);
                let messages = normalize_hf_messages(row.as_array().expect("messages"));
                assert_eq!(
                    hf_message_pairs(&messages, content_key),
                    vec![("from prompt".into(), "from answer".into())]
                );
            }
        }
    }

    #[test]
    fn hf_message_pairs_fall_back_only_when_filtered_from_pairs_are_empty() {
        let openai = json!([
            {"role": "user", "content": "openai prompt"},
            {"role": "assistant", "content": "openai answer"}
        ]);
        for (from, expected) in [
            (json!([{"from": "human", "content": "orphan"}]), "openai"),
            (
                json!([
                    {"from": "human", "content": " "},
                    {"from": "gpt", "content": "from answer"}
                ]),
                "openai",
            ),
            (
                json!([
                    {"from": "human", "content": "from prompt"},
                    {"from": "gpt", "content": "from answer"}
                ]),
                "from",
            ),
        ] {
            let mut row = from.as_array().expect("array").clone();
            row.extend(openai.as_array().expect("array").iter().cloned());
            let messages = normalize_hf_messages(&row);
            assert_eq!(
                hf_message_pairs(&messages, "content"),
                vec![(format!("{expected} prompt"), format!("{expected} answer"))]
            );
        }
    }

    /// `trimmed_value_text` is exactly `value_text(value)?.trim()`.
    #[test]
    fn trimmed_value_text_matches_value_text_then_trim() {
        for value in [
            json!("plain"),
            json!("  padded  "),
            json!(""),
            json!(7),
            json!(true),
            json!(null),
            json!(["a", "b"]),
        ] {
            let expected = value_text(&value).expect("text").trim().to_owned();
            assert_eq!(
                trimmed_value_text(&value).expect("text"),
                expected,
                "{value}"
            );
        }
    }

    #[test]
    fn format_template_renders_every_field_kind() {
        let values = json!({
            "code": "print(1)",
            "change_request": "rename",
            "count": 3,
            "nothing": null,
        });
        let values = values.as_object().expect("object");
        assert_eq!(
            format_template("A {code} B {change_request} C", values, &"row").expect("render"),
            "A print(1) B rename C"
        );
        // A non-text value is serialized; a null contributes nothing.
        assert_eq!(
            format_template("[{count}][{nothing}]", values, &"row").expect("render"),
            "[3][]"
        );
        // A template with no fields is returned unchanged.
        assert_eq!(
            format_template("literal only", values, &"row").expect("render"),
            "literal only"
        );
    }

    #[test]
    fn format_template_rejects_malformed_templates() {
        let values = json!({ "code": "x" });
        let values = values.as_object().expect("object");
        for (template, needle) in [
            ("{code", "unmatched '{'"),
            ("code}", "unmatched '}'"),
            ("{}", "invalid prompt_template field"),
            ("{missing}", "missing column"),
        ] {
            let error = format_template(template, values, &"row").expect_err(template);
            assert!(
                error.to_string().contains(needle),
                "{template}: {error} expected to mention {needle}"
            );
        }
    }
}
