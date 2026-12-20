// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face dataset format implementations.

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::hf_detect::RowLayout;
use crate::dataset::huggingface::{
    HfLoadCursor, load_public_rows_capped, load_public_rows_capped_typed, load_public_rows_windowed,
};
use crate::dataset::loader::file::read_plain_file;
use crate::dataset::loader::{
    DatasetLoader, DatasetProbe, DatasetSource, HfAcquisitionRoute, HfInstructionRow, LoadConfig,
    RawRow, RowOrigin, TypedRowDecoder, TypedRowPayload, trim_jsonl_line_utf8,
    universal_jsonl_lines,
};
use crate::dataset::loaders::compose::{
    ComposeConfig, Composer, SessionIdGenerator, TurnFinalizer, WindowComposer,
    warn_on_short_conversation_cap,
};
use crate::dataset::model::{ContentGroup, Conversation, Turn};
use crate::dataset::public_formats::support::{
    AuthoredMedia, HfRowImageEstimate, PARALLEL_PREPASS_MIN_ROWS as SUPPORT_PREPASS_MIN_ROWS,
    PreparedMediaGroup, PreparedMediaRow, TokenBudget, ValidatedIgnored, bool_option,
    compose_media_turn, compose_text_turn, drain_seq, first_user_message, first_user_message_text,
    format_template, hf_image_cells_estimate, hf_message_pairs, hf_message_pairs_borrowed,
    intern_prepared_media_row, load_string_option, media_from_value, normalize_hf_messages,
    require_object, source_yields_authored_rows, string_option, uses_jsonl_framing, usize_option,
    value_text,
};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::{LayeredSegmentBuilder, MediaKind};
use async_trait::async_trait;
use rayon::prelude::*;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use smallvec::smallvec;
use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

/// One prepared pair: the prompt text, the reference completion length, and the
/// prompt's token count when a prepass measured it (so the composer does not
/// encode the prompt again).
///
/// Two prepasses produce this: the multi-turn budget prepass, which measures
/// against the token budget, and the single-turn instruction prepass, which
/// measures unconditionally and performs no budget check. The count is a
/// measured token count in both cases; it does not imply the pair passed a
/// budget.
type PreparedHfConversationPair = (String, Option<u32>, Option<u32>);
type PreparedHfConversationRows = Vec<Option<Vec<PreparedHfConversationPair>>>;

/// One prepared single-turn row: the row's first user message and the token
/// count the prepass measured for it.
///
/// The count travels with the text so the serial intern pass never encodes the
/// prompt a second time; it is the same `encode` result `compose_text_turn`
/// would have produced, just measured on the prepass pool.
type PreparedHfConversationSingleTurnRow = (String, u32);

/// One prepared generic instruction row: the prompt text the prepass had to
/// materialize, and the token count it measured.
///
/// Only a templated prompt is materialized — the template has to be expanded
/// into text before it can be encoded, and the serial pass reuses that text
/// instead of expanding it a second time. A plain string prompt stays borrowed
/// from the row, so its entry carries `None` and pays no per-row clone.
type PreparedInstructionRow = (Option<String>, u32);

/// One prepared auto-detected instruction row: the prompt text and the two
/// token counts the composer needs.
///
/// The prompt's token vector is only ever read for its length - the segment
/// store records the count - so the prepass keeps the count and lets the
/// vector free when the row is prepared. Retaining the vector kept four bytes
/// per prompt token of the whole corpus alive between the prepass and the
/// intern pass (about 200 MB at 250,000 rows) with no reader.
///
/// Named fields, not a positional tuple: both remaining counts are `u32`, so a
/// tuple would let a swapped pair compile and silently set `input_tokens` and
/// the interned token count from the completion's length.
///
/// The prompt text borrows the row's authored text whenever the layout exposes
/// it as a string (the flat, `turns`, and message shapes); only the joined shape
/// has to synthesize (and therefore own) its prompt. The intern pass copies the
/// text into the segment store anyway, so materializing an owned `String` here
/// would add one allocation and one prompt-sized copy per row for nothing.
///
/// Keeping the borrow in the prepared row - rather than re-extracting the
/// prompt in the intern pass - means the extraction runs once, on the parallel
/// prepass, instead of a second time on the serial intern path.
struct PreparedHfAutoRow<'a> {
    prompt: Cow<'a, str>,
    prompt_token_count: u32,
    output_tokens: u32,
}

/// Bound on the composer prepass pool's worker count.
///
/// The prepass work per row is a couple of short encodes, so its useful
/// parallelism is bounded by the corpus, not by the host's core count. The
/// global rayon pool is sized from the cores, and handing every row to it
/// spends the pass in thread startup and cross-thread scheduling once the host
/// has far more cores than the corpus has rows: the same 300-row prepass
/// measured 47 ms cold on a 192-worker global pool against 7.5 ms on eight
/// workers. A dedicated pool also leaves the global pool uninitialized for a
/// load that never needs it.
const PREPASS_MAX_THREADS: usize = 16;

/// Rows below which the instruction, single-turn, and auto-detected prepasses
/// run on the calling thread.
///
/// A worker pool's startup and wake-up cost is fixed while the per-row work
/// shrinks with the corpus, so a short load stays on the calling thread and
/// never starts a pool. The crossover depends on how much work a row carries, so
/// each caller passes the floor measured for its own arm; the four-encode
/// multi-turn arm crosses over earlier and uses
/// [`MULTI_TURN_PREPASS_MIN_ROWS`].
///
/// This floor covers the instruction prepass, the single-turn conversation
/// prepass, and the auto-detected `hf` prepass (`HfAutoComposer`). The first two
/// were measured on `end_to_end_dataset` with the production file-dataset path,
/// one fresh process per sample, `AIPERF_BENCH_COLD=1`, interleaved base/head
/// rounds at 16 workers:
///
/// | rows | cold, `hf_instruction` | cold, `hf_conversation` single-turn |
/// | ---: | --- | --- |
/// | 8 | 1.00 -> 2.11 ms (**+110%**) | 1.00 -> 2.13 ms (**+113%**) |
/// | 32 | 2.87 -> 2.91 ms (parity) | 3.06 -> 3.13 ms (parity) |
/// | 100 | 8.28 -> 4.21 ms (**-49%**) | 8.61 -> 4.60 ms (**-47%**) |
///
/// The auto-detected arm has no row in that measurement but reaches the same
/// helper. Measurements against the pooled baseline at 8, 16, 32, 64 and
/// 100 rows show the floor saves 43.8%
/// (1.91 -> 1.07 ms) at 8 rows and 18.2% (2.25 -> 1.84 ms) at 16, and is parity
/// from 32 rows up. It keeps the same 32-row floor.
///
/// 8 rows loses on the pool and 32 rows is already parity, so the floor is the
/// smallest measured size with no loss. It is deliberately *not* the sibling
/// prompt-list pool's 128 (`support.rs::PARALLEL_PREPASS_MIN_ROWS`): that pool
/// tokenizes several turns per row, while these arms encode one or two short
/// prompts, and a 128-row floor here would send the measured 100-row win back
/// to the calling thread.
pub(super) const PARALLEL_PREPASS_MIN_ROWS: usize = 32;

/// Rows below which the multi-turn conversation prepass runs on the calling
/// thread.
///
/// The multi-turn arm encodes two prompt/completion pairs per row, twice the
/// auto-detected `hf` arm and four times the instruction and single-turn arms,
/// so it repays the pool's fixed start-up cost at a smaller corpus. Measured
/// with the same instrument against the pooled baseline, interleaved
/// at 16 workers:
///
/// | rows | cold, `hf_conversation` multi-turn (base -> head) |
/// | ---: | --- |
/// | 8 | 2.00 -> 1.83 ms (**-8.5%**): serial wins, ranges disjoint |
/// | 16 | 2.75 -> 3.37 ms (**+22.8%**): serializing loses, ranges disjoint |
/// | 32 | 2.93 -> 3.14 ms: both take the pool, ranges overlap |
///
/// Applying [`PARALLEL_PREPASS_MIN_ROWS`] here gives up the pool at 16 rows,
/// a measured 22.8% loss against the pooled baseline. 16 is the smallest measured row count where the pool is not slower,
/// so the multi-turn prepass takes the pool from 16 rows.
pub(super) const MULTI_TURN_PREPASS_MIN_ROWS: usize = 16;

/// The bounded prepass pool, or `None` when its threads could not be started.
fn prepass_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        // `available_parallelism` honors the affinity mask and cgroup CPU quota,
        // so a CPU-limited pod does not size the pool from node CPUs.
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        rayon::ThreadPoolBuilder::new()
            .num_threads(cpus.clamp(1, PREPASS_MAX_THREADS))
            .thread_name(|index| format!("aiperf-hf-prepass-{index}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Run a per-row prepass over `rows` on the bounded prepass pool.
///
/// The result is index-aligned with `rows`, exactly as the serial loop it
/// replaces. A load below `min_rows` runs on the calling thread and never starts
/// the pool; each caller passes the floor measured for its own arm
/// ([`PARALLEL_PREPASS_MIN_ROWS`] or [`MULTI_TURN_PREPASS_MIN_ROWS`]).
fn run_prepass<T, F>(rows: &[RawRow], min_rows: usize, prepare: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(&RawRow) -> Result<T> + Sync,
{
    if rows.len() < min_rows {
        return run_prepass_on(None, rows, prepare);
    }
    run_prepass_on(prepass_pool(), rows, prepare)
}

/// The prepass body, with the pool supplied rather than discovered.
///
/// `None` means the work runs serially on the calling thread: either the load
/// is below its caller's floor, or no bounded pool could be started.
/// The serial arm is also the sibling pool's failure contract
/// (`support.rs::prepass_pool`): degrade to serial work rather than to rayon's
/// process-wide pool, which is unbounded and *panics* when its own lazy
/// initialization fails. A serial fallback always succeeds, so a pool-start
/// failure costs throughput instead of aborting the dataset build.
fn run_prepass_on<T, F>(
    pool: Option<&rayon::ThreadPool>,
    rows: &[RawRow],
    prepare: F,
) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(&RawRow) -> Result<T> + Sync,
{
    match pool {
        Some(pool) => pool.install(|| rows.par_iter().map(&prepare).collect::<Result<Vec<_>>>()),
        None => rows.iter().map(prepare).collect::<Result<Vec<_>>>(),
    }
}

/// [`run_prepass`] for a prepass whose result borrows the row it was prepared
/// from.
///
/// The prepass is a function item taking the per-corpus context separately,
/// not a closure capturing it: a closure's inferred return type cannot name its
/// argument's lifetime, so it cannot return a value that borrows the row.
///
/// The floor and the failure contract are [`run_prepass`]'s: a load below
/// `min_rows` runs on the calling thread and never starts the pool, and a pool
/// that could not be started also degrades to the calling thread rather than to
/// rayon's process-wide pool.
fn run_prepass_borrowing<'a, C, T, F>(
    rows: &'a [RawRow],
    context: &C,
    min_rows: usize,
    prepare: F,
) -> Result<Vec<T>>
where
    T: Send + 'a,
    F: Fn(&'a RawRow, &C) -> Result<T> + Sync,
    C: Sync,
{
    let pool = if rows.len() < min_rows {
        None
    } else {
        prepass_pool()
    };
    match pool {
        Some(pool) => pool.install(|| {
            rows.par_iter()
                .map(|row| prepare(row, context))
                .collect::<Result<Vec<_>>>()
        }),
        // The serial arm is the failure contract: degrade to the calling thread
        // rather than to rayon's process-wide pool, which is unbounded and
        // panics when its own lazy initialization fails.
        None => rows
            .iter()
            .map(|row| prepare(row, context))
            .collect::<Result<Vec<_>>>(),
    }
}

/// The prompt column the typed decode is allowed to take, when the loader
/// options permit it.
///
/// Single owner of the option half of the gate, shared with the
/// production-path reachability guard (`crate::dataset::public_formats::production_path_tests`). The
/// gate has two independent blockers: the loader options must not ask for
/// anything the prompt-column-only decode cannot supply (`prompt_template` or a
/// media column), *and* the source must yield authored per-row JSON. Since the
/// typed decoder runs on every source branch of the shared public reader,
/// this option answer is the whole gate for a `HuggingFace`/`Url` catalog key.
pub(crate) fn hf_instruction_typed_prompt_column(config: &LoadConfig) -> Option<String> {
    if load_string_option(config, "prompt_template").is_some()
        || load_string_option(config, "image_column").is_some()
        || load_string_option(config, "video_column").is_some()
        || load_string_option(config, "audio_column").is_some()
    {
        return None;
    }
    load_string_option(config, "prompt_column")
}

/// The local JSONL path whose load takes the dedicated in-place reader, or
/// `None` when the shared public reader carries the typed decoder instead.
///
/// The in-place reader is the local-file route; every other source — including
/// every `--public-dataset` catalog key — is decoded by
/// [`load_public_rows_typed`] with [`hf_instruction_decoder`].
pub(crate) fn hf_instruction_typed_jsonl_path(config: &LoadConfig) -> Option<&std::path::Path> {
    let DatasetSource::Path(path) = &config.source else {
        return None;
    };
    if !uses_jsonl_framing(path) || hf_instruction_typed_prompt_column(config).is_none() {
        return None;
    }
    Some(path.as_path())
}

/// Whether this configuration takes the typed `hf_instruction_response`
/// decode at all.
///
/// Two independent blockers, and both matter for catalog keys: the loader
/// options must permit the prompt-column-only decode
/// ([`hf_instruction_typed_prompt_column`]), and the source must yield authored
/// per-row JSON ([`source_yields_authored_rows`]). Every catalog key is a
/// `HuggingFace` source, so the source half is satisfied; the three keys that
/// ask for a `prompt_template` or a media column are not.
///
/// Single owner of the fast-path gate: [`HfInstructionDatasetLoader`] branches
/// on it, and the production-path reachability guard
/// (`crate::dataset::public_formats::production_path_tests`) asks the same question of every
/// `--public-dataset` key.
pub(crate) fn hf_instruction_takes_typed_decode(config: &LoadConfig) -> bool {
    hf_instruction_typed_prompt_column(config).is_some()
        && source_yields_authored_rows(&config.source)
}

/// Same-binary switch for the generic-route instruction prepass.
///
/// `0`, `false`, or `off` runs the `/rows`-served instruction encode
/// serially on the calling thread — the pre-fan-out shape. Any other value,
/// or unset, keeps the bounded-pool prepass. Read on every load and never
/// cached, so a controlled A/B can toggle it inside one binary.
///
/// @env type: 0|false|off disables
/// @env default: const
/// @env description: Same-binary switch for the hf_instruction_response generic-route compose prepass. Unset or any value other than 0/false/off runs each row's prompt encode on the bounded prepass pool; 0/false/off keeps it serial on the calling thread. Read per load, never cached. It changes only where the encode runs, not its result.
pub const HF_INSTRUCTION_PREPASS_ENV: &str = "AIPERF_HF_INSTRUCTION_PREPASS";
const DEFAULT_HF_INSTRUCTION_PREPASS: bool = true;

/// Whether the generic-route instruction prepass is enabled.
fn instruction_prepass_enabled() -> bool {
    match aiperf_core::env::read_raw(HF_INSTRUCTION_PREPASS_ENV) {
        Ok(Some(raw)) => !matches!(raw.as_str(), "0" | "false" | "off"),
        _ => DEFAULT_HF_INSTRUCTION_PREPASS,
    }
}

/// Environment variable that switches the `hf_conversation` single-turn
/// prepass off.
///
/// @env type: 0|false|off disables
/// @env default: const
/// @env description: Inverted switch for the `hf_conversation` single-turn prepass. The single-turn arm measures each row's first user message on the bounded composer pool; setting this to the exact case-sensitive value `0`, `false` or `off` after trimming runs that arm serially on the calling thread instead, the shape it had before the fan-out. Unset, empty, or any other value keeps the prepass. Both settings produce byte-identical conversations: same row order, same survivor count, same token counts. The switch exists so a measurement can use one binary as its own control, removing the per-build code-layout draw a two-build comparison carries.
pub const HFCONV_SINGLE_TURN_PREPASS_ENV: &str = "AIPERF_HFCONV_SINGLE_TURN_PREPASS";
const DEFAULT_HFCONV_SINGLE_TURN_PREPASS: bool = true;

/// Whether the `hf_conversation` single-turn prepass runs on the bounded pool.
///
/// Read on every call (never cached) so a test can toggle it, matching the
/// other presence-gated diagnostics in this workspace. The switch exists so a
/// measurement can use **one binary** as its own control: feature-off on the
/// identical executable removes the per-build layout draw that a two-build
/// comparison carries, and it is the only way to attribute a whole-process
/// wall delta to this arm rather than to the code layout of a second build.
fn single_turn_prepass_enabled() -> bool {
    match aiperf_core::env::read_raw(HFCONV_SINGLE_TURN_PREPASS_ENV) {
        Ok(Some(value)) => !matches!(value.trim(), "0" | "false" | "off"),
        // Unset, or a value that is not valid Unicode: keep the prepass.
        _ => DEFAULT_HFCONV_SINGLE_TURN_PREPASS,
    }
}

/// Effective worker count of the instruction prepass.
///
/// A pool that failed to start runs the work serially on the calling thread.
/// This is the width stated to [`TextTokenizer::prepare_batch_for`].
fn instruction_prepass_width() -> usize {
    prepass_pool().map_or(1, |pool| pool.current_num_threads())
}

/// Effective worker count of a prepass with its own row floor.
///
/// Mirrors [`run_prepass`]'s decision for this file's bounded pool: a load
/// below `min_rows` runs on the calling thread and never starts the pool, so it
/// states a width of one, and a pool that failed to start does the same. This
/// is the width stated to [`TextTokenizer::prepare_batch_for`]. It must be the
/// pool the caller will actually use, not the process-wide rayon pool, which
/// would overstate the width and defer a preparation the caller could repay.
fn prepass_width_at(row_count: usize, min_rows: usize) -> usize {
    if row_count < min_rows {
        return 1;
    }
    prepass_pool().map_or(1, |pool| pool.current_num_threads())
}

/// The prompt text a generic (non-typed) instruction row contributes, when the
/// prepass can produce it without the serial pass's fallback work.
///
/// A templated corpus resolves its template here — that is the only way the
/// prepass can see its prompt at all, because the template reads whichever
/// columns it names instead of the prompt column. Without a template only a
/// string-valued prompt column is returned: a non-string value takes the serial
/// `value_text` path, which can fail, and the prepass must never raise an error
/// out of row order. A `None` here only means "the serial pass measures this
/// row", not "skip it".
fn prepass_prompt<'a>(
    row: &'a RawRow,
    prompt_column: &str,
    prompt_template: Option<&str>,
) -> Option<Cow<'a, str>> {
    let object = row.value.as_object()?;
    match prompt_template {
        // A malformed template, or one naming a missing column, is the serial
        // pass's to report in row order; the prepass drops the row instead.
        Some(template) => format_template(template, object, &row.origin)
            .ok()
            .map(Cow::Owned),
        None => match object.get(prompt_column) {
            Some(Value::String(text)) => Some(Cow::Borrowed(text.as_str())),
            _ => None,
        },
    }
}

/// Total prompt bytes below which the generic-route instruction prepass stays
/// on the calling thread.
///
/// The prepass pays a cost that does not shrink with the corpus — starting the
/// bounded pool and waking its workers — while the encode it moves off the
/// calling thread scales with the prompt bytes it encodes. Below the crossover
/// the fixed cost is larger than the encode it saves, so the `compose_rows`
/// phase gets slower. The gate therefore keys on the corpus's **total** prompt
/// bytes.
///
/// Measured on the full splits of every `hf_instruction_response` key with a
/// `compose_rows` receipt (mean Δ = base − treat, positive = the prepass is
/// faster):
///
/// | key | rows | prompt bytes | bytes/row | Δ `compose_rows` |
/// | --- | ---: | ---: | ---: | ---: |
/// | `spec_al_mbpp` | 500 | 39,324 | 79 | **−0.556 ms (slower)** |
/// | `spec_al_humaneval` | 164 | 73,980 | 451 | +1.292 ms |
/// | `spec_al_math500` | 500 | 97,946 | 196 | +3.071 ms |
/// | `spec_al_gsm8k` | 1,319 | 316,552 | 240 | +8.870 ms |
/// | `alpaca` | 52,002 | 3,111,242 | 60 | +115.66 ms |
/// | `alpaca_cleaned` | 51,760 | 3,233,385 | 62 | +113.26 ms |
/// | `instruct_coder` | 108,391 | 11,324,096 | 104 | +470 ms |
///
/// Neither row count nor bytes per row can be the gate. `spec_al_mbpp` and
/// `spec_al_math500` have the same 500 rows and opposite outcomes, and
/// `alpaca` has *fewer* bytes per row than `spec_al_mbpp` (60 against 79) and
/// is 200× faster — because the fixed pool cost is amortised over the corpus,
/// so what decides is the corpus's total encode work.
///
/// A least-squares fit of `Δ = α·bytes − C` over the three bracketing keys
/// gives `α ≈ 0.0613 µs/B` and `C ≈ 3.05 ms` (residuals under 15 %), i.e. a
/// crossover at **49.7 KB**. The floor is set above that fit and below the
/// smallest measured win (`spec_al_humaneval`, 73,980 B): 15 % above the fit,
/// 22 % below the win, and 46 % above the measured loss. The fixed cost is not
/// per-row — fitting `α·bytes − β·rows − C` gives `β ≈ −0.9 µs/row`, i.e. no
/// per-row term — so a cheaper per-row encode would not rescue the small
/// corpus; only not starting the pool does.
///
/// The gate is independent of `AIPERF_HF_INSTRUCTION_PREPASS`: the switch says
/// whether the prepass may run at all, this floor says whether the corpus is
/// large enough to repay it. On a gated corpus the switch is a no-op.
const PREPASS_MIN_TOTAL_PROMPT_BYTES: usize = 56 * 1024;

/// Total prompt bytes of the rows the prepass can read, stated to the
/// tokenizer's batch-preparation seam before the first encode.
///
/// A templated corpus is measured from the template's literal segments and the
/// columns it references rather than by formatting every row: formatting the
/// whole corpus here would move the work this gate is deciding about back onto
/// the calling thread.
fn prepass_prompt_total_bytes(
    rows: &[RawRow],
    prompt_column: &str,
    prompt_template: Option<&str>,
) -> usize {
    if let Some(template) = prompt_template {
        return templated_prompt_total_bytes(rows, template);
    }
    let mut total = 0_usize;
    for row in rows {
        if let Some(prompt) = prepass_prompt(row, prompt_column, None) {
            total = total.saturating_add(prompt.len());
        }
    }
    total
}

/// A parsed prompt template: the bytes its literal segments contribute to every
/// row, and the columns it reads.
struct PromptTemplateShape<'a> {
    /// Bytes of the template that are not placeholder tokens.
    literal_bytes: usize,
    /// Referenced column names, in template order.
    keys: Vec<&'a str>,
}

/// Parse `template` into its constant part and the columns it references.
///
/// Mirrors [`format_template`]'s grammar; a template that function would reject
/// returns `None`, which leaves the gate off so the serial pass reports the
/// error in row order.
fn prompt_template_shape(template: &str) -> Option<PromptTemplateShape<'_>> {
    let mut keys = Vec::new();
    let mut literal_bytes = template.len();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        let close = after.find('}')?;
        let key = &after[..close];
        if key.is_empty() || key.contains(['{', '}']) {
            return None;
        }
        literal_bytes = literal_bytes.saturating_sub(key.len() + 2);
        keys.push(key);
        rest = &after[close + 1..];
    }
    if rest.contains('}') {
        return None;
    }
    Some(PromptTemplateShape {
        literal_bytes,
        keys,
    })
}

/// Total bytes `template` will produce across `rows`.
///
/// A row that is not an object, or that lacks a referenced column, contributes
/// only its literal bytes here; the serial pass reports it in row order.
fn templated_prompt_total_bytes(rows: &[RawRow], template: &str) -> usize {
    let Some(shape) = prompt_template_shape(template) else {
        return 0;
    };
    let mut total = 0_usize;
    for row in rows {
        let Some(object) = row.value.as_object() else {
            continue;
        };
        let mut row_bytes = shape.literal_bytes;
        for key in &shape.keys {
            if let Some(value) = object.get(*key) {
                row_bytes = row_bytes.saturating_add(prompt_value_bytes(value));
            }
        }
        total = total.saturating_add(row_bytes);
    }
    total
}

/// Byte length of the text [`format_template`] writes for `value`.
///
/// Matches [`value_text`] exactly — a string contributes its bytes, null
/// nothing, and any other value its JSON encoding — without allocating the
/// string this gate only needs the length of.
fn prompt_value_bytes(value: &Value) -> usize {
    match value {
        Value::String(text) => text.len(),
        Value::Null => 0,
        other => serde_json::to_string(other).map_or(0, |text| text.len()),
    }
}

/// Run a per-row prepass on `pool` and keep every row's result, in source
/// order.
///
/// [`run_prepass`] short-circuits on the first error a worker happens to
/// produce, which is fine when the caller only needs *an* error. A composer
/// that reports the first bad row by position needs the results themselves, so
/// this variant returns them index-aligned and lets the ordered intern pass
/// surface the lowest-index error exactly as the serial loop did. The media
/// composer chooses the pool in [`run_media_prepass`].
///
/// `None` runs the work serially on the calling thread: either no bounded pool
/// could be started, or this caller chose the serial path. The serial arm is the
/// failure contract shared with [`run_prepass_on`]: degrade to the calling
/// thread rather than to rayon's process-wide pool, which is unbounded and
/// panics when its own lazy initialization fails. A serial fallback always
/// succeeds, so a pool-start failure costs throughput instead of aborting the
/// dataset build.
fn run_prepass_ordered_on<T, F>(
    pool: Option<&rayon::ThreadPool>,
    rows: &[RawRow],
    prepare: F,
) -> Vec<Result<T>>
where
    T: Send,
    F: Fn(&RawRow) -> Result<T> + Sync,
{
    match pool {
        Some(pool) => pool.install(|| rows.par_iter().map(&prepare).collect()),
        None => rows.iter().map(prepare).collect(),
    }
}

/// Run the media-row prepass on a width sized for its largest image.
///
/// The bounded prepass pool runs one row per thread, and normalizing an HF
/// image byte cell holds its source, decoded raster, decoder buffers,
/// conversion copy and output at once; the serial oracle holds one such set.
/// Before fanning out, every row the composer will normalize (`is_composed`) is
/// estimated from its image headers ([`hf_image_cells_estimate`]), and the
/// width is narrowed to as many of the largest row's working sets as fit in
/// the process's memory headroom
/// ([`aiperf_core::host_probe::memory_headroom::memory_headroom_bytes`]) once
/// the outputs every row leaves behind are set aside ([`media_prepass_width`]).
///
/// Estimation decodes at most a bounded header prefix per row on the pool;
/// a row whose header lies past that prefix is estimated afterwards from its
/// whole cell on the calling thread, one at a time. Nothing is refused or made
/// to wait: a row too large for the headroom still runs, alone, on the calling
/// thread, which is the oracle's own shape. A host whose headroom cannot be
/// read keeps the full width. The headroom is read once, so this sizes the
/// fan-out; it does not enforce a memory limit.
fn run_media_prepass<T, F, C>(
    rows: &[RawRow],
    image_column: Option<&str>,
    is_composed: C,
    prepare: F,
) -> Vec<Result<T>>
where
    T: Send,
    F: Fn(&RawRow) -> Result<T> + Sync,
    C: Fn(&RawRow) -> bool + Sync,
{
    let Some(pool) = prepass_pool() else {
        return run_prepass_ordered_on(None, rows, prepare);
    };
    let pool_width = pool.current_num_threads();
    let width = match image_column {
        Some(column) if pool_width > 1 => {
            match aiperf_core::host_probe::memory_headroom::memory_headroom_bytes() {
                Some(headroom) => {
                    let estimates = estimate_media_rows(pool, rows, column, &is_composed);
                    let totals = MediaPrepassTotals::of(&estimates);
                    let width = media_prepass_width(pool_width, totals, headroom);
                    log_media_prepass_width(width, pool_width, totals, headroom);
                    width
                }
                None => {
                    tracing::debug!(
                        pool_width,
                        "memory headroom is not readable on this host; the Hugging Face image \
                         prepass keeps its full width"
                    );
                    pool_width
                }
            }
        }
        _ => pool_width,
    };
    run_prepass_ordered_with_width(pool, width, rows, prepare)
}

/// Estimate every composed row's images: header prefixes on the pool, then any
/// row whose header lies past its prefix from the whole cell, serially.
fn estimate_media_rows<C>(
    pool: &rayon::ThreadPool,
    rows: &[RawRow],
    column: &str,
    is_composed: &C,
) -> Vec<HfRowImageEstimate>
where
    C: Fn(&RawRow) -> bool + Sync,
{
    let estimate = |row: &RawRow, allow_whole: bool| {
        if is_composed(row) {
            hf_image_cells_estimate(row.value.get(column), allow_whole)
        } else {
            Some(HfRowImageEstimate::default())
        }
    };
    let prefixed: Vec<Option<HfRowImageEstimate>> =
        pool.install(|| rows.par_iter().map(|row| estimate(row, false)).collect());
    rows.iter()
        .zip(prefixed)
        .map(|(row, prefixed)| prefixed.unwrap_or_else(|| estimate(row, true).unwrap_or_default()))
        .collect()
}

/// The two figures the media prepass width is sized from and logged with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MediaPrepassTotals {
    /// The largest estimated working set of any row.
    largest_working_set_bytes: u64,
    /// The sum of every row's retained output.
    retained_bytes: u64,
}

impl MediaPrepassTotals {
    fn of(estimates: &[HfRowImageEstimate]) -> Self {
        Self {
            largest_working_set_bytes: estimates
                .iter()
                .map(|estimate| estimate.working_set_bytes)
                .max()
                .unwrap_or(0),
            retained_bytes: estimates
                .iter()
                .map(|estimate| estimate.retained_bytes)
                .fold(0, u64::saturating_add),
        }
    }
}

/// How many media rows may normalize at once: the pool width, narrowed to the
/// number of largest-row working sets that fit in `headroom` after every row's
/// retained output, and at least one. Rows with nothing to estimate keep the
/// pool width.
fn media_prepass_width(pool_width: usize, totals: MediaPrepassTotals, headroom: u64) -> usize {
    let pool_width = pool_width.max(1);
    if totals.largest_working_set_bytes == 0 {
        return pool_width;
    }
    usize::try_from(
        headroom.saturating_sub(totals.retained_bytes) / totals.largest_working_set_bytes,
    )
    .unwrap_or(usize::MAX)
    .clamp(1, pool_width)
}

/// Log a narrowed media prepass, and warn when even the largest row's estimate
/// does not fit beside the retained outputs: that load still runs, one row at a
/// time, but may exhaust memory.
fn log_media_prepass_width(
    width: usize,
    pool_width: usize,
    totals: MediaPrepassTotals,
    headroom: u64,
) {
    if width >= pool_width {
        return;
    }
    let MediaPrepassTotals {
        largest_working_set_bytes: largest,
        retained_bytes: retained,
    } = totals;
    if headroom.saturating_sub(retained) < largest {
        tracing::warn!(
            largest_row_bytes = largest,
            retained_bytes = retained,
            headroom_bytes = headroom,
            "the largest Hugging Face image's estimated working set does not fit in memory \
             headroom beside the retained outputs; normalizing one row at a time, which may \
             still exhaust memory"
        );
    } else {
        tracing::info!(
            width,
            pool_width,
            largest_row_bytes = largest,
            retained_bytes = retained,
            headroom_bytes = headroom,
            "narrowing the Hugging Face image prepass to fit its estimated working sets in \
             memory headroom"
        );
    }
}

/// [`run_prepass_ordered_on`] at `width` threads: the shared `pool` at its own
/// width, the calling thread at one, and otherwise a load-local pool of exactly
/// `width` threads, which is dropped (its threads told to exit) when the load
/// ends. A load-local pool that cannot start degrades to the calling thread,
/// the shared failure contract.
fn run_prepass_ordered_with_width<T, F>(
    pool: &rayon::ThreadPool,
    width: usize,
    rows: &[RawRow],
    prepare: F,
) -> Vec<Result<T>>
where
    T: Send,
    F: Fn(&RawRow) -> Result<T> + Sync,
{
    if width >= pool.current_num_threads() {
        return run_prepass_ordered_on(Some(pool), rows, prepare);
    }
    if width <= 1 {
        return run_prepass_ordered_on(None, rows, prepare);
    }
    let narrowed = rayon::ThreadPoolBuilder::new()
        .num_threads(width)
        .thread_name(|index| format!("aiperf-hf-media-{index}"))
        .build()
        .inspect_err(|error| {
            tracing::warn!(
                width,
                %error,
                "the narrowed Hugging Face image prepass pool could not start; \
                 normalizing one row at a time"
            );
        })
        .ok();
    run_prepass_ordered_on(narrowed.as_ref(), rows, prepare)
}

/// Configurable flat Hugging Face instruction-row loader.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HfInstructionDatasetLoader;
/// Flat Hugging Face instruction-row composer.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HfInstructionComposer;
/// Hugging Face conversation-array loader.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HfConversationDatasetLoader;
/// Hugging Face conversation-array composer.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HfConversationComposer;

#[async_trait]
impl DatasetLoader for HfInstructionDatasetLoader {
    fn name(&self) -> &str {
        "hf_instruction_response"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .is_some_and(|value| value.get("__aiperf_hf_instruction").is_some())
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        // The composer reads exactly one column, and the framework's generic
        // row reader decodes every row into a full `serde_json::Value` tree —
        // including the reference-completion column the composer never reads,
        // which is about half of a typical instruction corpus. Decode only the
        // prompt column instead. Any row shape the composer needs in full — a
        // prompt template, a media column — keeps the generic path, whose
        // `value` the composer falls back to.
        //
        // The typed decode is offered on every source, not only a local JSONL
        // file: the catalog resolves every `hf_instruction_response` key to a
        // `HuggingFace` source, so the typed decoder runs on every source that
        // yields authored per-row JSON, including `--public-dataset alpaca` and
        // its siblings.
        let Some(prompt_column) = hf_instruction_typed_prompt_column(config) else {
            return load_public_rows_capped(config).await;
        };
        if let Some(path) = hf_instruction_typed_jsonl_path(config) {
            return load_hf_instruction_jsonl(path, &prompt_column);
        }
        if !hf_instruction_takes_typed_decode(config) {
            return load_public_rows_capped(config).await;
        }
        load_public_rows_capped_typed(config, hf_instruction_decoder(prompt_column)).await
    }
    // `load_public_rows` reads a local Parquet file through
    // `jsonl_or_json_rows`, so this format accepts one even though it is not a
    // Parquet-native loader. It takes a single file, never a shard directory.
    fn reads_parquet(&self) -> bool {
        true
    }
    fn reads_parquet_directories(&self) -> bool {
        false
    }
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
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "HfInstructionDatasetLoader",
        },
        id: "hf_instruction_response",
        registration_order: 7,
        register: |registry| registry.register_declared(
            "hf_instruction_response",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(HfInstructionDatasetLoader),
                ::std::sync::Arc::new(HfInstructionComposer)
            )
        ),
    }
);

#[async_trait]
impl DatasetLoader for HfConversationDatasetLoader {
    fn name(&self) -> &str {
        "hf_conversation"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .is_some_and(|value| value.get("__aiperf_hf_conversation").is_some())
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        load_public_rows_capped(config).await
    }
    // `load_public_rows` reads a local Parquet file through
    // `jsonl_or_json_rows`, so this format accepts one even though it is not a
    // Parquet-native loader. It takes a single file, never a shard directory.
    fn reads_parquet(&self) -> bool {
        true
    }
    fn reads_parquet_directories(&self) -> bool {
        false
    }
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
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "HfConversationDatasetLoader",
        },
        id: "hf_conversation",
        registration_order: 8,
        register: |registry| registry.register_declared(
            "hf_conversation",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(HfConversationDatasetLoader),
                ::std::sync::Arc::new(HfConversationComposer)
            )
        ),
    }
);

/// The per-row typed decoder a source-agnostic reader applies for this format.
///
/// Only the first row's member names are ever reported — the composer's
/// "available columns" error is raised for `rows.first()` alone — so the
/// decoder collects them for row `0` and every later row skips that work,
/// exactly as [`load_hf_instruction_jsonl`] does. The reader supplies the row
/// index, so a reader that restarts its read restarts the index too and the
/// first row of the new read still reports its columns.
fn hf_instruction_decoder(prompt_column: String) -> TypedRowDecoder {
    Arc::new(move |row_index: usize, line: &[u8]| {
        decode_hf_instruction_column(line, &prompt_column, row_index == 0)
            .ok()
            .and_then(|column| column.into_row().ok())
            .map(|row| TypedRowPayload::HfInstruction(Box::new(row)))
    })
}

/// Read one local JSONL corpus, keeping only each row's prompt column.
///
/// Framing, blank-line handling, and the per-row error text all match
/// [`crate::dataset::loader::rows_from_owned_bytes`]; the difference is that a
/// row is decoded directly into [`HfInstructionRow`] instead of into a
/// `serde_json::Value` tree that would also retain the unread completion
/// column. `wire` is not retained: the composer reads the typed channel, and
/// the authored bytes are still on disk for anything that re-reads them.
///
/// The line is decoded through the `&str` entry point once the framing pass has
/// validated it. `serde_json::from_slice` drives `SliceRead`, which re-validates
/// UTF-8 for every string it parses; `from_str` drives `StrRead`, which trusts
/// the `&str` guarantee. Both run the same `parse_str_bytes` escape scan, so the
/// acceptance set and the error text are unchanged — only the per-string UTF-8
/// pass this reader has already paid for once per line is not paid again. A line
/// that is not valid UTF-8 keeps the byte entry point so the decoder itself
/// produces the error with its own position and wording.
fn load_hf_instruction_jsonl(path: &Path, prompt_column: &str) -> Result<Vec<RawRow>> {
    let bytes = read_plain_file(path)?;
    let mut rows = Vec::new();
    // One shared path for the whole file: a per-row `Arc::from` would allocate
    // a fresh `Arc` for every row.
    let shared_path: std::sync::Arc<Path> = std::sync::Arc::from(path);
    for (line_index, line) in universal_jsonl_lines(&bytes).enumerate() {
        let (text, line) = match trim_jsonl_line_utf8(line) {
            Ok(text) => (Some(text), text.as_bytes()),
            Err(line) => (None, line),
        };
        if line.is_empty() {
            continue;
        }
        let origin = RowOrigin::FileLine {
            path: std::sync::Arc::clone(&shared_path),
            line: line_index + 1,
        };
        // Only the first row's member names are ever reported: the composer's
        // "available columns" error is raised for `rows.first()` alone. Later
        // rows skip the per-row `Vec` growth that holding every key would cost
        // across an entire corpus.
        let collect_names = rows.is_empty();
        let column = match text {
            Some(text) => decode_hf_instruction_column_str(text, prompt_column, collect_names),
            None => decode_hf_instruction_column(line, prompt_column, collect_names),
        }
        .map_err(|error| DatasetError::Validation(format!("{origin}: invalid JSON: {error}")))?;
        rows.push(RawRow {
            source_scope: None,
            value: Value::Null,
            wire: None,
            session_id: None,
            group_key: None,
            typed: Some(TypedRowPayload::HfInstruction(Box::new(column.into_row()?))),
            origin,
        });
    }
    Ok(rows)
}

/// One row's prompt member, decoded straight out of the authored line.
///
/// This accepts exactly what `serde_json::from_slice::<Value>` followed by
/// `object.get(prompt_column)` accepted — duplicate members last-wins, a
/// non-object row carrying no column, and the same number-range and recursion
/// limits on every member — while materializing only the one member the
/// composer reads.
#[derive(Debug, Default)]
struct HfInstructionColumn<'de> {
    /// The prompt member's decoded value, when the row object carried the key.
    prompt: Option<Value>,
    /// The row object's member names, kept only to reproduce the composer's
    /// "available columns" error. Empty for a non-object row, and for any row
    /// whose names were not collected.
    members: Vec<KeyName<'de>>,
    /// Whether the row was a JSON object at all.
    is_object: bool,
    /// Whether [`Self::members`] was collected. Only the first row's names are
    /// ever reported, so only the first row pays for them.
    collect_names: bool,
}

impl HfInstructionColumn<'_> {
    fn into_row(self) -> Result<HfInstructionRow> {
        let has_prompt_column = self.prompt.is_some();
        // Move the decoded string out of the value rather than cloning it
        // through `value_text(&value)`: the common prompt column is a JSON
        // string, and the clone copied every prompt byte of the corpus a second
        // time. The other arms reproduce `value_text` exactly — `null` is
        // skipped by the composer, and any other scalar or container becomes its
        // JSON text.
        let prompt = match self.prompt {
            Some(Value::String(text)) => Some(text),
            Some(Value::Null) | None => None,
            Some(value) => Some(serde_json::to_string(&value)?),
        };
        let columns = if self.collect_names && self.is_object && !has_prompt_column {
            // `serde_json::Map` preserves insertion order in this workspace, so
            // the borrowed path reports the member names deduplicated in
            // first-insertion order. Reproduce that exactly rather than
            // reporting a duplicated member twice.
            let mut names: Vec<String> = Vec::with_capacity(self.members.len());
            for name in self.members {
                let name = name.into_owned();
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            Some(names.into_boxed_slice())
        } else {
            None
        };
        Ok(HfInstructionRow {
            prompt,
            has_prompt_column,
            is_object: self.is_object,
            columns,
        })
    }
}

/// Decode one authored line into the prompt column named by `name`.
///
/// `collect_names` retains the row object's member names for the composer's
/// "available columns" error; only the first row needs them.
fn decode_hf_instruction_column<'de>(
    line: &'de [u8],
    name: &str,
    collect_names: bool,
) -> std::result::Result<HfInstructionColumn<'de>, serde_json::Error> {
    use serde::de::DeserializeSeed as _;

    let mut deserializer = serde_json::Deserializer::from_slice(line);
    let column = PromptColumnSeed {
        name,
        collect_names,
    }
    .deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(column)
}

/// [`decode_hf_instruction_column`] over a line the framing pass already
/// validated as UTF-8.
///
/// `StrRead` skips the per-string UTF-8 re-validation `SliceRead` performs,
/// which the caller has already paid for once for the whole line.
fn decode_hf_instruction_column_str<'de>(
    line: &'de str,
    name: &str,
    collect_names: bool,
) -> std::result::Result<HfInstructionColumn<'de>, serde_json::Error> {
    use serde::de::DeserializeSeed as _;

    let mut deserializer = serde_json::Deserializer::from_str(line);
    let column = PromptColumnSeed {
        name,
        collect_names,
    }
    .deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(column)
}

/// One row-object member name, borrowed when the authored key needs no escape.
///
/// `Cow<'de, str>` cannot do this: its `Deserialize` builds the owned type, so
/// every member name of every row was allocated as a `String` only to be
/// compared against the prompt column and dropped. `serde_json`'s map-key
/// deserializer hands an unescaped key back as a borrow, so the common case now
/// costs no allocation at all.
#[derive(Debug)]
enum KeyName<'de> {
    Borrowed(&'de str),
    Owned(String),
}

impl KeyName<'_> {
    fn as_str(&self) -> &str {
        match self {
            KeyName::Borrowed(name) => name,
            KeyName::Owned(name) => name,
        }
    }

    fn into_owned(self) -> String {
        match self {
            KeyName::Borrowed(name) => name.to_owned(),
            KeyName::Owned(name) => name,
        }
    }
}

impl<'de> serde::Deserialize<'de> for KeyName<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> serde::de::Visitor<'de> for KeyVisitor {
            type Value = KeyName<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object key")
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                value: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(KeyName::Borrowed(value))
            }

            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(KeyName::Owned(value.to_owned()))
            }

            fn visit_string<E: serde::de::Error>(
                self,
                value: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(KeyName::Owned(value))
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

/// [`HfInstructionColumn`]'s seed: the prompt column name is configuration, so
/// it is carried into the visitor rather than baked into the type.
struct PromptColumnSeed<'a> {
    name: &'a str,
    collect_names: bool,
}

impl<'de> serde::de::DeserializeSeed<'de> for PromptColumnSeed<'_> {
    type Value = HfInstructionColumn<'de>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(PromptColumnVisitor {
            name: self.name,
            collect_names: self.collect_names,
        })
    }
}

struct PromptColumnVisitor<'a> {
    name: &'a str,
    collect_names: bool,
}

impl<'de> Visitor<'de> for PromptColumnVisitor<'_> {
    type Value = HfInstructionColumn<'de>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a Hugging Face instruction row object")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut members: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut prompt = None;
        let mut names: Vec<KeyName<'de>> = Vec::new();
        while let Some(name) = members.next_key::<KeyName<'de>>()? {
            if name.as_str() == self.name {
                prompt = Some(members.next_value::<Value>()?);
            } else {
                members.next_value::<ValidatedIgnored>()?;
            }
            if self.collect_names {
                names.push(name);
            }
        }
        Ok(HfInstructionColumn {
            prompt,
            members: names,
            is_object: true,
            collect_names: self.collect_names,
        })
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut values: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        drain_seq(&mut values)?;
        Ok(HfInstructionColumn::default())
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(HfInstructionColumn::default())
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(HfInstructionColumn::default())
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(HfInstructionColumn::default())
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(HfInstructionColumn::default())
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(HfInstructionColumn::default())
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(HfInstructionColumn::default())
    }
}

/// The borrowed path's exact non-object-row error, reproduced for the typed
/// route, which has no `Value` to hand to [`require_object`].
fn dataset_row_must_be_object(origin: &impl std::fmt::Display) -> DatasetError {
    DatasetError::Validation(format!("{origin}: dataset row must be an object"))
}

/// Total trimmed prompt bytes of the typed rows, stated to the tokenizer's
/// batch-preparation seam before the instruction prepass fans out.
///
/// The typed channel keeps no [`Value`] tree, so the total has to be measured
/// from its own prompt column; reading `row.value` would state zero for a whole
/// typed corpus and leave every encode on the backend's unprepared path.
fn typed_prompt_total_bytes(rows: &[RawRow]) -> usize {
    let mut total = 0_usize;
    for row in rows {
        if let Some(TypedRowPayload::HfInstruction(typed)) = &row.typed
            && let Some(prompt) = typed.prompt.as_deref()
        {
            total = total.saturating_add(prompt.trim().len());
        }
    }
    total
}

/// The borrowed path's exact missing-prompt-column error.
fn missing_prompt_column(
    origin: &impl std::fmt::Display,
    columns: &[String],
    prompt_column: &str,
) -> DatasetError {
    DatasetError::Validation(format!(
        "{origin}: prompt column {prompt_column:?} is missing; available columns: {}",
        columns.join(", ")
    ))
}

/// Read one flat instruction row's prompt text.
///
/// Reads only the row's own JSON, so a composer may run it off its ordered
/// intern pass. A prompt that is already a string stays borrowed; only a
/// formatted or non-string prompt is materialized.
fn prompt_of<'a>(
    row: &'a RawRow,
    prompt_template: Option<&str>,
    prompt_column: &str,
) -> Result<Cow<'a, str>> {
    if let Some(TypedRowPayload::HfInstruction(typed)) = &row.typed {
        // The borrowed path calls `require_object` on every row, not only the
        // first, so a non-object row at any position is a hard error. The typed
        // loader has no `Value` to test, so the row carries its shape instead;
        // skipping such a row here would silently drop authored data.
        if !typed.is_object {
            return Err(dataset_row_must_be_object(&row.origin));
        }
        // The loader decoded this row's prompt column directly; there is no
        // `Value` tree to read it out of.
        return Ok(Cow::Borrowed(typed.prompt.as_deref().unwrap_or_default()));
    }
    let object = require_object(&row.value, &row.origin)?;
    match (prompt_template, object.get(prompt_column)) {
        (Some(template), _) => Ok(Cow::Owned(format_template(template, object, &row.origin)?)),
        (None, Some(Value::String(text))) => Ok(Cow::Borrowed(text.as_str())),
        (None, other) => Ok(Cow::Owned(
            other
                .filter(|value| !value.is_null())
                .map(value_text)
                .transpose()?
                .unwrap_or_default(),
        )),
    }
}

impl Composer for HfInstructionComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let prompt_column = string_option(config, "prompt_column")
            .ok_or_else(|| DatasetError::Validation("prompt_column is required".into()))?;
        let prompt_template = string_option(config, "prompt_template");
        let image_column = string_option(config, "image_column");
        let video_column = string_option(config, "video_column");
        let audio_column = string_option(config, "audio_column");
        if prompt_template.is_none()
            && let Some(first) = rows.first()
        {
            match &first.typed {
                // The loader recorded whether the row was an object, whether it
                // carried the prompt column, and — for the first row, the only
                // one whose text is reported — the member names.
                Some(TypedRowPayload::HfInstruction(typed)) => {
                    if !typed.is_object {
                        return Err(dataset_row_must_be_object(&first.origin));
                    }
                    if !typed.has_prompt_column {
                        return Err(missing_prompt_column(
                            &first.origin,
                            typed.columns.as_deref().unwrap_or_default(),
                            &prompt_column,
                        ));
                    }
                }
                _ => {
                    let object = require_object(&first.value, &first.origin)?;
                    if !object.contains_key(&prompt_column) {
                        return Err(DatasetError::Validation(format!(
                            "{}: prompt column {prompt_column:?} is missing; available columns: {}",
                            first.origin,
                            object.keys().cloned().collect::<Vec<_>>().join(", ")
                        )));
                    }
                }
            }
        }
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(rows.len());
        // Source rows this composer was handed, for the shortfall report below.
        let examined = rows.len();
        // Rows this composer drops (an empty prompt, a media row whose prompt
        // is blank). Reported against the requested bound below so a row cap
        // applied before composition cannot silently shrink the corpus.
        let mut skipped = 0_usize;
        // A flat instruction row has no media group unless a media column is
        // configured; the common shape can go straight to a text turn.
        let has_media = image_column.is_some() || video_column.is_some() || audio_column.is_some();
        if has_media {
            // A media row's per-row cost is the prompt encode plus resolving
            // every authored media reference, and both touch only that row's
            // JSON — never the shared segment store or the session-id
            // generator. Prepare every row on the bounded pool, then assign
            // segment identities, session ids and finalizer draws in source
            // order below, so the emitted dataset is byte-identical to the
            // serial loop it replaces.
            let prepare = |row: &RawRow| -> Result<Option<PreparedMediaRow>> {
                let prompt = prompt_of(row, prompt_template.as_deref(), &prompt_column)?;
                if prompt.trim().is_empty() {
                    return Ok(None);
                }
                // The typed path is only taken when no media column is
                // configured, so a media turn always has the decoded row.
                let object = require_object(&row.value, &row.origin)?;
                let prompt_token_count = u32::try_from(tokenizer.encode(&prompt)?.len())
                    .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?;
                let mut groups = Vec::new();
                for (column, kind) in [
                    (image_column.as_deref(), MediaKind::Image),
                    (video_column.as_deref(), MediaKind::Video),
                    (audio_column.as_deref(), MediaKind::Audio),
                ] {
                    let Some(column) = column else { continue };
                    for group in media_from_value(object.get(column), kind)? {
                        let contents = group
                            .contents
                            .iter()
                            // The prepass outlives the row borrow and crosses the
                            // pool boundary, so a resolved reference becomes an
                            // owned `Bytes` here; the resolver's borrowed form
                            // still saves the serial `compose_media_turn` path a
                            // copy.
                            .map(|content| {
                                config
                                    .media_resolver
                                    .resolve(kind, content.as_ref())
                                    .map(|resolved| resolved.into_owned().into())
                            })
                            .collect::<Result<Vec<_>>>()?;
                        groups.push(PreparedMediaGroup {
                            kind,
                            name: group.name,
                            contents,
                        });
                    }
                }
                Ok(Some(PreparedMediaRow {
                    prompt: prompt.into_owned(),
                    prompt_token_count,
                    groups,
                }))
            };
            // The media arm reuses the shared prompt-list floor from
            // `support.rs`: the local `PARALLEL_PREPASS_MIN_ROWS` above is the
            // measured 32-row floor for the text arms, not this one.
            let prepared = if rows.len() < SUPPORT_PREPASS_MIN_ROWS {
                rows.iter().map(&prepare).collect::<Vec<_>>()
            } else {
                // Only a row with a non-blank prompt normalizes its images, so
                // only those rows size the prepass.
                let is_composed = |row: &RawRow| {
                    prompt_of(row, prompt_template.as_deref(), &prompt_column)
                        .is_ok_and(|prompt| !prompt.trim().is_empty())
                };
                run_media_prepass(&rows, image_column.as_deref(), is_composed, prepare)
            };
            // Resolve in source order so the lowest-index failure is the one
            // reported, exactly as the serial loop reported it.
            for prepared in prepared {
                let Some(prepared) = prepared? else {
                    skipped += 1;
                    continue;
                };
                let turn = intern_prepared_media_row(prepared, segments, &mut finalizer, None)?;
                let mut conversation = Conversation::new(session_ids.next_id());
                conversation.turns.push(turn);
                conversations.push(conversation);
            }
            warn_on_short_conversation_cap(config, rows.len(), conversations.len(), skipped);
            return Ok(conversations);
        }
        // The typed local-JSONL route has no template and no media column, so a
        // row's whole per-row work is "encode this prompt". That encode is the
        // dominant cost of the load and touches only the row's own text, never
        // the shared segment pool or the session-id generator — so run it on the
        // bounded prepass pool, index-aligned, and let the serial intern pass
        // consume the counts. A generic row (a template or a `Value` tree) keeps
        // the serial path below, which is the only one that can extract its
        // prompt.
        let typed_route = rows
            .first()
            .is_some_and(|row| matches!(row.typed, Some(TypedRowPayload::HfInstruction(_))));
        // A non-object row is a hard error reported at its own position, and the
        // serial pass below is what reports it. Fanning the encode out first
        // could surface a later row's failure ahead of that diagnostic, so a
        // corpus containing one keeps the serial path and its exact error.
        let has_non_object_row = rows.iter().any(|row| {
            matches!(&row.typed, Some(TypedRowPayload::HfInstruction(typed)) if !typed.is_object)
        });
        let prompt_token_counts: Vec<Option<u32>> = if typed_route
            && prompt_template.is_none()
            && !has_non_object_row
            && rows.len() >= PARALLEL_PREPASS_MIN_ROWS
        {
            // State the batch total before the first encode so a cold build
            // repays its one-time encode-path setup once, scaled by this
            // prepass's own width.
            tokenizer.prepare_batch_for(
                typed_prompt_total_bytes(&rows),
                prepass_width_at(rows.len(), PARALLEL_PREPASS_MIN_ROWS),
            );
            run_prepass(&rows, PARALLEL_PREPASS_MIN_ROWS, |row| {
                let Some(TypedRowPayload::HfInstruction(typed)) = &row.typed else {
                    return Ok(None);
                };
                // `has_non_object_row` keeps such a corpus off this path; the
                // guard is defensive so a future caller cannot turn a hard
                // error into a skipped row here.
                if !typed.is_object {
                    return Ok(None);
                }
                let prompt = typed.prompt.as_deref().unwrap_or_default();
                if prompt.trim().is_empty() {
                    return Ok(None);
                }
                Ok(Some(
                    u32::try_from(tokenizer.encode(prompt)?.len()).map_err(|_| {
                        DatasetError::Validation("text token count exceeds u32".into())
                    })?,
                ))
            })?
        } else {
            Vec::new()
        };
        // The `/rows`-served generic route is the complement of the typed route
        // above: its per-row work is "resolve the prompt, encode it". Both touch
        // only the row's own JSON — never the shared segment pool, the
        // finalizer, or the session-id generator — so run them on the bounded
        // prepass pool, index-aligned, and let the serial intern pass consume
        // the result. A templated corpus resolves its template here rather than
        // on the serial pass; a media column still keeps the serial path, which
        // is the only one that can build its turn.
        //
        // The gate keys on the corpus's total prompt bytes, not on its row
        // count: below `PREPASS_MIN_TOTAL_PROMPT_BYTES` the fixed pool start
        // costs more than the encode it moves off this thread, so the load stays
        // serial and never starts the pool. A templated corpus is measured from
        // the template's literal segments and the columns it references, so
        // sizing it never formats the corpus on the calling thread.
        let prepass_bytes = (!typed_route && !has_media && instruction_prepass_enabled())
            .then(|| prepass_prompt_total_bytes(&rows, &prompt_column, prompt_template.as_deref()))
            .filter(|total| *total >= PREPASS_MIN_TOTAL_PROMPT_BYTES);
        let mut prepared_rows: Vec<Option<PreparedInstructionRow>> = if let Some(total_bytes) =
            prepass_bytes
        {
            tokenizer.prepare_batch_for(total_bytes, instruction_prepass_width());
            // The byte floor is this arm's own gate, so the pool decision is
            // already made; `run_prepass_on` still degrades to the calling
            // thread when no bounded pool could be started.
            run_prepass_on(prepass_pool(), &rows, |row| {
                // An unreadable, malformed, or empty prompt is the serial
                // pass's to report or skip; a tokenizer failure is likewise
                // re-raised there, in row order, rather than out of this
                // parallel map.
                let Some(prompt) = prepass_prompt(row, &prompt_column, prompt_template.as_deref())
                else {
                    return Ok(None);
                };
                if prompt.trim().is_empty() {
                    return Ok(None);
                }
                let Some(tokens) = tokenizer
                    .encode(&prompt)
                    .ok()
                    .and_then(|tokens| u32::try_from(tokens.len()).ok())
                else {
                    return Ok(None);
                };
                // Only a templated prompt is materialized here; a borrowed
                // one stays borrowed, so the serial pass pays no per-row
                // clone for the common no-template corpus.
                let materialized = match prompt {
                    Cow::Owned(text) => Some(text),
                    Cow::Borrowed(_) => None,
                };
                Ok(Some((materialized, tokens)))
            })?
        } else {
            Vec::new()
        };
        for (row_index, row) in rows.into_iter().enumerate() {
            let prepared = prepared_rows.get_mut(row_index).and_then(Option::take);
            // The typed and generic routes are mutually exclusive, so exactly
            // one of the two prepasses produced this row's count.
            let prepass_token_count = if typed_route {
                prompt_token_counts.get(row_index).copied().flatten()
            } else {
                prepared.as_ref().map(|(_, tokens)| *tokens)
            };
            // Borrow the prompt text when it is already a string: the composer
            // interns it immediately, so cloning it into a `String` only to
            // hand it to `intern_text` is a per-row allocation for nothing.
            let prompt_owned;
            let prompt: &str = if let Some(TypedRowPayload::HfInstruction(typed)) = &row.typed {
                // The borrowed path calls `require_object` on every row, not
                // only the first, so a non-object row at any position is a
                // hard error. The typed loader has no `Value` to test, so the
                // row carries its shape instead; skipping such a row here
                // would silently drop authored data.
                if !typed.is_object {
                    return Err(dataset_row_must_be_object(&row.origin));
                }
                // The loader decoded this row's prompt column directly; there
                // is no `Value` tree to read it out of.
                typed.prompt.as_deref().unwrap_or_default()
            } else if let Some((Some(text), _)) = &prepared {
                // The prepass already resolved and measured this row's
                // template; reuse its text instead of formatting it again.
                text.as_str()
            } else {
                let object = require_object(&row.value, &row.origin)?;
                match (&prompt_template, object.get(&prompt_column)) {
                    (Some(template), _) => {
                        prompt_owned = format_template(template, object, &row.origin)?;
                        prompt_owned.as_str()
                    }
                    (None, Some(Value::String(text))) => text.as_str(),
                    (None, other) => {
                        prompt_owned = other
                            .filter(|value| !value.is_null())
                            .map(value_text)
                            .transpose()?
                            .unwrap_or_default();
                        prompt_owned.as_str()
                    }
                }
            };
            if prompt.trim().is_empty() {
                skipped += 1;
                continue;
            }
            // A media corpus returned above, so this loop only ever composes a
            // text turn.
            let turn = compose_text_turn(
                prompt,
                tokenizer,
                segments,
                &mut finalizer,
                None,
                prepass_token_count,
            )?;
            let mut conversation = Conversation::new(session_ids.next_id());
            conversation.turns.push(turn);
            conversations.push(conversation);
        }
        warn_on_short_conversation_cap(config, examined, conversations.len(), skipped);
        Ok(conversations)
    }
}

/// Arbitrary-Hugging-Face auto-detecting loader (format id `hf`). Fetches rows
/// via the shared public path; the paired [`HfAutoComposer`] does the column
/// inference. `can_load` never matches (HF sources present an empty probe), so
/// this format is only ever reached by an explicit `format: "hf"`.
///
/// Windowed loading: [`DatasetLoader::load_window`] pages through Dataset
/// Viewer REST rows in at-most-`window_size` batches, advancing an internal
/// cursor. A pinned revision, and an unpinned text-only source that `auto`
/// routed to the repository artifacts, have no `/rows` cursor: the windowed
/// call returns the whole split in one unbounded batch (bounded only by
/// `max_rows`) and then marks the cursor `Exhausted`, so the next call is
/// empty. The cursor is behind an interior `Mutex` so windowed calling works
/// through the shared `Arc<dyn DatasetLoader>` handle.
#[derive(Debug, Default)]
pub(super) struct HfAutoDatasetLoader {
    /// Next REST `/rows` offset or sticky exhaustion; `None` starts a new build.
    cursor: std::sync::Mutex<Option<HfLoadCursor>>,
}

#[async_trait]
impl DatasetLoader for HfAutoDatasetLoader {
    fn name(&self) -> &str {
        "hf"
    }
    fn can_load(&self, _probe: &DatasetProbe) -> bool {
        false
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        // full load clears cursor so next windowed call starts fresh; recover
        // from poisoning rather than propagate a panic from an unrelated task
        *self
            .cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        load_public_rows_capped(config).await
    }
    async fn load_window(&self, config: &LoadConfig, window_size: usize) -> Result<Vec<RawRow>> {
        load_public_rows_windowed(&self.cursor, config, window_size).await
    }
    /// Only the resolved Viewer route advances in bounded row windows.
    /// Pinned, artifact-routed and local sources use a single-pass build.
    fn supports_windowed_load(&self, config: &LoadConfig) -> bool {
        let DatasetSource::HuggingFace {
            dataset,
            config: subset,
            split,
            revision,
            ..
        } = &config.source
        else {
            return false;
        };
        matches!(
            config.resolve_hf_acquisition_route(dataset, subset, split, revision.as_deref()),
            Ok(HfAcquisitionRoute::Viewer)
        )
    }
    fn reset_window(&self) {
        *self
            .cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }
    // `load_public_rows` reads a local Parquet file through
    // `jsonl_or_json_rows`, so this format accepts one even though it is not a
    // Parquet-native loader. It takes a single file, never a shard directory.
    fn reads_parquet(&self) -> bool {
        true
    }
    fn reads_parquet_directories(&self) -> bool {
        false
    }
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
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "HfAutoDatasetLoader",
        },
        id: "hf",
        registration_order: 9,
        register: |registry| registry.register_declared(
            "hf",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(HfAutoDatasetLoader::default()),
                ::std::sync::Arc::new(HfAutoComposer),
            )
        ),
    }
);

/// Layout-inferring composer for arbitrary HF datasets. Handles the flat,
/// joined, and message prompt shapes reported by [`crate::dataset::huggingface::hf_detect`], sizing
/// the output from the reference completion (or a fixed `output_len` override)
/// and filtering rows by token budget.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HfAutoComposer;

impl Composer for HfAutoComposer {
    fn start_windowed<'a>(
        &self,
        config: &'a ComposeConfig,
    ) -> Result<Box<dyn WindowComposer + 'a>> {
        Ok(Box::new(HfAutoComposeRun::new(config)?))
    }

    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let mut run = HfAutoComposeRun::new(config)?;
        let conversations =
            run.compose(rows, tokenizer, segments, programs, session_ids, usize::MAX)?;
        run.finish(conversations.len())?;
        Ok(conversations)
    }
}

/// The corpus owns one inferred layout and one finalizer across all its pages.
struct HfAutoComposeRun<'a> {
    config: &'a ComposeConfig,
    layout: Option<RowLayout>,
    finalizer: TurnFinalizer<'a>,
    examined: std::cell::Cell<usize>,
    skipped: std::cell::Cell<usize>,
}

impl<'a> HfAutoComposeRun<'a> {
    fn new(config: &'a ComposeConfig) -> Result<Self> {
        Ok(Self {
            config,
            layout: None,
            finalizer: config.finalizer()?,
            examined: std::cell::Cell::new(0),
            skipped: std::cell::Cell::new(0),
        })
    }
}

impl WindowComposer for HfAutoComposeRun<'_> {
    fn compose(
        &mut self,
        rows: Vec<RawRow>,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
        max_conversations: usize,
    ) -> Result<Vec<Conversation>> {
        use crate::dataset::huggingface::hf_detect::infer_row_layout;

        let config = self.config;
        let layout = match &mut self.layout {
            Some(layout) => layout,
            slot @ None => {
                let first = rows.first().ok_or_else(|| {
                    DatasetError::Validation("HF dataset returned zero rows".into())
                })?;
                let override_col = string_option(config, "text_column")
                    .or_else(|| string_option(config, "prompt_column"));
                slot.insert(
                    infer_row_layout(&first.value, override_col.as_deref())
                        .map_err(DatasetError::Validation)?,
                )
            }
        };
        let output_override = string_option(config, "output_column");

        // Fixed per-request output length. `--hf-output-len` and
        // `--dataset-filter output_len=N` both arrive as JSON strings; an
        // authored Config-v2 `source.outputLen` arrives as a JSON number.
        // Accept all three, but keep the document route's numeric zero meaning
        // "no override": a numeric `outputLen: 0` means no override, while
        // textual `0` is a real override.
        let fixed_output = match config.format_options.get("output_len") {
            None => None,
            Some(value) => {
                let length = usize_option(config, "output_len", 0)?;
                if value.is_number() && length == 0 {
                    None
                } else {
                    Some(u32::try_from(length).map_err(|_| {
                        DatasetError::Validation("format option output_len must fit u32".into())
                    })?)
                }
            }
        };
        let budget = TokenBudget::from_config(config)?;

        // Extracting and tokenising each row's prompt/completion and applying the
        // token-budget filter touch only the row's own JSON, not the shared segment
        // pool or session-id generator - precompute per row in parallel (as the
        // sibling public composers do), then intern the survivors serially. The
        // prepass runs on the bounded composer pool so a many-core host does not
        // fan a few hundred small rows across its whole global pool.
        //
        // The prepared row keeps the extracted prompt as a `Cow` borrowing the
        // row, so the serial intern pass reuses that single extraction instead
        // of scanning the row a second time. A fixed output length answers
        // `output_tokens` without the reference completion, so
        // `want_completion` stops the extraction being done at all: that is one
        // `String` per row and, for the message layout, a full assistant scan.
        let prep = HfAutoPrep {
            layout,
            output_override: output_override.as_deref(),
            fixed_output,
            want_completion: fixed_output.is_none(),
            budget: &budget,
            tokenizer,
        };
        // State the batch total before the first encode so a cold build repays
        // its one-time encode-path setup once, scaled by this prepass's own
        // width. `warm_encode_path` runs only after the build, so this build is
        // the only chance the corpus has to publish the prepared path; without
        // it every row encodes on the unprepared one.
        tokenizer.prepare_batch_for(
            hf_auto_total_bytes(
                &rows,
                layout,
                output_override.as_deref(),
                prep.want_completion,
            ),
            prepass_width_at(rows.len(), PARALLEL_PREPASS_MIN_ROWS),
        );
        let prepared: Vec<Option<PreparedHfAutoRow<'_>>> =
            run_prepass_borrowing(&rows, &prep, PARALLEL_PREPASS_MIN_ROWS, prepare_hf_auto_row)?;

        let mut conversations = Vec::new();
        let skipped = prepared.iter().filter(|row| row.is_none()).count();
        self.examined.set(self.examined.get() + rows.len());
        self.skipped.set(self.skipped.get() + skipped);
        // Enforce the conversation cap before interning: discarded survivors
        // must not leave orphan segments or advance model/RNG/session state.
        for prepared_row in prepared.into_iter().flatten().take(max_conversations) {
            let input_tokens = Some(u64::from(prepared_row.prompt_token_count));
            // The prompt is already a `str` (borrowed or owned), so the `&str`
            // entry point stores the node without re-validating UTF-8 over
            // every prompt byte and without wrapping the text in a `Bytes` it
            // hands straight back, exactly as the sibling
            // `HfInstructionComposer` already does.
            let handle = segments.intern_text_str(
                "user",
                &prepared_row.prompt,
                prepared_row.prompt_token_count,
            )?;
            let mut turn = Turn {
                max_tokens: Some(prepared_row.output_tokens.max(1)),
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
            self.finalizer.finalize_turn(&mut turn)?;
            let mut conversation = Conversation::new(session_ids.next_id());
            conversation.turns.push(turn);
            conversations.push(conversation);
        }

        tracing::debug!(
            kept = conversations.len(),
            total = rows.len(),
            skipped,
            "composed HF auto-detected dataset window"
        );
        Ok(conversations)
    }

    fn finish(&self, conversations: usize) -> Result<()> {
        let examined = self.examined.get();
        let skipped = self.skipped.get();
        // Account for the whole corpus before the empty check. A load whose
        // rows were all rejected by the token budget must still report how many
        // were dropped and how far it fell short of the requested cap.
        warn_on_short_conversation_cap(self.config, examined, conversations, skipped);
        if conversations == 0 {
            return Err(DatasetError::Validation(format!(
                "no valid samples after processing HF dataset ({skipped} of {examined} rows were \
                 rejected by the token budget or had no usable prompt); try --hf-text-column \
                 or a different subset/split"
            )));
        }
        Ok(())
    }
}

/// Output length used when an auto-detected row has no reference completion.
const DEFAULT_OUTPUT_TOKENS: u32 = 128;

/// Extract one auto-detected row's prompt and reference completion.
///
/// Borrows the authored text for the flat, `turns`, and message layouts; only
/// the joined layout has to synthesize (and therefore own) its prompt. The
/// prepass keeps the returned [`Cow`] in [`PreparedHfAutoRow`], so the intern
/// pass reuses the single extraction instead of scanning the row again.
fn auto_row_prompt<'a>(
    row: &'a RawRow,
    layout: &RowLayout,
    output_override: Option<&str>,
    want_completion: bool,
) -> Option<(Cow<'a, str>, Option<Cow<'a, str>>)> {
    let obj = row.value.as_object()?;
    let (prompt, completion): (Cow<'a, str>, Option<Cow<'a, str>>) = match layout {
        RowLayout::Prompt {
            prompt_field,
            completion_field,
        } => {
            let raw = obj.get(prompt_field.as_str());
            let prompt = if prompt_field == "turns" {
                raw.and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(Value::as_str)
                    .map_or(Cow::Borrowed(""), Cow::Borrowed)
            } else {
                raw.and_then(Value::as_str)
                    .map_or(Cow::Borrowed(""), Cow::Borrowed)
            };
            let completion = want_completion
                .then(|| {
                    output_override
                        .or(completion_field.as_deref())
                        .and_then(|c| {
                            obj.get(c).and_then(|v| {
                                v.as_array()
                                    .and_then(|a| a.first())
                                    .and_then(Value::as_str)
                                    .or_else(|| v.as_str())
                                    .map(Cow::Borrowed)
                            })
                        })
                })
                .flatten();
            (prompt, completion)
        }
        RowLayout::Joined {
            fields,
            completion_field,
        } => {
            let parts: Vec<&str> = fields
                .iter()
                .filter_map(|c| obj.get(c.as_str()).and_then(Value::as_str))
                .collect();
            if parts.is_empty() {
                return None;
            }
            let completion = want_completion
                .then(|| {
                    output_override
                        .or(completion_field.as_deref())
                        .and_then(|c| obj.get(c).and_then(Value::as_str).map(Cow::Borrowed))
                })
                .flatten();
            (Cow::Owned(parts.join("\n\n")), completion)
        }
        RowLayout::Messages(field) => {
            // Read the row's own message array in place: both lookups only
            // borrow it, so cloning the array would copy every message of
            // every row for nothing.
            let msgs = obj.get(field.as_str()).and_then(Value::as_array)?;
            (
                Cow::Borrowed(crate::dataset::huggingface::hf_detect::first_user_message(
                    msgs,
                )?),
                if want_completion {
                    crate::dataset::huggingface::hf_detect::first_assistant_message(msgs)
                        .map(Cow::Borrowed)
                } else {
                    None
                },
            )
        }
    };
    Some((prompt, completion))
}

/// Total bytes the auto-detected prepass is about to encode for `rows`.
///
/// Follows [`auto_row_prompt`]'s field selection without materializing joined
/// prompts. It is an upper bound on what is actually encoded: a row the token
/// budget drops is counted because its token count is not known before encoding.
fn hf_auto_total_bytes(
    rows: &[RawRow],
    layout: &RowLayout,
    output_override: Option<&str>,
    want_completion: bool,
) -> usize {
    rows.iter()
        .filter_map(|row| {
            if let RowLayout::Joined {
                fields,
                completion_field,
            } = layout
            {
                let object = row.value.as_object()?;
                let mut prompt_bytes = 0_usize;
                let mut parts = 0_usize;
                for text in fields
                    .iter()
                    .filter_map(|field| object.get(field).and_then(Value::as_str))
                {
                    if parts > 0 {
                        prompt_bytes = prompt_bytes.saturating_add(2);
                    }
                    prompt_bytes = prompt_bytes.saturating_add(text.len());
                    parts += 1;
                }
                if parts == 0 {
                    return None;
                }
                let completion_bytes = if want_completion {
                    output_override
                        .or(completion_field.as_deref())
                        .and_then(|field| object.get(field).and_then(Value::as_str))
                        .map_or(0, str::len)
                } else {
                    0
                };
                Some(prompt_bytes.saturating_add(completion_bytes))
            } else {
                auto_row_prompt(row, layout, output_override, want_completion).map(
                    |(prompt, completion)| {
                        prompt
                            .len()
                            .saturating_add(completion.map_or(0, |completion| completion.len()))
                    },
                )
            }
        })
        .fold(0_usize, usize::saturating_add)
}

/// The per-corpus context an auto-detected prepass needs for every row.
///
/// Passed to [`prepare_hf_auto_row`] separately from the row so the prepass can
/// be a function item whose return type borrows the row's lifetime.
struct HfAutoPrep<'c> {
    layout: &'c RowLayout,
    output_override: Option<&'c str>,
    fixed_output: Option<u32>,
    /// Whether the reference completion is needed at all. A fixed output length
    /// answers `output_tokens` without it, so the extraction is skipped.
    want_completion: bool,
    budget: &'c TokenBudget,
    tokenizer: &'c dyn TextTokenizer,
}

/// Prepare one auto-detected row: extract its prompt and completion, measure
/// both, and apply the token-budget filter.
fn prepare_hf_auto_row<'a>(
    row: &'a RawRow,
    prep: &HfAutoPrep<'_>,
) -> Result<Option<PreparedHfAutoRow<'a>>> {
    let Some((prompt, completion)) =
        auto_row_prompt(row, prep.layout, prep.output_override, prep.want_completion)
    else {
        return Ok(None);
    };

    if prompt.trim().is_empty() {
        return Ok(None);
    }
    // Only the count is ever read, so ask the tokenizer for it directly rather
    // than materializing a token vector per row.
    let prompt_token_count = prep.tokenizer.count(&prompt)?;
    if !prep.budget.prompt_ok(prompt_token_count) {
        return Ok(None);
    }
    let output_tokens: u32 = if let Some(n) = prep.fixed_output {
        n
    } else if let Some(comp) = &completion {
        let c = prep.tokenizer.count(comp)?;
        if c == 0 {
            DEFAULT_OUTPUT_TOKENS
        } else {
            c as u32
        }
    } else {
        DEFAULT_OUTPUT_TOKENS
    };
    if !prep
        .budget
        .total_ok(prompt_token_count, output_tokens as usize)
    {
        return Ok(None);
    }
    // The intern pass only reads the prompt's token count, so keep the count
    // and let any vector free here rather than retaining every row's tokens for
    // the whole corpus between the two passes.
    let prompt_token_count = u32::try_from(prompt_token_count)
        .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?;
    Ok(Some(PreparedHfAutoRow {
        prompt,
        prompt_token_count,
        output_tokens,
    }))
}

/// Total bytes the conversation prepass is about to encode for `rows`.
///
/// Measured through the same extraction the prepass uses, borrowing text where
/// normalization needs no rewrite. The multi-turn arm encodes
/// every adjacent prompt/completion pair; the single-turn arm encodes only the
/// first user message. The total is an upper bound on what is actually encoded:
/// a row the token budget drops after the first encode is counted here because
/// its size cannot be known before it, which is why the seam treats the total as
/// an approximate size.
fn hf_conversation_total_bytes(
    rows: &[RawRow],
    column: &str,
    content_key: &str,
    multi_turn: bool,
) -> usize {
    let mut total = 0_usize;
    for row in rows {
        let Some(object) = row.value.as_object() else {
            continue;
        };
        let Some(messages) = object.get(column).and_then(Value::as_array) else {
            continue;
        };
        let normalized = normalize_hf_messages(messages);
        if multi_turn {
            for (prompt, completion) in hf_message_pairs_borrowed(&normalized, content_key) {
                total = total
                    .saturating_add(prompt.len())
                    .saturating_add(completion.len());
            }
        } else if let Some(prompt) = first_user_message_text(&normalized, content_key) {
            total = total.saturating_add(prompt.len());
        }
    }
    total
}

impl Composer for HfConversationComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let column = string_option(config, "conversation_column")
            .ok_or_else(|| DatasetError::Validation("conversation_column is required".into()))?;
        let content_key =
            string_option(config, "message_content_key").unwrap_or_else(|| "content".into());
        let image_column = string_option(config, "image_column");
        let multi_turn = bool_option(config, "multi_turn", false)?;
        let budget = TokenBudget::from_config(config)?;
        let skip_min_output = config.output_length_distribution.is_some();
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(rows.len());
        // `rows` is consumed by the serial pass below; keep the source total for
        // the unconditional debug accounting that follows it.
        let total = rows.len();
        // Rows this composer drops (a missing conversation column, no usable
        // user message, a pair the token budget rejects). Reported against the
        // requested `max_conversations` below so a row cap applied before
        // composition cannot silently shrink the corpus.
        let mut skipped = 0_usize;

        // Both arms precompute their per-row tokenization on the bounded
        // composer pool: the work touches only the row's own JSON, not the
        // shared segment pool or the session-id generator. `multi_turn`
        // measures every adjacent prompt/completion pair; `single_turn`
        // measures the row's first user message. Interning the survivors stays
        // serial and in row order, so the corpus keeps its order and every
        // token count is exactly the one the prepass measured.
        //
        // The single-turn prepass is behind `single_turn_prepass_enabled()` so
        // one binary can run both shapes; with it off, the loop below extracts
        // and measures the prompt serially, exactly as it did before the
        // fan-out, and the result is byte-identical.
        let single_turn_prepass = !multi_turn && single_turn_prepass_enabled();
        if !multi_turn {
            // Keep publication independent of the fan-out measurement switch.
            let width = if single_turn_prepass {
                prepass_width_at(rows.len(), PARALLEL_PREPASS_MIN_ROWS)
            } else {
                1
            };
            tokenizer.prepare_batch_for(
                hf_conversation_total_bytes(&rows, &column, &content_key, false),
                width,
            );
        }
        let mut multi_turn_prompts: PreparedHfConversationRows = if multi_turn {
            // State the batch total before the first encode so a cold build
            // repays its one-time encode-path setup once, scaled by this
            // prepass's own width. `warm_encode_path` runs only after the
            // build, so without this every pair of the only build encodes on
            // the unprepared path.
            tokenizer.prepare_batch_for(
                hf_conversation_total_bytes(&rows, &column, &content_key, true),
                prepass_width_at(rows.len(), MULTI_TURN_PREPASS_MIN_ROWS),
            );
            let prepare = |row: &RawRow| -> Result<Option<Vec<PreparedHfConversationPair>>> {
                let Some(object) = row.value.as_object() else {
                    return Ok(None);
                };
                let Some(messages) = object.get(&column).and_then(Value::as_array) else {
                    return Ok(None);
                };
                let normalized = normalize_hf_messages(messages);
                let mut prepared = Vec::new();
                for (prompt, completion) in hf_message_pairs(&normalized, &content_key) {
                    // Both counts are only read, so ask for them directly
                    // rather than materializing a token vector per pair.
                    let prompt_tokens = tokenizer.count(&prompt)?;
                    let completion_tokens = tokenizer.count(&completion)?;
                    if !budget.pair_ok(prompt_tokens, completion_tokens, skip_min_output) {
                        return Ok(None);
                    }
                    prepared.push((
                        prompt,
                        Some(u32::try_from(completion_tokens).map_err(|_| {
                            DatasetError::Validation(
                                "HF conversation completion length exceeds u32".into(),
                            )
                        })?),
                        Some(u32::try_from(prompt_tokens).map_err(|_| {
                            DatasetError::Validation(
                                "HF conversation prompt length exceeds u32".into(),
                            )
                        })?),
                    ));
                }
                Ok(Some(prepared))
            };
            // The multi-turn arm carries twice as much encoding per row as the
            // single-turn arm, so it repays the pool's start-up cost at a
            // smaller corpus and uses its own measured floor.
            run_prepass(&rows, MULTI_TURN_PREPASS_MIN_ROWS, prepare)?
        } else {
            // The single-turn arm fills `single_turn_prompts` instead; this one
            // stays empty, and the row loop below never indexes it because it
            // selects on `multi_turn` first.
            Vec::new()
        };
        let mut single_turn_prompts: Vec<Option<PreparedHfConversationSingleTurnRow>> =
            if single_turn_prepass {
                let prepare =
                    |row: &RawRow| -> Result<Option<PreparedHfConversationSingleTurnRow>> {
                        let Some(object) = row.value.as_object() else {
                            return Ok(None);
                        };
                        let Some(messages) = object.get(&column).and_then(Value::as_array) else {
                            return Ok(None);
                        };
                        let normalized = normalize_hf_messages(messages);
                        let Some(prompt) = first_user_message(&normalized, &content_key) else {
                            return Ok(None);
                        };
                        let prompt_tokens = u32::try_from(tokenizer.encode(&prompt)?.len())
                            .map_err(|_| {
                                DatasetError::Validation("text token count exceeds u32".into())
                            })?;
                        Ok(Some((prompt, prompt_tokens)))
                    };
                run_prepass(&rows, PARALLEL_PREPASS_MIN_ROWS, prepare)?
            } else {
                Vec::new()
            };

        for (row_index, row) in rows.into_iter().enumerate() {
            let object = require_object(&row.value, &row.origin)?;
            let Some(messages) = object.get(&column).and_then(Value::as_array) else {
                skipped += 1;
                continue;
            };
            let prompts = if multi_turn {
                // The parallel prepass already normalized and tokenized this
                // row's pairs; move them out rather than cloning the prompt
                // text (and re-normalizing the message array) a second time.
                multi_turn_prompts[row_index].take().unwrap_or_default()
            } else if single_turn_prepass {
                // Same for the single-turn arm: the prepass already extracted
                // the first user message and measured it, so hand the count to
                // the turn composer instead of encoding the prompt again.
                single_turn_prompts[row_index]
                    .take()
                    .map(|(prompt, prompt_tokens)| vec![(prompt, None, Some(prompt_tokens))])
                    .unwrap_or_default()
            } else {
                // Prepass disabled: the pre-fan-out serial arm. Extract the
                // first user message here and measure it once, so the turn
                // composer is handed the count instead of encoding the prompt
                // a second time.
                let normalized = normalize_hf_messages(messages);
                let mut prompts = Vec::new();
                if let Some(prompt) = first_user_message(&normalized, &content_key) {
                    // Only the count is recorded, so ask for it directly rather
                    // than materializing a token vector per row.
                    let count = u32::try_from(tokenizer.count(&prompt)?).map_err(|_| {
                        DatasetError::Validation("HF conversation prompt length exceeds u32".into())
                    })?;
                    prompts.push((prompt, None, Some(count)));
                }
                prompts
            };
            if prompts.is_empty() {
                skipped += 1;
                continue;
            }
            let first_images = match &image_column {
                Some(column) => media_from_value(object.get(column), MediaKind::Image)?,
                None => Vec::new(),
            };
            let mut conversation = Conversation::new(session_ids.next_id());
            for (index, (prompt, max_tokens, prompt_tokens)) in prompts.into_iter().enumerate() {
                if image_column.is_none() {
                    // No media column means every turn is text-only; skip the
                    // authored-media group and its contents buffer.
                    conversation.turns.push(compose_text_turn(
                        &prompt,
                        tokenizer,
                        segments,
                        &mut finalizer,
                        max_tokens,
                        prompt_tokens,
                    )?);
                    continue;
                }
                let mut groups = vec![AuthoredMedia {
                    kind: MediaKind::Text,
                    name: String::new(),
                    contents: vec![Cow::Owned(prompt)],
                }];
                if index == 0 {
                    groups.extend(first_images.clone());
                }
                conversation.turns.push(compose_media_turn(
                    groups,
                    config,
                    tokenizer,
                    segments,
                    &mut finalizer,
                    max_tokens,
                    prompt_tokens,
                )?);
            }
            conversations.push(conversation);
        }
        // Unconditional accounting, matching the oracle's debug summary
        // (`hf_conversation.py:279-282`): it fires even when the token budget
        // rejected every row and no `max_conversations` was requested. It is
        // `debug!`, so a zero-survivor load is silent at the default `info`
        // level — `warn_on_short_conversation_cap` below is the only
        // always-on signal, and it speaks only when an integer cap was
        // requested and missed.
        tracing::debug!(
            produced = conversations.len(),
            total,
            skipped,
            "composed HF conversation dataset; rows with no usable message or a pair the token \
             budget rejected were skipped"
        );
        warn_on_short_conversation_cap(config, total, conversations.len(), skipped);
        Ok(conversations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn row(index: usize) -> RawRow {
        RawRow {
            source_scope: None,
            value: serde_json::json!({ "prompt": format!("row {index}") }),
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index },
        }
    }

    /// `supports_windowed_load` is the single advancing-cursor capability: the
    /// registry consults it both to admit an explicit `window_size` and to
    /// refill a conversation cap past rows the composer drops. It must follow
    /// the *resolved* acquisition route, not the authored `hf_route`, because
    /// an unpinned text-only source that `auto` sends to the artifacts has no
    /// pager.
    #[test]
    fn window_support_uses_the_real_resolved_hf_route() {
        use aiperf_core::env::hf_route::HfRoute;

        let loader = HfAutoDatasetLoader::default();
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        assert!(loader.supports_windowed_load(&config));
        config.hf_route = HfRoute::Auto;
        assert!(!loader.supports_windowed_load(&config));
        config.hf_format_declares_media = true;
        assert!(loader.supports_windowed_load(&config));
        config.hf_format_declares_media = false;
        config
            .options
            .insert("image_column".into(), serde_json::json!("image"));
        assert!(loader.supports_windowed_load(&config));
        config.options.clear();
        if let DatasetSource::HuggingFace {
            config: subset,
            split,
            ..
        } = &mut config.source
        {
            subset.clear();
            split.clear();
        }
        assert!(loader.supports_windowed_load(&config));
        if let DatasetSource::HuggingFace { revision, .. } = &mut config.source {
            *revision = Some("pin".into());
        }
        for route in [HfRoute::Viewer, HfRoute::Auto, HfRoute::Artifact] {
            config.hf_route = route;
            assert!(!loader.supports_windowed_load(&config));
        }
        if let DatasetSource::HuggingFace { revision, .. } = &mut config.source {
            *revision = None;
        }
        assert!(
            !loader.supports_windowed_load(&config),
            "an invalid artifact route is not a pager"
        );
        for source in [
            DatasetSource::Inline(serde_json::json!([])),
            DatasetSource::Path("rows.jsonl".into()),
            DatasetSource::Url("https://example.invalid/rows.jsonl".into()),
        ] {
            assert!(!loader.supports_windowed_load(&LoadConfig::new(source)));
        }
    }

    /// A new windowed build must not resume a prior build's cursor, or its first
    /// page would be a cache hit on the prior walk's revision.
    #[test]
    fn reset_window_discards_a_pending_cursor() {
        let loader = HfAutoDatasetLoader::default();
        *loader
            .cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(HfLoadCursor::Rest {
            dataset: "org/ds".into(),
            subset: "default".into(),
            split: "train".into(),
            offset: 100,
            total: Some(250),
            revision: Some("rev-1".into()),
            cache_safe: true,
        });
        crate::dataset::loader::DatasetLoader::reset_window(&loader);
        assert!(
            loader
                .cursor
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_none(),
            "reset_window must discard the pending cursor"
        );
    }

    /// Without a bounded pool the prepass runs serially on the calling thread
    /// instead of falling back to rayon's process-wide pool, whose failed
    /// initialization panics.
    ///
    /// The test calls the same helper `run_prepass` delegates to, with the pool
    /// argument forced to `None`, so it exercises the exact failure arm without
    /// needing to make a real `ThreadPoolBuilder::build` fail. Index alignment,
    /// row order, and the calling thread are all asserted, so a fallback that
    /// reached a worker thread or reordered rows would fail here.
    #[test]
    fn prepass_without_a_pool_runs_serially_on_the_calling_thread() {
        let caller = std::thread::current().id();
        let rows: Vec<RawRow> = (0..4).map(row).collect();
        let observed = Mutex::new(Vec::new());

        let prepared = run_prepass_on(None, &rows, |row| {
            observed
                .lock()
                .expect("the observation mutex is never poisoned")
                .push(std::thread::current().id());
            Ok(row.origin.to_string())
        })
        .expect("serial fallback cannot fail");

        assert_eq!(
            prepared,
            [
                "inline record 0",
                "inline record 1",
                "inline record 2",
                "inline record 3",
            ],
            "the fallback must preserve row order and index alignment"
        );
        let threads = observed.into_inner().expect("not poisoned");
        assert_eq!(threads.len(), rows.len(), "every row must be visited once");
        assert!(
            threads.iter().all(|id| *id == caller),
            "the no-pool fallback must run on the calling thread, never a \
             rayon worker: {threads:?}"
        );
    }

    /// The media prepass width is the number of largest-row working sets the
    /// headroom holds beside every row's retained output, between one and the
    /// pool width. Unknown headroom or nothing to estimate keeps the pool
    /// width; no headroom, or a row larger than all of it, still runs one row
    /// at a time rather than refusing it.
    #[test]
    fn media_prepass_width_fits_the_largest_row_beside_retained_outputs() {
        const GIB: u64 = 1 << 30;
        let width = |pool_width: usize, estimates: &[HfRowImageEstimate], headroom: u64| {
            media_prepass_width(pool_width, MediaPrepassTotals::of(estimates), headroom)
        };
        let rows = |working_set_bytes: u64, retained_bytes: u64, count: usize| {
            vec![
                HfRowImageEstimate {
                    working_set_bytes,
                    retained_bytes,
                };
                count
            ]
        };
        // Rows with nothing to size keep the pool width.
        assert_eq!(width(16, &rows(0, 0, 4), GIB), 16);
        assert_eq!(width(16, &[], GIB), 16);
        // Plenty of headroom keeps the pool width.
        assert_eq!(width(16, &rows(90 << 20, 0, 4), 64 * GIB), 16);
        // An 8 GiB pod with 6 GiB free and near-limit images: six at a time.
        assert_eq!(width(16, &rows(GIB, 0, 4), 6 * GIB), 6);
        assert_eq!(width(16, &rows(GIB, 0, 4), 7 * GIB - 1), 6);
        // Retained outputs come off the headroom first: 4 x 512 MiB leaves 4 GiB.
        assert_eq!(width(16, &rows(GIB, 512 << 20, 4), 6 * GIB), 4);
        // Outputs alone fill the headroom, or one row is larger than all of
        // it: serial, never refused.
        assert_eq!(width(16, &rows(GIB, 2 * GIB, 4), 6 * GIB), 1);
        assert_eq!(width(16, &rows(GIB, 0, 4), 0), 1);
        assert_eq!(width(16, &rows(4 * GIB, 0, 1), GIB), 1);
        // The largest row sizes the width, not the average.
        let mut mixed = rows(GIB / 16, 0, 100);
        mixed.push(HfRowImageEstimate {
            working_set_bytes: 2 * GIB,
            retained_bytes: 0,
        });
        assert_eq!(width(16, &mixed, 6 * GIB), 3);
        // Extremes neither overflow nor exceed the pool.
        assert_eq!(width(16, &rows(1, 0, 1), u64::MAX), 16);
        assert_eq!(width(16, &rows(u64::MAX, u64::MAX, 3), u64::MAX), 1);
        assert_eq!(width(0, &rows(1, 0, 1), u64::MAX), 1);
    }

    /// Estimation skips rows the composer will not normalize, and a row whose
    /// header lies past its prefix is re-estimated whole on the calling thread.
    #[test]
    fn media_row_estimation_skips_uncomposed_rows_and_defers_long_headers() {
        use base64::Engine as _;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("a test pool starts");
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::new(40, 30))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let mut jpeg = Vec::new();
        image::DynamicImage::ImageRgb8(image::RgbImage::new(48, 16))
            .write_to(
                &mut std::io::Cursor::new(&mut jpeg),
                image::ImageFormat::Jpeg,
            )
            .unwrap();
        let mut long_header = jpeg[..2].to_vec();
        for _ in 0..2 {
            long_header.extend_from_slice(&[0xFF, 0xEF, 0xFF, 0xFF]);
            long_header.extend(std::iter::repeat_n(0_u8, 0xFFFF - 2));
        }
        long_header.extend_from_slice(&jpeg[2..]);
        let cell = |bytes: &[u8]| {
            serde_json::json!({ "image": {
                "bytes": base64::engine::general_purpose::STANDARD.encode(bytes)
            } })
        };
        let rows: Vec<RawRow> = [
            cell(&png),
            cell(&long_header),
            cell(&png),
            serde_json::json!({"image": {"bytes": "€€"}}),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, value)| RawRow {
            value,
            ..row(index)
        })
        .collect();
        let whole = |value: &serde_json::Value| {
            hf_image_cells_estimate(value.get("image"), true).expect("whole reads never defer")
        };
        let skip_third = |row: &RawRow| !matches!(row.origin, RowOrigin::Inline { index: 2 });
        let estimates = estimate_media_rows(&pool, &rows, "image", &skip_third);
        assert_eq!(
            estimates,
            vec![
                whole(&rows[0].value),
                whole(&rows[1].value),
                HfRowImageEstimate::default(),
                HfRowImageEstimate::default(),
            ]
        );
        assert!(
            estimates[1].working_set_bytes > 0,
            "the long-header row was estimated from its whole cell"
        );
    }

    /// The narrowed prepass really runs at its width, on a load-local pool,
    /// keeps rows index-aligned, and a width of one never leaves the calling
    /// thread.
    #[test]
    fn media_prepass_runs_at_its_sized_width() {
        let shared = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("a test pool starts");
        let rows: Vec<RawRow> = (0..32).map(row).collect();
        for (width, expected) in [
            (4, Some(4)),
            (8, Some(4)),
            (2, Some(2)),
            (1, None),
            (0, None),
        ] {
            let observed = Mutex::new(Vec::new());
            let prepared = run_prepass_ordered_with_width(&shared, width, &rows, |row| {
                observed
                    .lock()
                    .expect("the observation mutex is never poisoned")
                    .push(rayon::current_thread_index().map(|_| rayon::current_num_threads()));
                Ok(row.origin.to_string())
            });
            let values: Vec<String> = prepared
                .into_iter()
                .map(|result| result.expect("no row fails"))
                .collect();
            assert_eq!(
                values,
                (0..32)
                    .map(|index| format!("inline record {index}"))
                    .collect::<Vec<_>>(),
                "width {width} must keep rows index-aligned"
            );
            let observed = observed.into_inner().expect("not poisoned");
            assert!(
                observed.iter().all(|threads| *threads == expected),
                "width {width}: expected every row on {expected:?} threads, saw {observed:?}"
            );
        }
    }

    /// Without a bounded pool the ordered prepass runs serially on the calling
    /// thread instead of falling back to rayon's process-wide pool, whose
    /// failed initialization panics.
    ///
    /// `run_media_prepass` discovers its pool, so its `None` arm is only
    /// reachable by making a real `ThreadPoolBuilder::build` fail. The test
    /// calls the pool-injected helper it delegates to with the pool forced to
    /// `None`, exercising that exact failure arm. `rayon::current_thread_index`
    /// is `None` on a plain thread and `Some` on a rayon worker, so a fallback
    /// that reached the process-wide pool would fail this assertion even though
    /// the values and their order were unchanged.
    #[test]
    fn ordered_prepass_without_a_pool_runs_serially_on_the_calling_thread() {
        let rows: Vec<RawRow> = (0..4).map(row).collect();
        let observed = Mutex::new(Vec::new());

        let prepared = run_prepass_ordered_on(None, &rows, |row| {
            observed
                .lock()
                .expect("the observation mutex is never poisoned")
                .push(rayon::current_thread_index());
            Ok(row.origin.to_string())
        });

        let values: Vec<String> = prepared
            .into_iter()
            .map(|result| result.expect("serial fallback cannot fail"))
            .collect();
        assert_eq!(
            values,
            [
                "inline record 0",
                "inline record 1",
                "inline record 2",
                "inline record 3",
            ],
            "the fallback must preserve row order and index alignment"
        );
        let indexes = observed.into_inner().expect("not poisoned");
        assert_eq!(indexes.len(), rows.len(), "every row must be visited once");
        assert!(
            indexes.iter().all(Option::is_none),
            "the no-pool fallback must run on the calling thread, never a \
             rayon worker: {indexes:?}"
        );

        // Prove the discriminator above is not vacuous: the same observation
        // taken through the process-wide pool — the fallback this arm must not
        // take — is always a worker index. Without this control, an arm that
        // silently reached the global pool could still look serial if the
        // thread index were never populated.
        let global_indexes = Mutex::new(Vec::new());
        rows.par_iter().for_each(|_| {
            global_indexes
                .lock()
                .expect("the observation mutex is never poisoned")
                .push(rayon::current_thread_index());
        });
        let global_indexes = global_indexes.into_inner().expect("not poisoned");
        assert_eq!(global_indexes.len(), rows.len());
        assert!(
            global_indexes.iter().all(Option::is_some),
            "control: a process-wide-pool fan-out must be observed on rayon \
             workers, so the serial assertion above can distinguish the two \
             arms: {global_indexes:?}"
        );
    }

    /// A load below `PARALLEL_PREPASS_MIN_ROWS` never starts the pool: the
    /// work stays on the calling thread, so the fixed pool start and wake-up
    /// cost measured at 8 rows is not paid.
    ///
    /// Without the floor, `run_prepass` would hand a nine-row load to the
    /// pool, and every visit would carry an `aiperf-hf-prepass-*` thread id
    /// instead of the caller's.
    #[test]
    fn short_loads_never_start_the_prepass_pool() {
        let caller = std::thread::current().id();
        let rows: Vec<RawRow> = (0..PARALLEL_PREPASS_MIN_ROWS - 1).map(row).collect();
        let observed = Mutex::new(Vec::new());

        let prepared = run_prepass(&rows, PARALLEL_PREPASS_MIN_ROWS, |row| {
            observed
                .lock()
                .expect("the observation mutex is never poisoned")
                .push(std::thread::current().id());
            Ok(row.origin.to_string())
        })
        .expect("the serial short-load path cannot fail");

        assert_eq!(prepared.len(), rows.len());
        let threads = observed.into_inner().expect("not poisoned");
        assert_eq!(
            threads.len(),
            rows.len(),
            "one visit per row below the floor"
        );
        assert!(
            threads.iter().all(|id| *id == caller),
            "a load below PARALLEL_PREPASS_MIN_ROWS must stay on the calling \
             thread and never start the pool: {threads:?}"
        );
    }

    /// The borrowing prepass obeys the same floor as [`run_prepass`].
    ///
    /// `run_prepass_borrowing` is the helper the auto-detected `hf` prepass
    /// uses, and a version of it that took the bounded pool unconditionally
    /// would fan a short load across `aiperf-hf-prepass-*` workers instead of
    /// keeping it on the calling thread. That is the measured +110% at 8 rows
    /// the floor exists to prevent, so this test guards the arm the
    /// non-borrowing test cannot reach.
    #[test]
    fn short_borrowing_loads_never_start_the_prepass_pool() {
        let caller = std::thread::current().id();
        let rows: Vec<RawRow> = (0..PARALLEL_PREPASS_MIN_ROWS - 1).map(row).collect();
        let observed = Mutex::new(Vec::new());

        let prepared =
            run_prepass_borrowing(&rows, &(), PARALLEL_PREPASS_MIN_ROWS, |row, _context| {
                observed
                    .lock()
                    .expect("the observation mutex is never poisoned")
                    .push(std::thread::current().id());
                Ok(row.origin.to_string())
            })
            .expect("the serial short-load path cannot fail");

        assert_eq!(prepared.len(), rows.len());
        let threads = observed.into_inner().expect("not poisoned");
        assert_eq!(
            threads.len(),
            rows.len(),
            "one visit per row below the floor"
        );
        assert!(
            threads.iter().all(|id| *id == caller),
            "a borrowing load below PARALLEL_PREPASS_MIN_ROWS must stay on the \
             calling thread and never start the pool: {threads:?}"
        );
    }

    use super::PREPASS_MIN_TOTAL_PROMPT_BYTES;
    use super::PreparedHfAutoRow;
    use super::{RawRow, RowOrigin};
    use super::{format_template, prepass_prompt, templated_prompt_total_bytes};
    use std::borrow::Cow;

    /// The prepass byte floor must sit between the measured keys that bracket
    /// the crossover, rather than at an arbitrary round number.
    ///
    /// `spec_al_mbpp` (500 rows / 39,324 prompt bytes) regressed −0.556 ms
    /// under the ungated prepass; `spec_al_humaneval` (164 rows / 73,980 B)
    /// won +1.292 ms and `spec_al_math500` (500 rows / 97,946 B) won
    /// +3.071 ms. The least-squares crossover over those three is 49.7 KB.
    #[test]
    fn the_prepass_byte_floor_sits_between_the_measured_keys() {
        // A compile-time pin: the floor and the measured byte totals are both
        // constants, so this fails the build rather than a run if the floor is
        // ever moved outside the measured bracket.
        const {
            assert!(
                PREPASS_MIN_TOTAL_PROMPT_BYTES > 39_324,
                "spec_al_mbpp (39,324 B) must be gated off"
            );
            assert!(
                PREPASS_MIN_TOTAL_PROMPT_BYTES > 49_706,
                "the floor must sit above the fitted crossover"
            );
            assert!(
                PREPASS_MIN_TOTAL_PROMPT_BYTES <= 73_980,
                "spec_al_humaneval (73,980 B) must keep the prepass"
            );
            assert!(
                PREPASS_MIN_TOTAL_PROMPT_BYTES <= 97_946,
                "spec_al_math500 (97,946 B) must keep the prepass"
            );
        }
    }

    /// The auto-detected prepass must retain each row's prompt token count,
    /// not its token vector: the vector is only ever read for `len()`, so
    /// holding it across the prepass-to-intern span kept four bytes per prompt
    /// token of the entire corpus resident (about 200 MB at 250,000 rows).
    ///
    /// A row that carried the vector would be strictly larger than one that
    /// carries the borrowed prompt and the two counts, so this fails if the
    /// vector is put back.
    #[test]
    fn prepared_auto_row_retains_counts_not_token_vectors() {
        use std::mem::size_of;
        // The row keeps the borrowed-or-synthesized prompt and the two counts.
        // It must never carry the token vector, which is four bytes per prompt
        // token held across the whole prepass-to-intern span.
        assert_eq!(
            size_of::<PreparedHfAutoRow<'_>>(),
            size_of::<(Cow<'_, str>, u32, u32)>(),
            "the prepass table must hold the borrowed prompt and the two counts"
        );
        assert!(
            size_of::<PreparedHfAutoRow<'_>>() < size_of::<(String, Vec<u32>, u32)>(),
            "retaining the token vector would make a prepared row larger"
        );
    }

    fn templated_row(index: usize, code_bytes: usize) -> RawRow {
        RawRow {
            source_scope: None,
            value: serde_json::json!({
                "code": "c".repeat(code_bytes),
                "change_request": format!("change {index}"),
            }),
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index },
        }
    }

    const TEMPLATE: &str = "Original file: ```python {code} ```\nChange: {change_request}\n";

    /// The gate's byte total must be the exact length the prepass will encode,
    /// without formatting the corpus on the calling thread.
    ///
    /// The measure is derived from the template's literal segments and the
    /// columns it references, so a drift from `format_template` would make the
    /// gate decide on a number the prepass never produces.
    #[test]
    fn the_templated_byte_total_matches_the_formatted_prompt() {
        let rows: Vec<RawRow> = (0..8).map(|index| templated_row(index, 17)).collect();
        let formatted: usize = rows
            .iter()
            .map(|row| {
                format_template(
                    TEMPLATE,
                    row.value.as_object().expect("the fixture is an object"),
                    &row.origin,
                )
                .expect("the fixture template is well formed")
                .len()
            })
            .sum();
        assert_eq!(
            templated_prompt_total_bytes(&rows, TEMPLATE),
            formatted,
            "the gate must measure exactly the bytes the prepass encodes"
        );
    }

    /// A template the serial pass would reject must leave the gate off, so the
    /// error is raised in row order by the pass that owns it.
    #[test]
    fn a_malformed_template_leaves_the_byte_gate_off() {
        let rows: Vec<RawRow> = (0..4).map(|index| templated_row(index, 8)).collect();
        for malformed in ["unmatched {code", "empty {} field", "stray } brace"] {
            assert_eq!(
                templated_prompt_total_bytes(&rows, malformed),
                0,
                "{malformed:?} must not admit the prepass"
            );
        }
    }

    /// The prepass must resolve a template, not fall back to the prompt column:
    /// a templated corpus has no readable prompt column, so a prepass that
    /// ignored the template would measure nothing on these keys.
    #[test]
    fn the_prepass_resolves_a_prompt_template() {
        let row = templated_row(0, 4);
        let resolved = prepass_prompt(&row, "change_request", Some(TEMPLATE))
            .expect("a well-formed template resolves");
        assert_eq!(
            resolved.as_ref(),
            "Original file: ```python cccc ```\nChange: change 0\n"
        );
        assert!(
            matches!(resolved, Cow::Owned(_)),
            "a templated prompt must be materialized for the serial pass"
        );
        assert_eq!(
            prepass_prompt(&row, "change_request", None).as_deref(),
            Some("change 0"),
            "without a template the prompt column is borrowed"
        );
    }

    /// The shipped Blazedit catalog keys render the oracle's prompt bytes.
    ///
    /// The golden holds a row and the prompt the oracle's
    /// `HFInstructionResponseDatasetLoader` produces for it with the
    /// `plugins.yaml` template (`prompt_template.format(**row)`,
    /// `dataset/loader/hf_instruction_response.py:84-85`). Both the serial
    /// composer and the parallel prepass must format the catalog's own
    /// template into exactly those bytes; a whitespace-collapsed template
    /// changes every Blazedit request prompt.
    #[test]
    fn blazedit_catalog_templates_render_the_oracle_prompt() {
        let golden: Value = serde_json::from_str(include_str!(
            "../../../../../contracts/public-datasets/v1/blazedit-prompt-golden.json"
        ))
        .expect("parse the Blazedit oracle golden");
        let expected = golden["expected_prompt"]
            .as_str()
            .expect("golden prompt is text");
        let row = RawRow {
            source_scope: None,
            value: golden["row"].clone(),
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index: 0 },
        };
        for name in ["blazedit_5k", "blazedit_10k"] {
            let meta = aiperf_core::config::model::public_catalog::lookup(name)
                .unwrap_or_else(|| panic!("catalog key {name} is missing"));
            let template = meta
                .options
                .get("prompt_template")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{name} authors a prompt_template"));
            let prompt_column = meta
                .options
                .get("prompt_column")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{name} authors a prompt_column"));
            assert_eq!(
                prompt_of(&row, Some(template), prompt_column)
                    .expect("the serial composer formats the catalog template")
                    .as_ref(),
                expected,
                "{name}: serial composer prompt"
            );
            assert_eq!(
                prepass_prompt(&row, prompt_column, Some(template)).as_deref(),
                Some(expected),
                "{name}: prepass prompt"
            );
        }
    }

    /// `blazedit_10k` (90 rows) and `blazedit_5k` (96 rows) contain about
    /// 1.0 MB and 0.58 MB of prompt bytes. The byte gate admits them
    /// independently of their row counts.
    #[test]
    fn a_blazedit_sized_templated_corpus_clears_the_byte_floor() {
        let template = format!("{}{{code}}{}", "x".repeat(64), "{change_request}");
        for rows in [90_usize, 96] {
            let corpus: Vec<RawRow> = (0..rows)
                .map(|index| templated_row(index, 11_000))
                .collect();
            let total = templated_prompt_total_bytes(&corpus, &template);
            assert!(
                total >= PREPASS_MIN_TOTAL_PROMPT_BYTES,
                "{rows} rows at ~11 KB of prompt each ({total} B) must clear the \
                 {PREPASS_MIN_TOTAL_PROMPT_BYTES} B floor"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn hf_image_column_uses_the_hosted_no_io_resolver() {
        use aiperf_core::rng::RngRoot;
        use aiperf_core::tokenizers::TiktokenTokenizer;

        let mut config = ComposeConfig::new("model", RngRoot::new(Some(7)));
        config
            .format_options
            .insert("prompt_column".into(), serde_json::json!("prompt"));
        config
            .format_options
            .insert("image_column".into(), serde_json::json!("image"));
        config.media_resolver = std::sync::Arc::new(crate::hosted::media::HostedMediaResolver);
        let row = RawRow {
            source_scope: None,
            // A path that does not exist: a regression hands it to the local
            // reader and fails the assertion below, rather than blocking on an
            // endless `/dev/zero` read.
            value: serde_json::json!({"prompt":"x","image":"/not/read/hosted-hf-image.png"}),
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index: 0 },
        };
        let mut segments = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        let error = HfInstructionComposer
            .compose(
                vec![row],
                &config,
                &TiktokenTokenizer::builtin(),
                &mut segments,
                &mut programs,
                &mut session_ids,
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("requires file or network I/O"),
            "the HF image column reached a different resolver: {error:#}"
        );
    }
}
