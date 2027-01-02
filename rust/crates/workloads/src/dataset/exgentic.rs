// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exgentic v1/v2 agent LLM trace replay.
//!
//! Recorded request snapshots are normalized into OpenAI message/tool shapes,
//! sorted by span time, and replayed either as one delayed session or as
//! independent absolute fixed-schedule requests.

/// Package handle applying this crate's Exgentic dataset-format bundle.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinExgenticDatasetFormats;

/// Private marker selecting this bundle's dataset-format registrations.
struct BuiltinExgenticDatasetFormatsMarker;

/// The bundle selector a built-in Exgentic dataset-format declaration names.
pub(crate) fn builtin_exgentic_dataset_formats_bundle_type_id() -> std::any::TypeId {
    std::any::TypeId::of::<BuiltinExgenticDatasetFormatsMarker>()
}

impl BuiltinExgenticDatasetFormats {
    /// Apply this bundle's dataset-format registrations to `registry`.
    pub fn apply(
        registry: &mut crate::dataset::loaders::LoaderRegistry,
    ) -> crate::dataset::Result<()> {
        crate::dataset::loaders::apply_dataset_format_bundle::<BuiltinExgenticDatasetFormatsMarker>(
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
    std::hint::black_box(BuiltinExgenticDatasetFormats);
}

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::Hasher;

use async_trait::async_trait;
use bytes::Bytes;
use rustc_hash::FxHasher;
use serde_json::{Map, Value};
use tracing::info;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::load_public_rows_capped;
use crate::dataset::loader::{DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow};
use crate::dataset::loaders::compose::{
    ComposeConfig, Composer, MAX_CONVERSATIONS_KEY, SessionIdGenerator,
    warn_on_short_conversation_cap_in,
};
use crate::dataset::model::{Conversation, ConversationContextMode, Turn};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::LayeredSegmentBuilder;

/// Exgentic v1 loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExgenticDatasetLoader;
/// Exgentic v2 loader with benchmark-filter support.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExgenticV2DatasetLoader;
/// Shared Exgentic composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExgenticComposer;

/// Pinned Exgentic v1 dataset revision.
pub const EXGENTIC_V1_REVISION: &str = "70036b93a04e61b0ea2706a68b962f4f26774587";
/// Pinned Exgentic v2 dataset revision.
pub const EXGENTIC_V2_REVISION: &str = "4b8ad4ab198438e5a170f9171c19c6a2cf7c1814";

#[async_trait]
impl DatasetLoader for ExgenticDatasetLoader {
    fn name(&self) -> &str {
        "exgentic"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        is_exgentic_probe(probe)
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        load_exgentic(config, false).await
    }
    /// v1's `load` returns a **prefix** of the source: it annotates every row
    /// with `__aiperf_fixed_schedule` and drops, reorders and samples none.
    ///
    /// The v1 authored filters run in the **composer**, not here. The oracle
    /// validates a row's shape, filters it, converts it, and only then checks
    /// the conversation bound (`exgentic.py::_convert_rows`), so a filtered-out
    /// row must not consume a slot the author meant for a kept row. The read
    /// therefore cannot be capped and the registry cannot truncate before
    /// composition: both would drop rows the filter would have kept, and a
    /// corpus whose first `max_rows` rows are all filtered out would fail with
    /// "nothing matched" even though later rows match. The composer applies
    /// `max_conversations` after filtering, exactly as the oracle does.
    /// This currently fetches and decodes the whole pinned v1 split even on
    /// the default, unfiltered journey. The conversation bound limits composed
    /// output, not source bytes, setup time, or peak decode memory. Large span
    /// schemas can make that whole-corpus materialization expensive.
    ///
    /// v2 filters inside `load`, so its output is not a prefix; it keeps the
    /// default (`false`) for the read and lets the registry truncate its
    /// already-filtered rows.
    fn row_cap_bounds_source_read(&self) -> bool {
        false
    }
    /// The v1 composer filters rows and applies `max_conversations` itself, so
    /// the registry must not truncate the loaded rows to `max_rows` first.
    fn row_cap_applies_before_compose(&self) -> bool {
        false
    }
    // `load_exgentic` reads through `load_public_rows`, which reads a local
    // Parquet file through `jsonl_or_json_rows`. It takes a single file, never
    // a shard directory.
    fn reads_parquet(&self) -> bool {
        true
    }
    fn reads_parquet_directories(&self) -> bool {
        false
    }
    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
    fn default_context_mode(&self) -> Option<ConversationContextMode> {
        Some(ConversationContextMode::MessageArrayWithResponses)
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::exgentic::BuiltinExgenticDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "ExgenticDatasetLoader",
        },
        id: "exgentic",
        registration_order: 3,
        register: |registry| registry.register_declared(
            "exgentic",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(ExgenticDatasetLoader),
                ::std::sync::Arc::new(ExgenticComposer),
            )
        ),
    }
);

#[async_trait]
impl DatasetLoader for ExgenticV2DatasetLoader {
    fn name(&self) -> &str {
        "exgentic_v2"
    }
    fn can_load(&self, _probe: &DatasetProbe) -> bool {
        false
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        load_exgentic(config, true).await
    }
    // `load_exgentic` reads through `load_public_rows`, which reads a local
    // Parquet file through `jsonl_or_json_rows`. It takes a single file, never
    // a shard directory.
    fn reads_parquet(&self) -> bool {
        true
    }
    fn reads_parquet_directories(&self) -> bool {
        false
    }
    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
    fn default_context_mode(&self) -> Option<ConversationContextMode> {
        Some(ConversationContextMode::MessageArrayWithResponses)
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::exgentic::BuiltinExgenticDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "ExgenticV2DatasetLoader",
        },
        id: "exgentic_v2",
        registration_order: 2,
        register: |registry| registry.register_declared(
            "exgentic_v2",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(ExgenticV2DatasetLoader),
                ::std::sync::Arc::new(ExgenticComposer),
            )
        ),
    }
);

fn is_exgentic_probe(probe: &DatasetProbe) -> bool {
    probe.value.as_ref().is_some_and(|value| {
        value.get("models").is_some_and(Value::is_array)
            && value.get("spans").is_some_and(Value::is_array)
    })
}

/// Key strings for the `config.options` bag, shared by the acceptance
/// allow-list and every read site so the two lists cannot drift in spelling.
const HARNESS_KEY: &str = "harness";
const SOURCE_MODEL_KEY: &str = "source_model";
const BENCHMARK_KEY: &str = "benchmark";
const FIXED_SCHEDULE_KEY: &str = "fixed_schedule";

/// Filter keys the oracle's `ExgenticDatasetFilters` accepts, in the oracle's
/// declaration order (used verbatim in the refusal message). `benchmark` is
/// gated to v2 by a separate, more specific error, so it stays listed here for
/// both loaders.
///
/// Consumers: each key is read at `load_exgentic` below (`option_string`), then
/// applied by the v2 load filter (`rows.retain`) or the v1 composer filter
/// (`ExgenticComposer::compose`).
const SUPPORTED_FILTER_KEYS: &[&str] = &[HARNESS_KEY, SOURCE_MODEL_KEY, BENCHMARK_KEY];

/// Non-filter options that ride the same `config.options` bag. The loader
/// stamps `fixed_schedule` onto every row, and the runtime inserts
/// `max_conversations` as the public-dataset entry bound
/// (`dataset_build.rs::effective_public_dataset_options`); neither is a
/// selection filter, so the strict key check must accept both.
///
/// Consumers, so an allow-list entry is never accepted without one:
/// `fixed_schedule` is read at `load_exgentic` below. `max_conversations` is
/// **not** read from `config.options` in the loader — the runtime copies the
/// same authored map onto `compose.format_options` (`dataset_build.rs:1311` and
/// `:1327`), and `ExgenticComposer::compose` reads it from there
/// (`MAX_CONVERSATIONS_KEY`, imported from the crate that owns the option bag)
/// while `public_dataset_max_rows` (`dataset_build.rs:1373`) bounds the load by
/// it. An entry added here with no
/// such consumer silently reintroduces the unknown-key bug this check exists to
/// prevent: a missing allow-list entry fails loudly, but an accepted entry with
/// no reader does not.
const REPLAY_OPTION_KEYS: &[&str] = &[FIXED_SCHEDULE_KEY, MAX_CONVERSATIONS_KEY];

/// Reject an unknown filter key with the accepted-key list, mirroring the
/// oracle's `ExgenticDatasetFilters` (`extra="forbid"`) and this workspace's
/// sibling `HCuaPerfFilters::parse`.
fn validate_filter_keys(options: &Map<String, Value>) -> Result<()> {
    for key in options.keys() {
        if SUPPORTED_FILTER_KEYS.contains(&key.as_str())
            || REPLAY_OPTION_KEYS.contains(&key.as_str())
        {
            continue;
        }
        return Err(DatasetError::Validation(format!(
            "Invalid Exgentic dataset filters: unknown filter key {key:?}; supported filter keys: {} (replay options {} are also accepted)",
            SUPPORTED_FILTER_KEYS.join(", "),
            REPLAY_OPTION_KEYS.join(", ")
        )));
    }
    Ok(())
}

async fn load_exgentic(config: &LoadConfig, v2: bool) -> Result<Vec<RawRow>> {
    validate_filter_keys(&config.options)?;
    // Read sites for the accepted keys. Every key named in `SUPPORTED_FILTER_KEYS`
    // / `REPLAY_OPTION_KEYS` above must be read here (or, for
    // `max_conversations`, by the composer via `format_options`) — see those
    // constants' docs for why an accepted-but-unread key is a bug.
    let harness_filter = option_string(&config.options, HARNESS_KEY);
    let model_filter = option_string(&config.options, SOURCE_MODEL_KEY).map(canonical_source_model);
    let benchmark_filter = option_string(&config.options, BENCHMARK_KEY);
    if !v2 && benchmark_filter.is_some() {
        return Err(DatasetError::Validation(
            "Exgentic benchmark filter is supported only for v2 traces".into(),
        ));
    }
    validate_filter_pair(harness_filter.as_deref(), model_filter.as_deref(), v2)?;
    let fixed_schedule = config
        .options
        .get(FIXED_SCHEDULE_KEY)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| DatasetError::Validation("fixed_schedule must be boolean".into()))
        })
        .transpose()?
        .unwrap_or(false);
    let revision = if v2 {
        EXGENTIC_V2_REVISION
    } else {
        EXGENTIC_V1_REVISION
    };
    let mut pinned = config.clone();
    if let DatasetSource::HuggingFace {
        revision: configured,
        ..
    } = &mut pinned.source
    {
        if configured
            .as_deref()
            .is_some_and(|configured| configured != revision)
        {
            return Err(DatasetError::Validation(format!(
                "Exgentic {} is pinned to revision {revision}, not {:?}",
                if v2 { "v2" } else { "v1" },
                configured.as_deref()
            )));
        }
        *configured = Some(revision.into());
    }
    let mut rows = load_public_rows_capped(&pinned).await?;
    for row in &mut rows {
        if let Some(object) = row.value.as_object_mut() {
            object.insert(
                "__aiperf_fixed_schedule".into(),
                Value::Bool(fixed_schedule),
            );
        }
    }
    if v2 {
        // The v2 oracle admits filters at load: a filtered-out malformed row
        // never errors. The v1 oracle instead interleaves per row (validate
        // shape → filter → convert → bound), so v1 filters in the composer —
        // see below. Production populates `load.options` and
        // `compose.format_options` from the same authored options, so the two
        // stages never disagree on a v2 run.
        rows.retain(|row| {
            let Some(object) = row.value.as_object() else {
                return true;
            };
            let harness = object.get("harness").and_then(Value::as_str).unwrap_or("");
            let models = object
                .get("models")
                .and_then(Value::as_array)
                .map(|models| {
                    models
                        .iter()
                        .filter_map(Value::as_str)
                        .map(canonical_source_model)
                        .collect::<HashSet<_>>()
                })
                .unwrap_or_default();
            let benchmark = object.get("benchmark").and_then(Value::as_str);
            harness_filter
                .as_ref()
                .is_none_or(|filter| harness.eq_ignore_ascii_case(filter))
                && model_filter.as_ref().is_none_or(|filter| {
                    models
                        .iter()
                        .any(|model| model.eq_ignore_ascii_case(filter))
                })
                && benchmark_filter
                    .as_ref()
                    .is_none_or(|filter| benchmark == Some(filter.as_str()))
        });
    }
    Ok(rows)
}

impl Composer for ExgenticComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        _tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        _session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let max_conversations = config
            .format_options
            .get(MAX_CONVERSATIONS_KEY)
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                DatasetError::Validation(
                    "Exgentic requires positive max_conversations to bound composed conversations"
                        .into(),
                )
            })?;
        // The v1 oracle filters after shape validation and before span parsing
        // (`_convert_row` order); the composer applies the v1 authored filters
        // here since the v1 load path does not pre-filter (v2 filters at load —
        // see `load_exgentic`). The filter values are format-level metadata:
        // read them once, not once per row.
        let harness_filter = option_string(&config.format_options, HARNESS_KEY);
        let model_filter =
            option_string(&config.format_options, SOURCE_MODEL_KEY).map(canonical_source_model);
        let benchmark_filter = option_string(&config.format_options, BENCHMARK_KEY);
        let mut seen = HashSet::new();
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::new();
        // Recorded traces repeat one tool-definition payload across every span
        // of a session; the real corpus carries up to ~400 KiB of schema per
        // span. Normalizing it is a pure function of the payload, so compose
        // caches the wire bytes by content instead of re-parsing and
        // re-serializing the same schema for every span.
        let mut tool_wire = ToolWireCache::default();
        let mut stats = LoadStats::default();
        // Rows this composer drops, for the shortfall report below. Two causes,
        // and the second is not user-selected: a harness/model/benchmark
        // filter excludes the row, or every span in the row is skipped
        // (failed, non-LLM, or zero-token) so `parsed` is empty. Either way the
        // row is gone from the row-capped source and its slot cannot be
        // refilled, so the corpus can come out short of `max_conversations`
        // without the info accounting naming the missed cap.
        let mut skipped = 0_usize;
        // Source rows this composer was handed; `rows` is consumed by the loop.
        let examined = rows.len();
        for (row_index, row) in rows.into_iter().enumerate() {
            let object = row.value.as_object().ok_or_else(|| {
                DatasetError::Validation(format!("{}: Exgentic row must be object", row.origin))
            })?;
            let harness = nonempty_string(object, "harness", row_index + 1)?;
            let session_id = nonempty_string(object, "session_id", row_index + 1)?;
            let models = object
                .get("models")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "Exgentic row {} models must be an array",
                        row_index + 1
                    ))
                })?;
            if models
                .iter()
                .any(|model| model.as_str().is_none_or(str::is_empty))
            {
                return Err(DatasetError::Validation(format!(
                    "Exgentic row {} models must contain non-empty strings",
                    row_index + 1
                )));
            }
            let spans = object
                .get("spans")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "Exgentic row {} spans must be an array",
                        row_index + 1
                    ))
                })?;
            // The oracle validates span elements with the row shape, before
            // filtering: a filtered-out row with a non-object span still
            // errors. Check it here, not in the parse loop below the filter.
            if !spans.iter().all(Value::is_object) {
                return Err(DatasetError::Validation(format!(
                    "Exgentic row {} spans must be a list of objects",
                    row_index + 1
                )));
            }
            let fixed = object
                .get("__aiperf_fixed_schedule")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if let Some(filter) = &harness_filter
                && !harness.eq_ignore_ascii_case(filter)
            {
                skipped += 1;
                continue;
            }
            if let Some(filter) = &model_filter {
                let row_models: HashSet<_> = models
                    .iter()
                    .filter_map(Value::as_str)
                    .map(canonical_source_model)
                    .collect();
                if !row_models
                    .iter()
                    .any(|model| model.eq_ignore_ascii_case(filter))
                {
                    skipped += 1;
                    continue;
                }
            }
            if let Some(filter) = &benchmark_filter {
                let benchmark = object.get("benchmark").and_then(Value::as_str);
                if benchmark != Some(filter.as_str()) {
                    skipped += 1;
                    continue;
                }
            }
            let mut parsed = Vec::new();
            for (span_index, span) in spans.iter().enumerate() {
                match parse_span_outcome(session_id, span_index, span, &mut tool_wire)? {
                    SpanOutcome::Parsed(span) => parsed.push(span),
                    SpanOutcome::Skipped(skip) => stats.record_skip(skip),
                }
            }
            parsed.sort_by(|left, right| {
                left.start_ms
                    .total_cmp(&right.start_ms)
                    .then(left.span_index.cmp(&right.span_index))
            });
            if parsed.is_empty() {
                skipped += 1;
                continue;
            }
            if !seen.insert(session_id.to_string()) {
                return Err(DatasetError::DuplicateSession(session_id.to_string()));
            }
            stats.sessions += 1;
            stats.requests += parsed.len() as u64;
            let _ = harness;
            if fixed {
                let session_start = parsed[0].start_ms;
                let mut previous_end: Option<f64> = None;
                for span in parsed {
                    if previous_end.is_some_and(|end| span.start_ms < end) {
                        stats.overlap += 1;
                    }
                    previous_end = Some(span.end_ms);
                    let id = format!("{session_id}:{}", span.span_index);
                    let mut turn = compose_span_turn(
                        span,
                        session_id,
                        Some(session_start),
                        None,
                        &mut finalizer,
                        segments,
                    )?;
                    turn.delay_ms = None;
                    let mut conversation = Conversation::new(id);
                    conversation.context_mode = config
                        .stamped_context_mode(ConversationContextMode::MessageArrayWithResponses);
                    conversation.turns.push(turn);
                    conversations.push(conversation);
                }
            } else {
                let mut conversation = Conversation::new(session_id);
                conversation.context_mode =
                    config.stamped_context_mode(ConversationContextMode::MessageArrayWithResponses);
                let mut previous_end = None;
                for span in parsed {
                    let delay = previous_end.map(|end: f64| (span.start_ms - end).max(0.0));
                    if previous_end.is_some_and(|end| span.start_ms < end) {
                        stats.overlap += 1;
                    }
                    previous_end = Some(span.end_ms);
                    conversation.turns.push(compose_span_turn(
                        span,
                        session_id,
                        None,
                        delay,
                        &mut finalizer,
                        segments,
                    )?);
                }
                conversations.push(conversation);
            }
            if seen.len() >= max_conversations {
                break;
            }
        }
        // The oracle discloses the same accounting at info level
        // (`ExgenticDatasetLoader._convert_rows`). A silent skip is an
        // unlabelled degraded condition: the replay is smaller than the corpus
        // and the user must be able to tell by how much and why. The accounting
        // precedes the empty check, as it does for the Hugging Face composers,
        // so an all-dropped load reports how many rows it dropped rather than
        // only the generic "nothing matched" error.
        info!(
            sessions = stats.sessions,
            requests = stats.requests,
            skipped_failed = stats.failed,
            skipped_non_llm = stats.non_llm,
            skipped_zero_token = stats.zero_token,
            overlapping_calls = stats.overlap,
            "loaded Exgentic sessions"
        );
        // The info accounting above names the emitted sessions and the skipped
        // spans, but not the requested cap the corpus missed. A dropped row
        // leaves the replay shorter than `max_conversations` with no other
        // signal, so report it.
        //
        // v1's composer owns the bound and is handed the whole source (the
        // registry neither caps the read nor truncates before compose), so a
        // shortfall here is always source exhaustion: the composer would have
        // reached the cap had the matching rows existed. `ComposeConfig::
        // row_cap_bounded_source` is what tells the diagnostic that, so the
        // report never recommends raising a cap that cannot add rows.
        //
        // The cap bounds **sessions** (`seen`), while the `fixed_schedule`
        // path emits one conversation per span, so `conversations.len()` counts
        // spans there and would hide a shortfall whenever a session carries
        // more than one. The message says "sessions" for the same reason: a
        // session count reported as a conversation count would be wrong on
        // that path.
        warn_on_short_conversation_cap_in(config, examined, seen.len(), skipped, "sessions");
        if conversations.is_empty() {
            return Err(DatasetError::Validation(
                "no replayable Exgentic spans matched the selected filters".into(),
            ));
        }
        Ok(conversations)
    }
}

#[derive(Debug)]
struct ParsedSpan {
    start_ms: f64,
    end_ms: f64,
    span_index: usize,
    input_tokens: u64,
    max_tokens: u32,
    /// The normalized message array, already serialized as its wire bytes.
    messages: Vec<u8>,
    /// The normalized tool definitions, already serialized as wire bytes.
    tools: Option<Bytes>,
    extra_body: Option<Map<String, Value>>,
}

/// Bytes one compose pass's tool-definition memo may retain.
///
/// The memo's useful size is bounded by the distinct payloads a corpus actually
/// carries, not by its row count: the pinned `exgentic` corpus has 4 distinct
/// schemas and `exgentic_v2` has 10, at ~423 KiB each, so a real run retains a
/// few MiB. A corpus with a *distinct* schema per session would instead retain
/// ~423 KiB per row, so the memo is bounded in bytes rather than by an entry
/// count — an entry cap is the wrong shape, because the same number of entries
/// can be a few KiB or hundreds of MiB depending on the schemas.
///
/// Past the bound a payload is still normalized and returned correctly; the
/// memo simply stops growing, so it retains `min(distinct bytes, this budget)`
/// and never scales with the corpus. The bound is deliberately far above a real
/// corpus (4–10 payloads, ~4 MiB) so it never changes a measured load.
const MAX_TOOL_WIRE_CACHE_BYTES: usize = 64 << 20;

/// Memoized normalized wire bytes for distinct tool-definition payloads.
///
/// The normalized bytes are a pure function of the payload, so the same schema
/// repeated on every span of a session is parsed, rebuilt and serialized once.
/// The cache is local to one compose pass, so it cannot outlive the rows it was
/// derived from, and it holds only the distinct payloads a run actually sees.
///
/// Unlike the random-pool memo, this one owns its keys and values (the authored
/// payload has no longer-lived owner to borrow from), so the budget below bounds
/// the retained payload itself, not just map overhead.
struct ToolWireCache {
    entries: HashMap<u64, (Vec<u8>, Option<Bytes>)>,
    /// Authored key bytes plus normalized wire bytes currently retained.
    retained_bytes: usize,
    /// Retained-byte ceiling; [`MAX_TOOL_WIRE_CACHE_BYTES`] outside tests.
    max_bytes: usize,
}

impl Default for ToolWireCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            retained_bytes: 0,
            max_bytes: MAX_TOOL_WIRE_CACHE_BYTES,
        }
    }
}

/// Why the oracle does not replay a recorded span.
///
/// The oracle counts each class separately and discloses the totals; the
/// native loader must skip exactly the same spans and report the same counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpanSkip {
    /// Not an LLM call (`type` is neither `llm_call` nor an untyped `chat`
    /// operation).
    NonLlm,
    /// An LLM call whose recorded status code is the failure code `2`.
    Failed,
    /// An LLM call with a zero input or output token count.
    ZeroToken,
}

/// The outcome of classifying one recorded span.
enum SpanOutcome {
    Parsed(ParsedSpan),
    Skipped(SpanSkip),
}

/// Parse one span, discarding the skip reason.
///
/// Production composition reads [`SpanOutcome`] so it can disclose what it
/// skipped; the parity tests exercise the parse result directly.
#[cfg(test)]
fn parse_span(
    session_id: &str,
    span_index: usize,
    value: &Value,
    tool_wire: &mut ToolWireCache,
) -> Result<Option<ParsedSpan>> {
    Ok(parse_span_outcome(session_id, span_index, value, tool_wire)?.into_parsed())
}

impl SpanOutcome {
    #[cfg(test)]
    fn into_parsed(self) -> Option<ParsedSpan> {
        match self {
            Self::Parsed(span) => Some(span),
            Self::Skipped(_) => None,
        }
    }
}

/// Bytes one cache entry retains: the authored key plus the normalized wire.
fn tool_wire_entry_bytes(entry: &(Vec<u8>, Option<Bytes>)) -> usize {
    entry.0.len() + entry.1.as_ref().map_or(0, Bytes::len)
}

impl ToolWireCache {
    /// Normalized wire bytes for one `gen_ai.tool.definitions` value.
    ///
    /// An absent column returns `None` before any cache work. A present column
    /// is keyed by its authored bytes and cached with its normalized result
    /// (which is `None` for an empty definition list).
    fn wire(&mut self, value: Option<&Value>) -> Result<Option<Bytes>> {
        let Some(value) = value else {
            return Ok(None);
        };
        // A JSON-encoded column is keyed by its authored text; a native array
        // (v2) is keyed by its canonical serialization. Either way the key is
        // exactly the input the normalization reads.
        let source = match value {
            Value::String(text) => Cow::Borrowed(text.as_bytes()),
            other => Cow::Owned(serde_json::to_vec(other)?),
        };
        let key = hash_bytes(source.as_ref());
        if let Some((cached_source, wire)) = self.entries.get(&key)
            && cached_source.as_slice() == source.as_ref()
        {
            return Ok(wire.clone());
        }
        let wire = normalize_tools(Some(value))?
            .map(|tools| serde_json::to_vec(&tools).map(Bytes::from))
            .transpose()?;
        // A hash collision on an existing key replaces that entry, so its bytes
        // leave the budget as the new entry's bytes enter it.
        let replaced_bytes = self.entries.get(&key).map_or(0, tool_wire_entry_bytes);
        let entry_bytes = source.len() + wire.as_ref().map_or(0, Bytes::len);
        if self.retained_bytes - replaced_bytes + entry_bytes <= self.max_bytes {
            self.entries
                .insert(key, (source.into_owned(), wire.clone()));
            self.retained_bytes = self.retained_bytes - replaced_bytes + entry_bytes;
        }
        Ok(wire)
    }
}

/// Fast content hash for the tool-definition cache key.
///
/// Only used to index the cache; a hit is confirmed with a byte comparison, so
/// a collision costs a miss, never a wrong result.
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(bytes);
    hasher.finish()
}

/// Load accounting disclosed once per completed load, mirroring the oracle's
/// `Counter` in `_convert_rows`.
#[derive(Debug, Default)]
struct LoadStats {
    /// Sessions with at least one replayable span.
    sessions: u64,
    /// Replayable spans across those sessions.
    requests: u64,
    non_llm: u64,
    failed: u64,
    zero_token: u64,
    /// Consecutive replayable spans whose start precedes the previous end.
    overlap: u64,
}

impl LoadStats {
    fn record_skip(&mut self, skip: SpanSkip) {
        match skip {
            SpanSkip::NonLlm => self.non_llm += 1,
            SpanSkip::Failed => self.failed += 1,
            SpanSkip::ZeroToken => self.zero_token += 1,
        }
    }
}

fn parse_span_outcome(
    session_id: &str,
    span_index: usize,
    value: &Value,
    tool_wire: &mut ToolWireCache,
) -> Result<SpanOutcome> {
    let span = value.as_object().ok_or_else(|| {
        DatasetError::Validation(format!(
            "Exgentic session {session_id:?} span {span_index} must be an object"
        ))
    })?;
    // Borrow the attributes. They carry every authored message, tool body and
    // system prompt in the span, so the previous deep clone copied the whole
    // recorded transcript once per span before anything read it.
    let attributes = span.get("attributes").and_then(Value::as_object);
    let replayable = span.get("type").and_then(Value::as_str) == Some("llm_call")
        || (span.get("type").is_none()
            && attribute(attributes, "gen_ai.operation.name").and_then(Value::as_str)
                == Some("chat"));
    // The oracle tests replayability before failure, so a span that is both
    // non-LLM and failed counts as non-LLM. Keep that order.
    if !replayable {
        return Ok(SpanOutcome::Skipped(SpanSkip::NonLlm));
    }
    let failed = span
        .get("status")
        .and_then(Value::as_object)
        .and_then(|status| status.get("code"))
        .and_then(Value::as_i64)
        == Some(2);
    if failed {
        return Ok(SpanOutcome::Skipped(SpanSkip::Failed));
    }
    let input_tokens = positive_integer(
        attributes,
        "gen_ai.usage.input_tokens",
        session_id,
        span_index,
    )?;
    let output_tokens = positive_integer(
        attributes,
        "gen_ai.usage.output_tokens",
        session_id,
        span_index,
    )?;
    if input_tokens == 0 || output_tokens == 0 {
        return Ok(SpanOutcome::Skipped(SpanSkip::ZeroToken));
    }
    let start_ms = parse_timestamp(span.get("start_time").and_then(Value::as_str).ok_or_else(
        || {
            DatasetError::Validation(format!(
                "Exgentic session {session_id:?} span {span_index} has no start_time"
            ))
        },
    )?)?;
    let end_ms = parse_timestamp(span.get("end_time").and_then(Value::as_str).ok_or_else(
        || {
            DatasetError::Validation(format!(
                "Exgentic session {session_id:?} span {span_index} has no end_time"
            ))
        },
    )?)?;
    if end_ms < start_ms {
        return Err(DatasetError::Validation(format!(
            "Exgentic session {session_id:?} span {span_index} ends before it starts"
        )));
    }
    let requested = attribute(attributes, "gen_ai.request.max_tokens")
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .filter(|value| *value > 0)
                .ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "Exgentic session {session_id:?} span {span_index} max_tokens must be positive integer"
                    ))
                })
        })
        .transpose()?;
    let observed_output_tokens = u32::try_from(output_tokens).map_err(|_| {
        DatasetError::Validation(format!(
            "Exgentic session {session_id:?} span {span_index} output token count exceeds u32"
        ))
    })?;
    let mut messages = MessageArray::new();
    normalize_system(
        attribute(attributes, "gen_ai.system_instructions"),
        &mut messages,
    )?;
    normalize_messages(
        attribute(attributes, "gen_ai.input.messages").ok_or_else(|| {
            DatasetError::Validation(format!(
                "Exgentic session {session_id:?} span {span_index} has no input messages"
            ))
        })?,
        &mut messages,
    )?;
    let messages = messages.finish();
    let tools = tool_wire.wire(attribute(attributes, "gen_ai.tool.definitions"))?;
    let extra_body = request_extra_body(attributes)?;
    Ok(SpanOutcome::Parsed(ParsedSpan {
        start_ms,
        end_ms,
        span_index,
        input_tokens,
        max_tokens: requested.unwrap_or(observed_output_tokens),
        messages,
        tools,
        extra_body,
    }))
}

fn compose_span_turn(
    span: ParsedSpan,
    session_id: &str,
    fixed_start: Option<f64>,
    delay: Option<f64>,
    finalizer: &mut crate::dataset::loaders::compose::TurnFinalizer<'_>,
    segments: &mut LayeredSegmentBuilder,
) -> Result<Turn> {
    let messages = segments.intern_raw(Bytes::from(span.messages))?;
    let tools = span
        .tools
        .map(|tools| segments.intern_raw(tools.as_ref()))
        .transpose()?;
    let extra_body = span
        .extra_body
        .map(|extra| -> Result<_> {
            Ok(segments.intern_raw(Bytes::from(serde_json::to_vec(&extra)?))?)
        })
        .transpose()?;
    // One key and one value: written straight to its wire bytes instead of
    // allocating a map, a key `String`, and an output buffer per turn.
    let mut header_wire = Vec::with_capacity(session_id.len() + 24);
    header_wire.extend_from_slice(b"{\"x-dynamo-session-id\":");
    write_str(&mut header_wire, session_id)?;
    header_wire.push(b'}');
    let headers = segments.intern_raw(Bytes::from(header_wire))?;
    let mut turn = Turn {
        max_tokens: Some(span.max_tokens),
        input_tokens: Some(span.input_tokens),
        timestamp_ms: fixed_start.map(|start| span.start_ms - start),
        delay_ms: delay,
        raw_messages: Some(messages),
        tools,
        extra_body,
        extra_headers: Some(headers),
        ..Turn::default()
    };
    finalizer.finalize_turn(&mut turn)?;
    Ok(turn)
}

/// Normalized messages, accumulated as a JSON array directly in the buffer
/// that is interned as the turn's message payload.
///
/// Building the same array as a `Value` tree and re-serializing it allocated a
/// map, its entries, and a fresh output buffer for every recorded message of
/// every span; writing the wire once removes the tree and the second pass.
struct MessageArray {
    bytes: Vec<u8>,
    entries: usize,
}

impl MessageArray {
    fn new() -> Self {
        Self {
            bytes: vec![b'['],
            entries: 0,
        }
    }

    /// Grow for an estimated payload so the array does not reallocate on the
    /// way to its final size.
    fn reserve(&mut self, additional: usize) {
        self.bytes.reserve(additional);
    }

    fn begin_entry(&mut self) {
        if self.entries > 0 {
            self.bytes.push(b',');
        }
        self.entries += 1;
    }

    fn finish(mut self) -> Vec<u8> {
        self.bytes.push(b']');
        self.bytes
    }
}

fn write_str(out: &mut Vec<u8>, text: &str) -> Result<()> {
    serde_json::to_writer(&mut *out, text).map_err(DatasetError::from)
}

fn write_value(out: &mut Vec<u8>, value: &Value) -> Result<()> {
    serde_json::to_writer(&mut *out, value).map_err(DatasetError::from)
}

fn write_values(out: &mut Vec<u8>, values: &[Value]) -> Result<()> {
    serde_json::to_writer(&mut *out, values).map_err(DatasetError::from)
}

/// Approximate wire size of a content-part array, used only to size the buffer.
fn parts_capacity(parts: &[Value]) -> usize {
    let text: usize = parts
        .iter()
        .map(|part| {
            ["content", "thinking", "result"]
                .iter()
                .filter_map(|key| part.get(*key).and_then(Value::as_str))
                .map(str::len)
                .sum::<usize>()
        })
        .sum();
    text + parts.len() * 32
}

/// Approximate wire size of a message array, used only to size the buffer.
fn messages_capacity(messages: &[Value]) -> usize {
    messages
        .iter()
        .map(|message| {
            message
                .get("parts")
                .and_then(Value::as_array)
                .map_or(32, |parts| parts_capacity(parts) + 32)
        })
        .sum()
}

fn normalize_messages(value: &Value, out: &mut MessageArray) -> Result<()> {
    let messages = parse_json_array(value, "gen_ai.input.messages")?;
    let first = out.entries;
    out.reserve(messages_capacity(&messages));
    for message in messages.iter() {
        let message = message.as_object().ok_or_else(|| {
            DatasetError::Validation("Exgentic input messages must be objects".into())
        })?;
        let role = message.get("role").and_then(Value::as_str).ok_or_else(|| {
            DatasetError::Validation("Exgentic message requires string role".into())
        })?;
        let parts = message
            .get("parts")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                DatasetError::Validation("Exgentic message requires parts array".into())
            })?;
        normalize_parts(role, parts, out)?;
    }
    if out.entries == first {
        return Err(DatasetError::Validation(
            "Exgentic input messages cannot be empty".into(),
        ));
    }
    Ok(())
}

fn normalize_parts(role: &str, parts: &[Value], out: &mut MessageArray) -> Result<()> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    // The oracle flushes on part PRESENCE (its content/reasoning lists hold
    // an entry per part, even an empty string) OR when the message has not
    // emitted anything (its `not normalized` is per message), so a message
    // of empty parts is preserved even as the second message of a
    // conversation. Track both explicitly; the output array is shared
    // across a conversation's messages, so it cannot answer the second half.
    let mut saw_part = false;
    let mut emitted = false;
    for part in parts {
        let part = part.as_object().ok_or_else(|| {
            DatasetError::Validation("Exgentic message parts must be objects".into())
        })?;
        match part.get("type").and_then(Value::as_str) {
            Some("text") => {
                saw_part = true;
                if let Some(value) = part.get("content") {
                    push_json_string(&mut content, value)?;
                }
            }
            Some("thinking") => {
                saw_part = true;
                if let Some(value) = part.get("thinking") {
                    push_json_string(&mut reasoning, value)?;
                }
            }
            Some("tool_call") => {
                saw_part = true;
                tool_calls.push(serde_json::json!({
                    "id": part.get("id").cloned().unwrap_or(Value::Null),
                    "type": "function",
                    "function": {
                        "name": part.get("name").cloned().unwrap_or(Value::Null),
                        "arguments": json_string(part.get("arguments").unwrap_or(&Value::Null))?,
                    }
                }));
            }
            Some("tool_call_response") => {
                if saw_part {
                    flush_message(out, role, &mut content, &mut reasoning, &mut tool_calls)?;
                    saw_part = false;
                }
                // The tool response is itself an emission for this message.
                emitted = true;
                write_tool_response(out, part)?;
            }
            other => {
                return Err(DatasetError::Validation(format!(
                    "unsupported Exgentic {role:?} message part {other:?}"
                )));
            }
        }
    }
    if saw_part || !emitted {
        flush_message(out, role, &mut content, &mut reasoning, &mut tool_calls)?;
    }
    Ok(())
}

/// Write the pending text/reasoning/tool-call state as one authored message.
///
/// The buffers are cleared, not replaced, so a message that flushed earlier
/// keeps the capacity it proved it needed.
fn flush_message(
    out: &mut MessageArray,
    role: &str,
    content: &mut String,
    reasoning: &mut String,
    tool_calls: &mut Vec<Value>,
) -> Result<()> {
    out.begin_entry();
    out.bytes.extend_from_slice(b"{\"role\":");
    write_str(
        &mut out.bytes,
        if role == "developer" { "system" } else { role },
    )?;
    out.bytes.extend_from_slice(b",\"content\":");
    write_str(&mut out.bytes, content.as_str())?;
    if !reasoning.is_empty() {
        out.bytes.extend_from_slice(b",\"reasoning_content\":");
        write_str(&mut out.bytes, reasoning.as_str())?;
    }
    if !tool_calls.is_empty() {
        out.bytes.extend_from_slice(b",\"tool_calls\":");
        write_values(&mut out.bytes, tool_calls.as_slice())?;
    }
    out.bytes.push(b'}');
    content.clear();
    reasoning.clear();
    tool_calls.clear();
    Ok(())
}

fn write_tool_response(out: &mut MessageArray, part: &Map<String, Value>) -> Result<()> {
    let content = json_string(part.get("result").unwrap_or(&Value::Null))?;
    out.begin_entry();
    out.bytes
        .extend_from_slice(b"{\"role\":\"tool\",\"tool_call_id\":");
    write_value(&mut out.bytes, part.get("id").unwrap_or(&Value::Null))?;
    out.bytes.extend_from_slice(b",\"content\":");
    write_str(&mut out.bytes, content.as_str())?;
    out.bytes.push(b'}');
    Ok(())
}

fn normalize_system(value: Option<&Value>, out: &mut MessageArray) -> Result<()> {
    let Some(value) = value else {
        return Ok(());
    };
    match value {
        Value::Null => Ok(()),
        // v2 traces store system instructions as a native array of content parts.
        Value::Array(parts) => {
            out.reserve(parts_capacity(parts));
            normalize_parts("system", parts, out)
        }
        // v1 traces store either plain system text or a JSON-encoded parts array.
        Value::String(text) => {
            if text.is_empty() {
                return Ok(());
            }
            if let Ok(parsed) = serde_json::from_str::<Value>(text)
                && let Some(parts) = parsed.as_array()
            {
                out.reserve(parts_capacity(parts));
                normalize_parts("system", parts, out)?;
                return Ok(());
            }
            out.begin_entry();
            out.bytes
                .extend_from_slice(b"{\"role\":\"system\",\"content\":");
            write_str(&mut out.bytes, text.as_str())?;
            out.bytes.push(b'}');
            Ok(())
        }
        _ => Err(DatasetError::Validation(
            "gen_ai.system_instructions must be a string or content-part array".into(),
        )),
    }
}

fn normalize_tools(value: Option<&Value>) -> Result<Option<Vec<Value>>> {
    let Some(value) = value else { return Ok(None) };
    let tools = parse_json_array(value, "gen_ai.tool.definitions")?;
    let mut normalized = Vec::with_capacity(tools.len());
    for tool in tools.iter() {
        let tool = tool
            .as_object()
            .ok_or_else(|| DatasetError::Validation("Exgentic tools must be objects".into()))?;
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            return Err(DatasetError::Validation(format!(
                "unsupported Exgentic tool type {:?}",
                tool.get("type")
            )));
        }
        normalized.push(serde_json::json!({
            "type":"function",
            "function":{
                "name":tool.get("name").cloned().unwrap_or(Value::Null),
                "description":tool.get("description").cloned().unwrap_or(Value::Null),
                "parameters":tool.get("parameters").cloned().unwrap_or(Value::Null),
            }
        }));
    }
    Ok((!normalized.is_empty()).then_some(normalized))
}

fn request_extra_body(
    attributes: Option<&Map<String, Value>>,
) -> Result<Option<Map<String, Value>>> {
    let mut extra = Map::new();
    if let Some(temperature) = attribute(attributes, "gen_ai.request.temperature") {
        let temperature = temperature
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                DatasetError::Validation("gen_ai.request.temperature must be finite".into())
            })?;
        extra.insert("temperature".into(), Value::from(temperature));
    }
    if let Some(stop) = attribute(attributes, "gen_ai.request.stop_sequences") {
        let sequences = match stop {
            Value::Null => Vec::new(),
            Value::Array(items) if items.iter().all(Value::is_string) => items.clone(),
            // v2 may encode the array as a JSON string, or carry a single stop word.
            Value::String(text) => match serde_json::from_str::<Value>(text) {
                Ok(Value::Array(items)) if items.iter().all(Value::is_string) => items,
                _ if !text.is_empty() => vec![Value::String(text.clone())],
                _ => Vec::new(),
            },
            _ => {
                return Err(DatasetError::Validation(
                    "gen_ai.request.stop_sequences must be strings".into(),
                ));
            }
        };
        if !sequences.is_empty() {
            extra.insert("stop".into(), Value::Array(sequences));
        }
    }
    Ok((!extra.is_empty()).then_some(extra))
}

fn parse_json_array<'a>(value: &'a Value, field: &str) -> Result<Cow<'a, [Value]>> {
    let must_be_array = || DatasetError::Validation(format!("{field} must be a JSON array"));
    match value {
        // A JSON-encoded column decodes into a fresh value; a native array is
        // borrowed, because every reader only inspects its elements and copying
        // a recorded transcript's message array was a full second copy.
        Value::String(text) => {
            let parsed: Value = serde_json::from_str(text).map_err(|error| {
                DatasetError::Validation(format!("{field} is not valid JSON: {error}"))
            })?;
            match parsed {
                Value::Array(items) => Ok(Cow::Owned(items)),
                _ => Err(must_be_array()),
            }
        }
        Value::Array(items) => Ok(Cow::Borrowed(items.as_slice())),
        _ => Err(must_be_array()),
    }
}

fn json_string(value: &Value) -> Result<String> {
    match value {
        Value::String(value) => Ok(value.clone()),
        value => serde_json::to_string(value).map_err(DatasetError::from),
    }
}

/// Append [`json_string`]'s text for `value` to `out`. Text parts append
/// directly without an intermediate `String`; other JSON values serialize
/// into the destination through a temporary representation.
fn push_json_string(out: &mut String, value: &Value) -> Result<()> {
    match value {
        Value::String(text) => out.push_str(text),
        other => out.push_str(&serde_json::to_string(other)?),
    }
    Ok(())
}

fn parse_timestamp(value: &str) -> Result<f64> {
    if let Ok(parsed) = chrono::DateTime::parse_from_rfc3339(value) {
        return Ok(parsed.timestamp_micros() as f64 / 1_000.0);
    }
    let parsed =
        chrono::NaiveDateTime::parse_from_str(value, "%Y-%m-%dT%H:%M:%S%.f").map_err(|error| {
            DatasetError::Validation(format!("invalid Exgentic timestamp: {error}"))
        })?;
    Ok(parsed.and_utc().timestamp_micros() as f64 / 1_000.0)
}

fn positive_integer(
    attributes: Option<&Map<String, Value>>,
    key: &str,
    session: &str,
    span: usize,
) -> Result<u64> {
    attribute(attributes, key)
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "Exgentic session {session:?} span {span} has non-integer {key}"
            ))
        })
}

/// Borrow one attribute, absent when the span carried no attributes object or
/// carried an explicit JSON `null` for the key.
///
/// The oracle reads every attribute with `attributes.get(key)` and guards each
/// use with `is not None` (`exgentic.py:340-356`, `:204-214`, `:183-186`), so a
/// stored `null` is indistinguishable from an absent key there. The pinned v2
/// corpus relies on that: 921 of the first shard's spans carry
/// `"gen_ai.request.max_tokens": null`, and rejecting them made the whole
/// `exgentic_v2` key unloadable. Treating `null` as absent here restores the
/// oracle's semantics for every attribute at once, because this is the single
/// reader they all go through.
fn attribute<'a>(attributes: Option<&'a Map<String, Value>>, key: &str) -> Option<&'a Value> {
    attributes
        .and_then(|attributes| attributes.get(key))
        .filter(|value| !value.is_null())
}

fn nonempty_string<'a>(object: &'a Map<String, Value>, key: &str, row: usize) -> Result<&'a str> {
    object
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| DatasetError::Validation(format!("Exgentic row {row} has no {key}")))
}

fn canonical_source_model(value: impl AsRef<str>) -> String {
    let value = value.as_ref();
    let lowered = value.to_ascii_lowercase();
    for prefix in ["openai/azure/", "azure/", "aws/", "gcp/"] {
        if lowered.starts_with(prefix) {
            return value[prefix.len()..].to_string();
        }
    }
    value.to_string()
}

fn option_string(options: &Map<String, Value>, key: &str) -> Option<String> {
    options.get(key).and_then(Value::as_str).map(str::to_string)
}

/// The pinned oracle validates filter values through its
/// CaseInsensitiveStrEnum filter enums before the pair table: an unknown or
/// non-canonical spelling is a validation error, and pair membership
/// compares the normalized values. Mirror both halves here.
fn validate_filter_pair(harness: Option<&str>, model: Option<&str>, v2: bool) -> Result<()> {
    const V1_MODELS: &[&str] = &[
        "deepseek-v3.2",
        "kimi-k2.5",
        "claude-opus-4-5",
        "gemini-3-pro-preview",
        "gpt-4.1",
        "gpt-5.2-2025-12-11",
    ];
    // The v2 loader owns its own filter table and is not constrained here.
    if !v2 {
        if let Some(harness) = harness
            && !matches!(
                harness.to_ascii_lowercase().as_str(),
                "claude_code"
                    | "openai_solo"
                    | "smolagents_code"
                    | "tool_calling"
                    | "tool_calling_with_shortlisting"
            )
        {
            return Err(DatasetError::Validation(format!(
                "unsupported Exgentic harness {harness:?}; available harnesses: claude_code, openai_solo, smolagents_code, tool_calling, tool_calling_with_shortlisting"
            )));
        }
        if let Some(model) = model
            && !V1_MODELS.contains(&model.to_ascii_lowercase().as_str())
        {
            return Err(DatasetError::Validation(format!(
                "unsupported Exgentic source_model {model:?}; available source models: {V1_MODELS:?}"
            )));
        }
    }
    let Some(harness) = harness else {
        return Ok(());
    };
    let Some(model) = model else { return Ok(()) };
    let unsupported = if v2 {
        // The v2 oracle normalizes case through its enums before pair-checking,
        // but the v2 golden pins the native divergence: pair membership
        // compares the authored spelling case-sensitively, so a case-variant
        // unsupported pair slips through native while the oracle rejects it.
        matches!(
            (harness, model),
            (
                "claude_code" | "openai_solo" | "smolagents_code" | "tool_calling",
                "gpt-4.1"
            ) | (
                "tool_calling_with_shortlisting",
                "claude-opus-4-5" | "gpt-4.1" | "gpt-5.2-2025-12-11"
            )
        )
    } else {
        // v1: the oracle's CaseInsensitiveStrEnum normalizes before the pair
        // table, so pair membership compares the lowered spellings.
        let harness = harness.to_ascii_lowercase();
        let model = model.to_ascii_lowercase();
        matches!(
            (harness.as_str(), model.as_str()),
            ("openai_solo" | "tool_calling", "gpt-5.2-2025-12-11")
                | (
                    "smolagents_code",
                    "claude-opus-4-5" | "gemini-3-pro-preview" | "gpt-5.2-2025-12-11"
                )
                | (
                    "tool_calling_with_shortlisting",
                    "claude-opus-4-5" | "gpt-4.1" | "gpt-5.2-2025-12-11"
                )
        )
    };
    if unsupported {
        return Err(DatasetError::Validation(format!(
            "unsupported Exgentic filter combination harness={harness:?}, source_model={model:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use aiperf_core::rng::RngRoot;
    use serde_json::json;

    use super::*;
    use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
    use crate::dataset::{Dataset, DatasetSource};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    /// Neither v1 nor v2 may have its read or its pre-compose rows capped.
    ///
    /// v1's filters run in the composer, so a cap applied before composition
    /// drops rows the filter would have kept; the composer applies
    /// `max_conversations` after filtering. v2 filters inside `load`, so a read
    /// cap would drop rows its filter keeps (the registry truncates its
    /// already-filtered output instead).
    #[test]
    fn neither_loader_bounds_the_source_read_or_truncates_before_compose() {
        assert!(
            !ExgenticDatasetLoader.row_cap_bounds_source_read(),
            "v1 filters in the composer, so a read cap would drop rows its filter keeps"
        );
        assert!(
            !ExgenticDatasetLoader.row_cap_applies_before_compose(),
            "v1's composer applies max_conversations after filtering; a pre-compose \
             truncation would let a filtered-out row consume a kept row's slot"
        );
        assert!(
            !ExgenticV2DatasetLoader.row_cap_bounds_source_read(),
            "v2 filters inside load, so a read cap would drop rows its filter keeps"
        );
        assert!(
            ExgenticV2DatasetLoader.row_cap_applies_before_compose(),
            "v2's loader already filtered, so the registry truncation is its bound"
        );
        // The shortfall diagnostic reads this predicate: only a load whose rows
        // the cap bounded may be told that raising the cap adds rows.
        assert!(
            !ExgenticDatasetLoader.row_cap_bounds_composed_rows(Some(4)),
            "v1's composer is handed the whole source, so its shortfall is source \
             exhaustion, not a cap to raise"
        );
        assert!(
            ExgenticV2DatasetLoader.row_cap_bounds_composed_rows(Some(4)),
            "v2's rows are truncated at the cap, so raising it reads more"
        );
    }

    /// A conversation request must count **matching** rows, not the first
    /// `max_rows` rows of the source.
    ///
    /// The oracle validates a row, filters it, converts it, and only then
    /// checks the conversation bound (`exgentic.py::_convert_rows`). The registry derives `max_rows` from the same
    /// `max_conversations` value (`dataset_builders.rs::public_dataset_max_rows`),
    /// so a cap applied to the read or before composition drops rows the filter
    /// would have kept. This corpus has two rows that fail the harness filter
    /// ahead of the two that match; the oracle yields 2 conversations (pinned ai-dynamo/aiperf @ a56e9873).
    ///
    /// The source is a `.jsonl` URL so the read honours `max_rows` the same way
    /// a Parquet row group does: a cap that reached the read leaves only the two
    /// filtered-out rows. Applying either cap before filtering makes
    /// this test fail with "no replayable Exgentic spans matched".
    #[tokio::test]
    async fn conversation_cap_counts_matching_rows_not_the_first_max_rows() {
        #[derive(Debug)]
        struct StaticFetcher(Vec<u8>, std::sync::Mutex<Vec<String>>);

        #[async_trait::async_trait]
        impl crate::dataset::DatasetFetcher for StaticFetcher {
            async fn fetch(
                &self,
                url: &str,
                _cache_key: &str,
                _bearer_token: Option<&str>,
            ) -> crate::dataset::Result<bytes::Bytes> {
                self.1.lock().unwrap().push(url.to_string());
                if url.contains("/api/datasets/") {
                    return Ok(bytes::Bytes::from(
                        json!({
                            "sha": EXGENTIC_V1_REVISION,
                            "siblings": [{"rfilename": "data/train.jsonl"}],
                        })
                        .to_string(),
                    ));
                }
                Ok(bytes::Bytes::from(self.0.clone()))
            }
            async fn fetch_uncached(
                &self,
                url: &str,
                bearer_token: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> crate::dataset::Result<bytes::Bytes> {
                self.fetch(url, url, bearer_token).await
            }
        }

        let span = json!({
            "type": "llm_call",
            "start_time": "2026-01-01T00:00:00Z",
            "end_time": "2026-01-01T00:00:01Z",
            "attributes": {
                "gen_ai.usage.input_tokens": 10,
                "gen_ai.usage.output_tokens": 3,
                "gen_ai.input.messages":
                    "[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"q\"}]}]"
            }
        });
        let mut body = Vec::new();
        for index in 0..4 {
            let harness = if index < 2 { "other" } else { "claude_code" };
            let row = json!({
                "harness": harness,
                "session_id": format!("s{index}"),
                "models": ["azure/gpt-4.1"],
                "spans": [span.clone()],
            });
            body.extend_from_slice(serde_json::to_string(&row).unwrap().as_bytes());
            body.push(b'\n');
        }

        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(ExgenticDatasetLoader),
                Arc::new(ExgenticComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("target", RngRoot::new(Some(1)));
        compose
            .format_options
            .insert("max_conversations".into(), Value::from(2));
        compose
            .format_options
            .insert("harness".into(), Value::from("claude_code"));
        // `public_dataset_max_rows` derives the row cap from the same
        // `max_conversations` value.
        for source in [
            DatasetSource::Url("https://example.test/traces.jsonl".into()),
            DatasetSource::HuggingFace {
                dataset: "Exgentic/agent-llm-traces".into(),
                config: "default".into(),
                split: "train".into(),
                max_rows: Some(2),
                revision: Some(EXGENTIC_V1_REVISION.into()),
            },
        ] {
            let pinned = matches!(&source, DatasetSource::HuggingFace { .. });
            let fetcher = Arc::new(StaticFetcher(
                body.clone(),
                std::sync::Mutex::new(Vec::new()),
            ));
            let mut load = LoadConfig::new(source);
            load.max_rows = Some(2);
            load.fetcher = fetcher.clone();
            load.options
                .insert("harness".into(), Value::from("claude_code"));
            let dataset = registry
                .build_dataset(
                    Some("exgentic"),
                    &load,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .expect("the two matching rows are the oracle's two conversations");
            assert_eq!(dataset.conversations().len(), 2);
            if pinned {
                let requests = fetcher.1.lock().unwrap();
                assert!(requests.iter().any(|url| url.contains("/api/datasets/")));
                assert!(requests.iter().any(|url| {
                    url.contains(EXGENTIC_V1_REVISION) && url.ends_with("data/train.jsonl")
                }));
                assert!(!requests.iter().any(|url| url.contains("/rows?")));
            }
        }
    }

    #[tokio::test]
    async fn normalizes_tools_messages_headers_and_inter_turn_delay() {
        let source = DatasetSource::Inline(json!([{
            "harness":"claude_code","session_id":"s","models":["azure/gpt-4.1"],
            "spans":[
                {"type":"llm_call","start_time":"2026-01-01T00:00:00Z","end_time":"2026-01-01T00:00:01Z","attributes":{
                    "gen_ai.usage.input_tokens":10,"gen_ai.usage.output_tokens":3,
                    "gen_ai.input.messages":"[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"q\"}]}]",
                    "gen_ai.tool.definitions":"[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{}}]"
                }},
                {"type":"llm_call","start_time":"2026-01-01T00:00:02Z","end_time":"2026-01-01T00:00:03Z","attributes":{
                    "gen_ai.usage.input_tokens":12,"gen_ai.usage.output_tokens":4,
                    "gen_ai.input.messages":[{"role":"user","parts":[{"type":"tool_call_response","id":"1","result":{"ok":true}}]}]
                }}
            ]
        }]));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(ExgenticDatasetLoader),
                Arc::new(ExgenticComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("target", RngRoot::new(Some(1)));
        compose
            .format_options
            .insert("max_conversations".into(), Value::from(1));
        let dataset = registry
            .build_dataset(
                Some("exgentic"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let conversation = &dataset.conversations()[0];
        assert_eq!(conversation.turns.len(), 2);
        assert_eq!(conversation.turns[1].delay_ms, Some(1000.0));
        assert!(conversation.turns[0].tools.is_some());
        assert!(conversation.turns[0].extra_headers.is_some());
        assert_eq!(conversation.turns[0].input_tokens, Some(10));
    }

    #[test]
    fn rejects_output_lengths_that_cannot_be_represented_on_the_wire() {
        let output_tokens = u64::from(u32::MAX) + 1;
        let span = json!({
            "type":"llm_call",
            "start_time":"2026-01-01T00:00:00Z",
            "end_time":"2026-01-01T00:00:01Z",
            "attributes":{
                "gen_ai.usage.input_tokens":1,
                "gen_ai.usage.output_tokens":output_tokens,
                "gen_ai.input.messages":[{
                    "role":"user",
                    "parts":[{"type":"text","content":"q"}]
                }]
            }
        });
        let error = parse_span("session", 0, &span, &mut ToolWireCache::default()).unwrap_err();
        assert!(error.to_string().contains("output token count exceeds u32"));
    }

    /// A stored `null` attribute is absent, exactly as the oracle's
    /// `attributes.get(key) is None` guard reads it.
    ///
    /// The pinned v2 corpus carries `"gen_ai.request.max_tokens": null` on 921
    /// of its first shard's spans; rejecting those made the whole key
    /// unloadable. The oracle falls back to the observed output token count.
    #[test]
    fn null_max_tokens_is_absent_and_falls_back_to_output_tokens() {
        let span = json!({
            "type":"llm_call",
            "start_time":"2026-01-01T00:00:00Z",
            "end_time":"2026-01-01T00:00:01Z",
            "attributes":{
                "gen_ai.usage.input_tokens":7,
                "gen_ai.usage.output_tokens":42,
                "gen_ai.request.max_tokens":null,
                "gen_ai.request.temperature":null,
                "gen_ai.request.stop_sequences":null,
                "gen_ai.tool.definitions":null,
                "gen_ai.input.messages":[{
                    "role":"user",
                    "parts":[{"type":"text","content":"q"}]
                }]
            }
        });
        let parsed = parse_span("session", 0, &span, &mut ToolWireCache::default())
            .expect("a null attribute must read as absent")
            .expect("the span is replayable");
        assert_eq!(
            parsed.max_tokens, 42,
            "falls back to the output token count"
        );
        assert!(parsed.tools.is_none(), "a null tool column is absent");
        assert!(
            parsed.extra_body.is_none(),
            "null request settings are absent"
        );
    }

    /// An explicit `null` is still a *present* value for the required token
    /// counts: the oracle's `isinstance(..., int)` check rejects it, and so does
    /// native.
    #[test]
    fn null_token_counts_are_still_rejected() {
        let span = json!({
            "type":"llm_call",
            "start_time":"2026-01-01T00:00:00Z",
            "end_time":"2026-01-01T00:00:01Z",
            "attributes":{
                "gen_ai.usage.input_tokens":null,
                "gen_ai.usage.output_tokens":3,
                "gen_ai.input.messages":[{
                    "role":"user",
                    "parts":[{"type":"text","content":"q"}]
                }]
            }
        });
        let error = parse_span("session", 0, &span, &mut ToolWireCache::default()).unwrap_err();
        assert!(error.to_string().contains("non-integer"), "{error}");
    }

    /// Identical tool-definition payloads are normalized once and reused: the
    /// second call returns the same allocation, and its bytes equal the
    /// un-memoized normalization. This is the property the load path relies on
    /// when a session repeats one schema on every span.
    #[test]
    fn identical_tool_definitions_are_normalized_once() {
        let value = json!([{
            "type": "function",
            "name": "read_file",
            "description": "read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        }]);
        let expected =
            serde_json::to_vec(&normalize_tools(Some(&value)).unwrap().unwrap()).unwrap();

        let mut cache = ToolWireCache::default();
        let first = cache.wire(Some(&value)).unwrap().unwrap();
        let second = cache.wire(Some(&value)).unwrap().unwrap();
        assert_eq!(first.as_ref(), expected.as_slice());
        assert_eq!(second.as_ref(), expected.as_slice());
        assert!(
            std::ptr::eq(first.as_ptr(), second.as_ptr()),
            "a repeated payload must reuse the cached wire bytes"
        );
        assert_eq!(cache.entries.len(), 1, "one distinct payload, one entry");
    }

    /// An absent tool column normalizes to `None` without touching the cache,
    /// so a corpus without tool definitions pays nothing for the memo.
    #[test]
    fn absent_tool_definitions_stay_absent() {
        let mut cache = ToolWireCache::default();
        assert!(cache.wire(None).unwrap().is_none());
        assert!(cache.entries.is_empty(), "an absent column is not cached");
    }

    /// A distinct schema per session must not let the memo grow without bound:
    /// past the byte budget it stops retaining, and every payload is still
    /// normalized correctly.
    #[test]
    fn tool_wire_cache_stops_growing_past_its_byte_budget() {
        let mut cache = ToolWireCache {
            entries: HashMap::new(),
            retained_bytes: 0,
            max_bytes: 2_000,
        };
        let payloads: Vec<Value> = (0..16)
            .map(|index| {
                json!([{
                    "type": "function",
                    "name": format!("tool_{index}"),
                    "description": "x".repeat(600),
                    "parameters": {"type": "object"},
                }])
            })
            .collect();

        for payload in &payloads {
            let expected =
                serde_json::to_vec(&normalize_tools(Some(payload)).unwrap().unwrap()).unwrap();
            let wire = cache.wire(Some(payload)).unwrap().unwrap();
            assert_eq!(
                wire.as_ref(),
                expected.as_slice(),
                "a payload past the budget must still normalize correctly"
            );
        }

        assert!(
            cache.retained_bytes <= cache.max_bytes,
            "retained {} bytes exceeds the {} byte budget",
            cache.retained_bytes,
            cache.max_bytes
        );
        assert!(
            cache.entries.len() < payloads.len(),
            "the memo must stop growing past its budget"
        );
        assert_eq!(
            cache.retained_bytes,
            cache
                .entries
                .values()
                .map(tool_wire_entry_bytes)
                .sum::<usize>(),
            "the budget must count exactly the bytes it retains"
        );

        // A payload that was not retained is recomputed, not mis-answered.
        let last = payloads.last().unwrap();
        let expected = serde_json::to_vec(&normalize_tools(Some(last)).unwrap().unwrap()).unwrap();
        assert_eq!(
            cache.wire(Some(last)).unwrap().unwrap().as_ref(),
            expected.as_slice()
        );
    }

    /// The default budget must clear a real corpus, not just a toy one. The
    /// pinned corpora carry 4 and 10 distinct schemas at ~423 KiB each; a memo
    /// that dropped those would pay the full parse/rebuild/serialize per span,
    /// which is the entire cost the memo exists to remove.
    #[test]
    fn default_tool_wire_budget_covers_a_real_corpus() {
        // ~423 KiB of authored schema, the pinned corpus's mean per span.
        let description = "x".repeat(423_000);
        let payloads: Vec<Value> = (0..10)
            .map(|index| {
                json!([{
                    "type": "function",
                    "name": format!("tool_{index}"),
                    "description": description,
                    "parameters": {"type": "object"},
                }])
            })
            .collect();

        let mut cache = ToolWireCache::default();
        for payload in &payloads {
            cache.wire(Some(payload)).unwrap();
        }
        assert_eq!(
            cache.entries.len(),
            payloads.len(),
            "a 10-payload, ~4 MiB corpus must fit inside the default budget"
        );
        assert!(cache.retained_bytes <= MAX_TOOL_WIRE_CACHE_BYTES);

        // The repeated payload still hits, i.e. the real corpus keeps its win.
        let first = cache.wire(Some(&payloads[0])).unwrap().unwrap();
        let second = cache.wire(Some(&payloads[0])).unwrap().unwrap();
        assert!(std::ptr::eq(first.as_ptr(), second.as_ptr()));
    }

    /// The oracle discloses every skipped class at info level
    /// (`_convert_rows`). A silent skip is an unlabelled degraded condition:
    /// the replay is smaller than the corpus and the user must be able to tell
    /// by how much and why. Assert the structured fields, not just that a line
    /// was emitted.
    #[tokio::test]
    async fn discloses_every_skipped_span_class_at_info() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(discloses_every_skipped_span_class_at_info)
            ),
            &[],
        ) {
            return;
        }
        use std::collections::HashMap;
        use std::sync::Mutex;

        use tracing_subscriber::prelude::*;

        struct Captured(Arc<Mutex<HashMap<String, u64>>>);

        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Captured {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _: tracing_subscriber::layer::Context<'_, S>,
            ) {
                struct Fields<'a>(&'a Mutex<HashMap<String, u64>>);
                impl tracing::field::Visit for Fields<'_> {
                    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                        self.0
                            .lock()
                            .unwrap()
                            .insert(field.name().to_string(), value);
                    }
                    fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {
                    }
                }
                let mut fields = Fields(&self.0);
                event.record(&mut fields);
            }
        }

        // One span of each skipped class plus one replayable span. The skipped
        // classes need no timing or message payload: classification returns
        // before those are read, exactly as the oracle's `_parse_span` does.
        let corpus = json!([{
            "harness": "claude_code",
            "session_id": "s",
            "models": ["Kimi-K2.5"],
            "benchmark": "swebench",
            "spans": [
                {"type": "tool_call"},
                {"type": "llm_call", "status": {"code": 2}},
                {"type": "llm_call", "attributes": {
                    "gen_ai.usage.input_tokens": 0,
                    "gen_ai.usage.output_tokens": 3
                }},
                {
                    "type": "llm_call",
                    "start_time": "2026-01-01T00:00:00Z",
                    "end_time": "2026-01-01T00:00:01Z",
                    "attributes": {
                        "gen_ai.usage.input_tokens": 10,
                        "gen_ai.usage.output_tokens": 3,
                        "gen_ai.input.messages": "[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"q\"}]}]"
                    }
                }
            ]
        }]);

        let captured = Arc::new(Mutex::new(HashMap::new()));
        let subscriber = tracing::Dispatch::new(
            tracing_subscriber::registry().with(Captured(Arc::clone(&captured))),
        );

        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(ExgenticV2DatasetLoader),
                Arc::new(ExgenticComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("target", RngRoot::new(Some(1)));
        compose
            .format_options
            .insert("max_conversations".into(), Value::from(4));
        let load = LoadConfig::new(DatasetSource::Inline(corpus));

        let _guard = tracing::dispatcher::set_default(&subscriber);
        // This test owns the fresh process's tracing interest cache; parallel
        // tests must not invalidate it while the structured event is captured.
        tracing::callsite::rebuild_interest_cache();
        let dataset = registry
            .build_dataset(
                Some("exgentic_v2"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 1);

        let fields = captured.lock().unwrap();
        assert_eq!(fields.get("sessions"), Some(&1), "{fields:?}");
        assert_eq!(fields.get("requests"), Some(&1), "{fields:?}");
        assert_eq!(fields.get("skipped_non_llm"), Some(&1), "{fields:?}");
        assert_eq!(fields.get("skipped_failed"), Some(&1), "{fields:?}");
        assert_eq!(fields.get("skipped_zero_token"), Some(&1), "{fields:?}");
        assert_eq!(fields.get("overlapping_calls"), Some(&0), "{fields:?}");
    }

    /// A one-row, one-span inline corpus that replays unchanged under the v2
    /// loader's load-time filtering.
    fn replayable_corpus() -> Value {
        json!([{
            "harness": "claude_code",
            "session_id": "s",
            "models": ["Kimi-K2.5"],
            "benchmark": "swebench",
            "spans": [{
                "type": "llm_call",
                "start_time": "2026-01-01T00:00:00Z",
                "end_time": "2026-01-01T00:00:01Z",
                "attributes": {
                    "gen_ai.usage.input_tokens": 10,
                    "gen_ai.usage.output_tokens": 3,
                    "gen_ai.input.messages": "[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"q\"}]}]"
                }
            }]
        }])
    }

    /// Build `format` with `options` as both the loader and composer option
    /// bag (the runtime copies one authored map onto both).
    async fn build(
        format: &str,
        loader: Arc<dyn DatasetLoader>,
        options: Map<String, Value>,
    ) -> std::result::Result<Dataset, String> {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader,
                Arc::new(ExgenticComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("target", RngRoot::new(Some(1)));
        compose
            .format_options
            .insert("max_conversations".into(), Value::from(4));
        for (key, value) in &options {
            compose.format_options.insert(key.clone(), value.clone());
        }
        let mut load = LoadConfig::new(DatasetSource::Inline(replayable_corpus()));
        load.options = options;
        registry
            .build_dataset(Some(format), &load, &compose, &TiktokenTokenizer::builtin())
            .await
            .map_err(|error| error.to_string())
    }

    #[tokio::test]
    async fn unknown_filter_key_is_refused_with_the_accepted_keys_named() {
        // The check is shared by both loaders: v1 filters in the composer and
        // v2 filters at load, but both enter through `load_exgentic`.
        for (format, loader) in [
            (
                "exgentic",
                Arc::new(ExgenticDatasetLoader) as Arc<dyn DatasetLoader>,
            ),
            (
                "exgentic_v2",
                Arc::new(ExgenticV2DatasetLoader) as Arc<dyn DatasetLoader>,
            ),
        ] {
            let options = Map::from_iter([
                ("harness".into(), Value::from("claude_code")),
                ("bogus_key".into(), Value::from("x")),
            ]);
            let error = build(format, loader, options).await.unwrap_err();
            assert!(
                error.contains("unknown filter key \"bogus_key\""),
                "{format}: {error}"
            );
            assert!(
                error.contains(
                    "supported filter keys: harness, source_model, benchmark \
                     (replay options fixed_schedule, max_conversations are also accepted)"
                ),
                "{format}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn every_supported_filter_key_and_replay_option_still_parses() {
        // harness/source_model/benchmark are the oracle's filter keys;
        // fixed_schedule is the loader's replay option; max_conversations is
        // the runtime's public-dataset entry bound. Each must still load.
        for (key, value) in [
            ("harness", Value::from("claude_code")),
            ("source_model", Value::from("Kimi-K2.5")),
            ("benchmark", Value::from("swebench")),
            ("fixed_schedule", Value::from(true)),
            ("max_conversations", Value::from(4)),
        ] {
            let options = Map::from_iter([(key.into(), value)]);
            assert!(
                build("exgentic_v2", Arc::new(ExgenticV2DatasetLoader), options)
                    .await
                    .is_ok(),
                "filter key {key:?} must still parse"
            );
        }
    }

    #[tokio::test]
    async fn every_accepted_option_key_is_consumed_not_merely_parsed() {
        // The parse test above proves only that each accepted key *parses*.
        // The drift between the allow-list and the read sites is asymmetric: a
        // missing allow-list entry fails loudly, but an accepted entry with no
        // consumer silently reintroduces the unknown-key bug and the
        // parse test still passes. Probe each accepted key for a real consumer
        // here, and tie the probes back to the allow-list so a new entry with
        // no reader cannot slip through unnoticed.
        let mut probed: Vec<&str> = Vec::new();

        // Filter keys must actually filter. A value matching no row leaves the
        // composer with nothing to replay, so the build fails with the
        // all-filtered error — proving the key selected. Were the key silently
        // ignored, the one-row corpus would build successfully.
        for key in [HARNESS_KEY, SOURCE_MODEL_KEY, BENCHMARK_KEY] {
            let options = Map::from_iter([(key.into(), Value::from("no_such_value"))]);
            let error = build("exgentic_v2", Arc::new(ExgenticV2DatasetLoader), options)
                .await
                .expect_err("a filter matching no row must leave nothing to replay");
            assert!(
                error.contains("no replayable Exgentic spans matched the selected filters"),
                "filter key {key:?} was accepted but did not filter: {error}"
            );
            probed.push(key);
        }

        // `fixed_schedule` must land on the row the loader emits.
        let mut load = LoadConfig::new(DatasetSource::Inline(replayable_corpus()));
        load.options = Map::from_iter([(FIXED_SCHEDULE_KEY.into(), Value::from(true))]);
        let rows = load_exgentic(&load, true)
            .await
            .expect("fixed_schedule must parse");
        assert!(
            !rows.is_empty()
                && rows.iter().all(|row| {
                    row.value
                        .get("__aiperf_fixed_schedule")
                        .and_then(Value::as_bool)
                        == Some(true)
                }),
            "fixed_schedule was accepted but not stamped onto the rows"
        );
        probed.push(FIXED_SCHEDULE_KEY);

        // `max_conversations` is consumed by the composer through
        // `format_options` (the runtime copies the authored map onto both
        // bags), so its probe is the composer's own bound: withhold it and the
        // composer must refuse, proving it reads the key.
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(ExgenticV2DatasetLoader),
                Arc::new(ExgenticComposer),
            ))
            .unwrap();
        let mut load = LoadConfig::new(DatasetSource::Inline(replayable_corpus()));
        load.options = Map::from_iter([(MAX_CONVERSATIONS_KEY.into(), Value::from(4))]);
        let error = registry
            .build_dataset(
                Some("exgentic_v2"),
                &load,
                &ComposeConfig::new("target", RngRoot::new(Some(1))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .map_err(|error| error.to_string())
            .expect_err("withholding max_conversations must refuse");
        assert!(
            error.contains("requires positive max_conversations"),
            "max_conversations was accepted but the composer did not consume it: {error}"
        );
        probed.push(MAX_CONVERSATIONS_KEY);

        let mut accepted: Vec<&str> = SUPPORTED_FILTER_KEYS
            .iter()
            .chain(REPLAY_OPTION_KEYS)
            .copied()
            .collect();
        accepted.sort_unstable();
        probed.sort_unstable();
        assert_eq!(
            accepted, probed,
            "every accepted option key needs a consumer probe; add one for a new entry"
        );
    }

    /// A dropped source row can leave the loaded corpus below the requested
    /// cap. The shortfall is reported.
    ///
    /// v1's composer receives the whole source and owns the bound, so the report
    /// names source exhaustion rather than recommending a larger
    /// `--num-conversations` cap. Raising the cap cannot supply absent rows.
    /// The diagnostic does not refill a dropped row's slot.
    #[test]
    fn reports_a_corpus_shorter_than_the_requested_cap() {
        // The first row has only a non-LLM span, so `parsed` is empty and the
        // row is dropped; the second row replays. A cap of 2 cannot be met.
        let corpus = json!([
            {
                "harness": "claude_code",
                "session_id": "dropped",
                "models": ["Kimi-K2.5"],
                "benchmark": "swebench",
                "spans": [{"type": "tool_call"}]
            },
            {
                "harness": "claude_code",
                "session_id": "kept",
                "models": ["Kimi-K2.5"],
                "benchmark": "swebench",
                "spans": [{
                    "type": "llm_call",
                    "start_time": "2026-01-01T00:00:00Z",
                    "end_time": "2026-01-01T00:00:01Z",
                    "attributes": {
                        "gen_ai.usage.input_tokens": 10,
                        "gen_ai.usage.output_tokens": 3,
                        "gen_ai.input.messages": "[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"q\"}]}]"
                    }
                }]
            }
        ]);

        let (dataset, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("current-thread runtime")
                .block_on(async {
                    let mut registry = LoaderRegistry::new();
                    registry
                        .register(DatasetFormatRegistration::new(
                            Arc::new(ExgenticDatasetLoader),
                            Arc::new(ExgenticComposer),
                        ))
                        .unwrap();
                    let mut compose = ComposeConfig::new("target", RngRoot::new(Some(1)));
                    compose.dataset_format = Some("exgentic".into());
                    compose
                        .format_options
                        .insert(MAX_CONVERSATIONS_KEY.into(), Value::from(2));
                    registry
                        .build_dataset(
                            Some("exgentic"),
                            &LoadConfig::new(DatasetSource::Inline(corpus)),
                            &compose,
                            &TiktokenTokenizer::builtin(),
                        )
                        .await
                        .expect("exgentic build")
                })
        });

        assert_eq!(
            dataset.conversations().len(),
            1,
            "the dropped row's slot is not refilled from the row past the cap"
        );
        assert!(
            logs.contains("fewer sessions than the requested max_conversations"),
            "the shortfall must be reported in the unit the cap bounds (sessions), got: {logs}"
        );
        assert!(
            logs.contains("exgentic"),
            "the report must name the format, got: {logs}"
        );
        assert!(
            logs.contains("requested=2") && logs.contains("skipped=1"),
            "the report must name the requested cap and the dropped row count, got: {logs}"
        );
        assert!(
            logs.contains("raising the requested count cannot add any"),
            "a whole-source shortfall must say the source ran out, got: {logs}"
        );
        assert!(
            !logs.contains("Raise --num-conversations"),
            "v1's composer is handed the whole source, so raising the cap cannot add \
             rows and must not be recommended, got: {logs}"
        );
    }

    /// A corpus that meets its cap must not warn, even when a row was dropped.
    #[test]
    fn stays_quiet_when_the_cap_is_met() {
        let corpus = json!([
            {
                "harness": "claude_code",
                "session_id": "dropped",
                "models": ["Kimi-K2.5"],
                "benchmark": "swebench",
                "spans": [{"type": "tool_call"}]
            },
            {
                "harness": "claude_code",
                "session_id": "kept",
                "models": ["Kimi-K2.5"],
                "benchmark": "swebench",
                "spans": [{
                    "type": "llm_call",
                    "start_time": "2026-01-01T00:00:00Z",
                    "end_time": "2026-01-01T00:00:01Z",
                    "attributes": {
                        "gen_ai.usage.input_tokens": 10,
                        "gen_ai.usage.output_tokens": 3,
                        "gen_ai.input.messages": "[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"q\"}]}]"
                    }
                }]
            }
        ]);

        let (dataset, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("current-thread runtime")
                .block_on(async {
                    let mut registry = LoaderRegistry::new();
                    registry
                        .register(DatasetFormatRegistration::new(
                            Arc::new(ExgenticDatasetLoader),
                            Arc::new(ExgenticComposer),
                        ))
                        .unwrap();
                    let mut compose = ComposeConfig::new("target", RngRoot::new(Some(1)));
                    compose.dataset_format = Some("exgentic".into());
                    compose
                        .format_options
                        .insert(MAX_CONVERSATIONS_KEY.into(), Value::from(1));
                    registry
                        .build_dataset(
                            Some("exgentic"),
                            &LoadConfig::new(DatasetSource::Inline(corpus)),
                            &compose,
                            &TiktokenTokenizer::builtin(),
                        )
                        .await
                        .expect("exgentic build")
                })
        });

        assert_eq!(dataset.conversations().len(), 1);
        assert!(
            !logs.contains("fewer sessions than the requested max_conversations"),
            "a met cap is not a shortfall even with a dropped row, got: {logs}"
        );
    }
}
