// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public benchmark dataset format implementations.

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::{load_public_rows_capped, load_public_rows_capped_typed};
use crate::dataset::loader::file::read_plain_file;
use crate::dataset::loader::{
    DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, MtBenchRow, RawRow, RowOrigin,
    SpecBenchRow, SpeedBenchRow, TypedRowDecoder, TypedRowPayload, is_speed_bench_row,
    trim_jsonl_line, universal_jsonl_lines,
};
use crate::dataset::loaders::compose::{
    ComposeConfig, Composer, SessionIdGenerator, count_texts_in_order,
    warn_on_short_conversation_cap,
};
use crate::dataset::model::{ContentGroup, Conversation, Turn};
use crate::dataset::public_formats::speed_bench::{
    HLE_ACCESS_URL, SPEED_BENCH_DOCS_URL, has_placeholder_message, has_placeholder_message_typed,
    source_label, suggested_public_dataset,
};
use crate::dataset::public_formats::support::{
    AuthoredMedia, RAW_VALUE_KEY, ValidatedIgnored, bool_option, compose_media_turn,
    compose_prompt_lists, generic_row, load_string_option, media_from_value, require_object,
    required_string, source_yields_authored_rows, string_option, uses_jsonl_framing,
    with_public_download_context,
};

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::report::oracle_log::dataset::{
    MtBenchAllRowsSkipped, MtBenchRowsConverted, PromptListDecodedPrefix, SpecBenchRowsConverted,
};
use aiperf_core::segment_store::{LayeredSegmentBuilder, MediaKind};
use async_trait::async_trait;
use bytes::Bytes;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::Value;
use smallvec::smallvec;
use std::borrow::Cow;
use std::path::Path;

/// MT-Bench prompt-list loader.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MtBenchDatasetLoader;
/// MT-Bench multi-turn composer.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MtBenchComposer;
/// MMVU video-question loader.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MmvuDatasetLoader;
/// MMVU video-question composer.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MmvuComposer;
/// Spec-Bench JSONL loader.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SpecBenchDatasetLoader;
/// Spec-Bench composer.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SpecBenchComposer;
/// SPEED-Bench public/inline or filename-gated split loader.
#[derive(Debug, Clone, Copy)]
pub(super) struct SpeedBenchDatasetLoader {
    name: &'static str,
    split_filename: Option<&'static str>,
}

impl SpeedBenchDatasetLoader {
    pub(super) const PUBLIC: Self = Self {
        name: "speed_bench",
        split_filename: None,
    };
}
/// SPEED-Bench composer.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SpeedBenchComposer;

#[async_trait]
impl DatasetLoader for MtBenchDatasetLoader {
    fn name(&self) -> &str {
        "mt_bench"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .is_some_and(|value| value.get("prompt").is_some_and(Value::is_array))
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        // A local JSONL split is the corpus this format is actually run on, and
        // the framework's generic row reader decodes every line into a full
        // `serde_json::Value` tree before the composer reads one column out of
        // it. Read that framing here instead and keep only that column. Every
        // other source (whole-document JSON, Parquet, CSV, URL, Hugging Face)
        // keeps the generic path, whose `value` the composer falls back to.
        match &config.source {
            DatasetSource::Path(path) if uses_jsonl_framing(path) => load_mt_bench_jsonl(path),
            _ => load_public_rows_capped(config).await,
        }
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
            implementation: "MtBenchDatasetLoader",
        },
        id: "mt_bench",
        registration_order: 10,
        register: |registry| registry.register_declared(
            "mt_bench",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(MtBenchDatasetLoader),
                ::std::sync::Arc::new(MtBenchComposer)
            )
        ),
    }
);

/// Read one local `mt_bench` JSONL corpus into typed rows.
///
/// Framing, blank-line handling, and the per-row error text match
/// [`crate::dataset::loader::rows_from_owned_bytes`]; the difference is that a
/// row decodes straight into [`MtBenchRow`] instead of into a
/// `serde_json::Value` tree the composer would read the `prompt` column out of
/// and then drop. Prompt text is retained as zero-copy slices of the one corpus
/// buffer, so a conforming row costs no string allocation and no copy.
///
/// A row the typed shape cannot represent — no `prompt` member, or a `prompt`
/// that is not an array of strings — is decoded generically instead, which is
/// where the composer's missing-column diagnostic and the oracle's non-string
/// element rendering live.
fn load_mt_bench_jsonl(path: &Path) -> Result<Vec<RawRow>> {
    let bytes = Bytes::from(read_plain_file(path)?);
    let shared_path: std::sync::Arc<Path> = std::sync::Arc::from(path);
    let mut rows = Vec::new();
    for (line_index, line) in universal_jsonl_lines(&bytes).enumerate() {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let origin = RowOrigin::FileLine {
            path: std::sync::Arc::clone(&shared_path),
            line: line_index + 1,
        };
        rows.push(match decode_mt_bench_row(&bytes, line) {
            Some(row) => RawRow {
                source_scope: None,
                value: Value::Null,
                wire: None,
                session_id: None,
                group_key: None,
                typed: Some(TypedRowPayload::MtBench(Box::new(row))),
                origin,
            },
            None => generic_row(line, origin)?,
        });
    }
    Ok(rows)
}

/// The authored `prompt` column of one `mt_bench` row, borrowed from the line.
///
/// `&str` rather than `Vec<Cow<'a, str>>`: a nested `Cow` deserializes to
/// `Owned`, which is the copy this decode exists to avoid, and a JSON string
/// carrying escapes cannot be borrowed at all — such a row fails this decode
/// and stays on the generic `Value` path, which renders it exactly as before.
///
/// The `Deserialize` impl is hand-written rather than derived for three reasons
/// that are correctness, not micro-optimization:
///
/// * **Only a JSON object is admitted.** A derived struct decoder also accepts
///   a positional sequence, so `[["alpha"]]` would decode into a typed prompt
///   row and bypass the loader's "dataset row must be an object" refusal.
/// * **Discarded members are validated.** A derived decoder skips unknown
///   members with `IgnoredAny`, which accepts values the `Value` reader rejects
///   — an out-of-range number, a lone surrogate, invalid UTF-8, past the
///   recursion limit. [`ValidatedSkip`] applies the `Value` reader's own
///   acceptance, so a corpus the generic path rejects is still rejected here.
/// * **The raw-value sentinel is deferred.** `Value` reparses a map whose first
///   key is [`RAW_VALUE_KEY`], so the row's shape is the reparsed document's.
///   The visitor declines such a row instead of reading the sentinel as an
///   ordinary key, and the generic path decides it.
///
/// [`RAW_VALUE_KEY`]: crate::dataset::loader::RAW_VALUE_KEY
struct MtBenchRaw<'a> {
    prompt: Vec<&'a str>,
}

impl<'de: 'a, 'a> Deserialize<'de> for MtBenchRaw<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_map(MtBenchRawVisitor(std::marker::PhantomData))
    }
}

struct MtBenchRawVisitor<'a>(std::marker::PhantomData<&'a ()>);

impl<'de: 'a, 'a> serde::de::Visitor<'de> for MtBenchRawVisitor<'a> {
    type Value = MtBenchRaw<'a>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object with an optional `prompt` array of strings")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut prompt: Option<Vec<&'a str>> = None;
        let mut first = true;
        // Keys are few and short; `String` keeps an escaped key from forcing
        // the whole row onto the generic path.
        while let Some(key) = map.next_key::<String>()? {
            if first {
                first = false;
                // `serde_json`'s `raw_value` feature makes `Value` reparse a
                // map whose first key is the raw-value sentinel, so the row's
                // shape is the reparsed document's, not this map's. This
                // decoder cannot reproduce that without a `Value` tree, so it
                // declines the row and leaves it on the generic path, which is
                // what decides the accepted set.
                if key == crate::dataset::loader::RAW_VALUE_KEY {
                    return Err(<A::Error as serde::de::Error>::custom(
                        "a row whose first key is the raw-value sentinel",
                    ));
                }
            }
            if key == "prompt" {
                prompt = Some(map.next_value()?);
            } else {
                map.next_value::<crate::dataset::loader::ValidatedSkip>()?;
            }
        }
        Ok(MtBenchRaw {
            prompt: prompt.unwrap_or_default(),
        })
    }
}

/// Decode one authored line into the `prompt` column the composer reads.
///
/// Returns `None` — leaving the row on the generic `Value` path — when the line
/// is not a JSON object, has no `prompt` member, carries a `prompt` element that
/// is not a string or cannot be borrowed unescaped, or carries an empty array.
fn decode_mt_bench_row(bytes: &Bytes, line: &[u8]) -> Option<MtBenchRow> {
    let raw: MtBenchRaw<'_> = serde_json::from_slice(line).ok()?;
    if raw.prompt.is_empty() {
        return None;
    }
    let prompts = raw
        .prompt
        .into_iter()
        .map(|turn| bytes.slice_ref(turn.as_bytes()))
        .collect();
    Some(MtBenchRow { prompts })
}

#[async_trait]
impl DatasetLoader for MmvuDatasetLoader {
    fn name(&self) -> &str {
        "mmvu"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .is_some_and(|value| value.get("question").is_some() && value.get("choices").is_some())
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
            implementation: "MmvuDatasetLoader",
        },
        id: "mmvu",
        registration_order: 11,
        register: |registry| registry.register_declared(
            "mmvu",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(MmvuDatasetLoader),
                ::std::sync::Arc::new(MmvuComposer)
            )
        ),
    }
);

/// The local path whose load takes the typed `spec_bench` decode, or `None`
/// when this source keeps the generic row reader.
///
/// This is the single owner of the fast-path gate: [`SpecBenchDatasetLoader`]
/// branches on it, and the production-path reachability guard
/// (`crate::dataset::public_formats::production_path_tests`) asks the same question of every
/// `--public-dataset` key. Keeping one predicate is what makes "the
/// optimization never runs for a catalog key" a visible test failure instead
/// of a silent no-op.
pub(crate) fn spec_bench_typed_jsonl_path(source: &DatasetSource) -> Option<&std::path::Path> {
    match source {
        DatasetSource::Path(path) if uses_jsonl_framing(path) => Some(path),
        _ => None,
    }
}

/// Whether this configuration takes the typed `spec_bench` decode at all.
///
/// The local JSONL route reads the file in place; every other source that
/// yields authored per-row JSON (a URL body, a Hugging Face `/rows` page, a
/// revision artifact, an in-memory body) is decoded by the shared public
/// reader with [`spec_bench_decoder`]. Parquet and CSV expose no authored row
/// line and keep the generic path.
///
/// Single owner of the fast-path gate: [`SpecBenchDatasetLoader`] branches on
/// it, and the production-path reachability guard
/// (`crate::dataset::public_formats::production_path_tests`) asks the same question of every
/// `--public-dataset` key.
pub(crate) fn spec_bench_takes_typed_decode(config: &LoadConfig) -> bool {
    source_yields_authored_rows(&config.source)
}

#[async_trait]
impl DatasetLoader for SpecBenchDatasetLoader {
    fn full_pass_by_default(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "spec_bench"
    }
    fn can_load(&self, _probe: &DatasetProbe) -> bool {
        // Public-only format: generic file rows must not select this loader.
        false
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        // The composer reads one column, and the framework's generic row
        // reader decodes every row into a full `serde_json::Value` tree before
        // the composer reads that column out of it. Decode only the column
        // instead. The catalog resolves `spec_bench` to a URL, so the typed
        // decoder is offered on every source that yields authored per-row JSON.
        //
        // A line-delimited URL keeps its own per-line reader, which skips the
        // shared reader's framing entirely and carries the
        // `AIPERF_SPEC_BENCH_URL_TYPED` A/B toggle. Every other authored-row
        // source — a whole-document URL, a Hugging Face `/rows` page, a
        // revision artifact, an in-memory body — goes through the shared
        // public reader with [`spec_bench_decoder`]. Every shared-reader branch
        // is capped at `LoadConfig::max_rows` so the tail is never decoded.
        with_public_download_context(config, "SpecBench", async {
            match spec_bench_typed_jsonl_path(&config.source) {
                Some(path) => load_spec_bench_jsonl(path),
                None => match &config.source {
                    DatasetSource::Url(url) if url_takes_typed_decode(url) => {
                        config.refuse_cache_only_url()?;
                        let bytes = config
                            .fetcher
                            .fetch(url, url, config.bearer_token.as_deref())
                            .await?;
                        load_spec_bench_remote_bytes(bytes, config.max_rows)
                    }
                    _ if spec_bench_takes_typed_decode(config) => {
                        load_public_rows_capped_typed(config, spec_bench_decoder()).await
                    }
                    _ => load_public_rows_capped(config).await,
                },
            }
        })
        .await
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
            implementation: "SpecBenchDatasetLoader",
        },
        id: "spec_bench",
        registration_order: 12,
        register: |registry| registry.register_declared(
            "spec_bench",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpecBenchDatasetLoader),
                ::std::sync::Arc::new(SpecBenchComposer)
            )
        ),
    }
);

/// Read one local spec_bench JSONL corpus into typed rows.
///
/// Framing, blank-line handling, and the per-row error text match
/// [`crate::dataset::loader::rows_from_owned_bytes`]; the difference is that a
/// row decodes straight into [`SpecBenchRow`] instead of into a
/// `serde_json::Value` tree the composer would read the `turns` column out of
/// and then drop. Turn text is retained as zero-copy slices of the one corpus
/// buffer, so a conforming row costs no string allocation and no copy.
///
/// A row the typed shape cannot represent — a `turns` member that is not an
/// array of strings, or a line that is not JSON — is decoded generically
/// instead, which is where the oracle's non-string element rendering lives.
fn load_spec_bench_jsonl(path: &Path) -> Result<Vec<RawRow>> {
    let bytes = Bytes::from(read_plain_file(path)?);
    let mut rows = Vec::new();
    // One shared path for the whole file: a per-row `Arc::from` would allocate
    // a fresh `Arc` for every row.
    let shared_path: std::sync::Arc<Path> = std::sync::Arc::from(path);
    for (line_index, line) in universal_jsonl_lines(&bytes).enumerate() {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let origin = RowOrigin::FileLine {
            path: std::sync::Arc::clone(&shared_path),
            line: line_index + 1,
        };
        rows.push(match decode_spec_bench_row(&bytes, line) {
            Some(row) => RawRow {
                source_scope: None,
                value: Value::Null,
                wire: None,
                session_id: None,
                group_key: None,
                typed: Some(TypedRowPayload::SpecBench(Box::new(row))),
                origin,
            },
            None => generic_row(line, origin)?,
        });
    }
    Ok(rows)
}

/// The authored `turns` column of one spec_bench row, borrowed from the line.
///
/// `Cow` rather than `&str`: a JSON string carrying escapes cannot be borrowed,
/// and rejecting those rows would send every escaped prompt back to the `Value`
/// path.
///
/// The decode is manual rather than derived so every column the composer drops
/// is validated through [`ValidatedIgnored`]. A derived decode routes unknown
/// members through `serde::de::IgnoredAny`, which applies neither `Value`'s
/// number-range and recursion limits nor its first-key raw-value handling, so a
/// row the generic reader rejected would load through this channel.
struct SpecBenchRaw<'a> {
    turns: Vec<Cow<'a, str>>,
}

impl<'de> Deserialize<'de> for SpecBenchRaw<'de> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_map(SpecBenchRawVisitor)
    }
}

struct SpecBenchRawVisitor;

impl<'de> serde::de::Visitor<'de> for SpecBenchRawVisitor {
    type Value = SpecBenchRaw<'de>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a spec_bench row object")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut members: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut turns: Option<Vec<Cow<'de, str>>> = None;
        let mut is_first = true;
        while let Some(key) = members.next_key::<SpecBenchKey>()? {
            if is_first && key == SpecBenchKey::RawValue {
                // `Value` replaces the whole row with the embedded document this
                // first key carries, so the typed shape cannot represent it.
                // Leave the row to the generic reader, which performs exactly
                // that decode.
                return Err(serde::de::Error::custom(
                    "spec_bench row uses the raw-value sentinel",
                ));
            }
            is_first = false;
            match key {
                SpecBenchKey::Turns => {
                    if turns.is_some() {
                        return Err(serde::de::Error::duplicate_field("turns"));
                    }
                    turns = Some(members.next_value()?);
                }
                SpecBenchKey::RawValue | SpecBenchKey::Other => {
                    members.next_value::<ValidatedIgnored>()?;
                }
            }
        }
        Ok(SpecBenchRaw {
            turns: turns.unwrap_or_default(),
        })
    }
}

/// The authored members of one spec_bench row the typed decoder recognizes.
#[derive(PartialEq)]
enum SpecBenchKey {
    Turns,
    RawValue,
    Other,
}

impl<'de> Deserialize<'de> for SpecBenchKey {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct KeyVisitor;
        impl<'de> serde::de::Visitor<'de> for KeyVisitor {
            type Value = SpecBenchKey;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a spec_bench row key")
            }

            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<SpecBenchKey, E> {
                Ok(match value {
                    "turns" => SpecBenchKey::Turns,
                    RAW_VALUE_KEY => SpecBenchKey::RawValue,
                    _ => SpecBenchKey::Other,
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

/// Decode one authored line into the `turns` column the composer reads.
///
/// Returns `None` — leaving the row on the generic `Value` path — when the line
/// is not a JSON object or a `turns` element is not a string. An absent or
/// non-array `turns` member yields no turns, matching the composer's
/// `value.get("turns").and_then(Value::as_array)` on the generic path.
fn decode_spec_bench_row(bytes: &Bytes, line: &[u8]) -> Option<SpecBenchRow> {
    let raw: SpecBenchRaw<'_> = serde_json::from_slice(line).ok()?;
    let turns = raw
        .turns
        .into_iter()
        .map(|turn| match turn {
            Cow::Borrowed(text) => bytes.slice_ref(text.as_bytes()),
            Cow::Owned(text) => Bytes::from(text.into_bytes()),
        })
        .collect();
    Some(SpecBenchRow { turns })
}

/// The per-row typed decoder a source-agnostic reader applies for spec_bench.
///
/// The reader hands over one row's authored bytes at a time and keeps its own
/// source buffer, so the turn texts are copied out instead of sliced from it.
/// The generic path allocates a `String` per turn as well; what this avoids is
/// the per-row `serde_json::Value` map and every column the composer drops.
fn spec_bench_decoder() -> TypedRowDecoder {
    std::sync::Arc::new(|_row_index: usize, line: &[u8]| {
        let raw: SpecBenchRaw<'_> = serde_json::from_slice(line).ok()?;
        let turns = raw
            .turns
            .into_iter()
            .map(|turn| Bytes::copy_from_slice(turn.as_bytes()))
            .collect();
        Some(TypedRowPayload::SpecBench(Box::new(SpecBenchRow { turns })))
    })
}

/// The local path whose load takes the typed `speed_bench` decode, or `None`
/// when this source keeps the generic row reader.
///
/// Single owner of the gate, shared with the production-path reachability
/// guard (`crate::dataset::public_formats::production_path_tests`) so a source that can never satisfy it
/// is a test failure rather than a silent no-op.
///
/// This is only one of the two routes into the typed channel. A
/// `--public-dataset` key never takes it: its source is a Hugging Face
/// repository, and the pinned resolver intercepts it first. The resolver's
/// cache reader decodes through the same
/// [`crate::dataset::loader::speed_bench_rows_from_path`], so the catalog route
/// reaches the typed decode there instead — see
/// [`crate::dataset::public_formats::speed_bench::resolve::routes_to_pinned_speed_bench`]. A caller
/// asking "does this source get the typed decode?" must consider both.
pub(crate) fn speed_bench_typed_jsonl_path(source: &DatasetSource) -> Option<&std::path::Path> {
    match source {
        DatasetSource::Path(path) if uses_jsonl_framing(path) => Some(path),
        _ => None,
    }
}

/// Classify both decode channels using the complete SPEED-Bench row shape.
/// `None` is malformed, not merely a category mismatch.
fn speed_bench_row_category(row: &RawRow) -> Option<&str> {
    match &row.typed {
        // The typed decoder enforces the same shape as is_speed_bench_row.
        Some(TypedRowPayload::SpeedBench(typed)) => {
            std::str::from_utf8(typed.category.as_ref()).ok()
        }
        _ if is_speed_bench_row(&row.value) => row.value["category"].as_str(),
        _ => None,
    }
}

/// Scope valid rows before the registry spends the output cap.
///
/// Malformed rows in the original input prefix retain their composer error;
/// malformed rows beyond that prefix must not break an otherwise successful
/// bounded request. Uncapped loads retain every malformed row. With no valid
/// match, retain the original rows for the existing capped no-match diagnostic.
fn scope_rows_to_requested_category(
    rows: Vec<RawRow>,
    category: Option<&str>,
    max_rows: Option<usize>,
) -> Vec<RawRow> {
    let Some(category) = category else {
        return rows;
    };
    if !rows.iter().any(|row| {
        crate::dataset::public_formats::speed_bench::matches_category(
            Some(category),
            speed_bench_row_category(row).map(str::as_bytes),
        )
    }) {
        return rows;
    }
    rows.into_iter()
        .enumerate()
        .filter_map(|(index, row)| {
            let row_category = speed_bench_row_category(&row);
            let keep = crate::dataset::public_formats::speed_bench::matches_category(
                Some(category),
                row_category.map(str::as_bytes),
            ) || (row_category.is_none() && max_rows.is_none_or(|cap| index < cap));
            keep.then_some(row)
        })
        .collect()
}

/// Whether a URL-served corpus should take the typed JSONL decode.
///
/// The catalog key resolves to a whole-document `.jsonl` fetch. The generic
/// public reader decodes every line into a full `Value` tree only for the
/// composer to read the `turns` column out of it; the typed decode reads that
/// column directly.
///
/// Only explicitly line-delimited URLs take this arm. A `.json` or
/// extension-less URL keeps the generic reader, which also splits
/// whole-document JSON arrays and `{"data": [...]}` wrappers into rows — a
/// shape the per-line decode does not represent.
///
/// `AIPERF_SPEC_BENCH_URL_TYPED=0` disables the arm so one binary can be run
/// both ways for a same-binary A/B.
fn url_takes_typed_decode(url: &str) -> bool {
    url_typed_arm_enabled() && url_shape_takes_typed_decode(url)
}

/// The URL-shape half of [`url_takes_typed_decode`], split out so it can be
/// tested without the process-global toggle.
fn url_shape_takes_typed_decode(url: &str) -> bool {
    let path = url
        .split(['?', '#'])
        .next()
        .unwrap_or(url)
        .to_ascii_lowercase();
    path.ends_with(".jsonl") || path.ends_with(".ndjson")
}

/// Reads the measurement toggle once per process, so the arm selection costs
/// nothing per load and both arms carry the same per-load overhead.
///
/// The arm is on unless `AIPERF_SPEC_BENCH_URL_TYPED=0`, matching the
/// documented contract above: an unset variable must leave the shipped route
/// on the typed decode, or the optimization would never execute in production.
fn url_typed_arm_enabled() -> bool {
    const URL_TYPED_ENV: &str = "AIPERF_SPEC_BENCH_URL_TYPED";
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let value = aiperf_core::env::read_raw(URL_TYPED_ENV).ok().flatten();
        url_typed_toggle_enabled(value.as_deref())
    })
}

/// The toggle half of [`url_typed_arm_enabled`], split out so the default can
/// be asserted without the process-global `OnceLock`.
fn url_typed_toggle_enabled(value: Option<&str>) -> bool {
    value != Some("0")
}

/// Read one URL-served spec_bench JSONL document into typed rows.
///
/// Framing and the per-row generic fallback are the same as
/// [`load_spec_bench_jsonl`]; only the source buffer differs.
///
/// `max_rows` stops the per-row decode at the cap. This loader returns the
/// source's rows in order without dropping any, so the retained rows are the
/// same prefix the uncapped decode produces and the registry would truncate to
/// afterwards — which is what makes [`DatasetLoader::row_cap_bounds_source_read`]
/// honest for this arm. The body is still fetched whole (the transport is
/// whole-body by contract); only the decode is bounded.
fn load_spec_bench_remote_bytes(bytes: Bytes, max_rows: Option<usize>) -> Result<Vec<RawRow>> {
    let mut rows = Vec::new();
    for (line_index, line) in universal_jsonl_lines(&bytes).enumerate() {
        // Checked before the next record is trimmed and decoded, so a capped
        // read never pays for the tail — including a tail record the uncapped
        // decode would reject.
        if max_rows.is_some_and(|cap| rows.len() >= cap) {
            break;
        }
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let origin = RowOrigin::Inline { index: line_index };
        rows.push(match decode_spec_bench_row(&bytes, line) {
            Some(row) => RawRow {
                source_scope: None,
                value: Value::Null,
                wire: None,
                session_id: None,
                group_key: None,
                typed: Some(TypedRowPayload::SpecBench(Box::new(row))),
                origin,
            },
            None => generic_row(line, origin)?,
        });
    }
    Ok(rows)
}

#[async_trait]
impl DatasetLoader for SpeedBenchDatasetLoader {
    fn full_pass_by_default(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        self.name
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        let filename_matches = match self.split_filename {
            Some(filename) => probe
                .path
                .as_ref()
                .and_then(|path| path.file_name())
                .is_some_and(|name| name == filename),
            // Preserve the public/inline owner without claiming arbitrary files.
            None => probe.path.is_none(),
        };
        filename_matches && probe.value.as_ref().is_some_and(is_speed_bench_row)
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let category = load_string_option(config, "category");
        let original_prefix_cap = match &config.source {
            DatasetSource::HuggingFace { max_rows, .. } => match (config.max_rows, *max_rows) {
                (Some(output), Some(source)) => Some(output.min(source)),
                (output, source) => output.or(source),
            },
            _ => config.max_rows,
        };
        let mut source_config = config.clone();
        if category.is_some() {
            // Only category selection needs to search beyond the input prefix.
            // Preserve the original cap separately for malformed-row admission.
            source_config.max_rows = None;
            if let DatasetSource::HuggingFace { max_rows, .. } = &mut source_config.source {
                *max_rows = None;
            }
        }
        let rows = if let Some(rows) =
            crate::dataset::public_formats::speed_bench::resolve::load_if_pinned_speed_bench(config)
                .await?
        {
            rows
        } else {
            // A local JSONL split is the corpus this format is actually run on, and
            // the framework's generic row reader decodes every line into a full
            // `serde_json::Value` tree before the composer reads three fixed
            // columns out of it. Read that framing here instead and keep only those
            // columns. Every other source (whole-document JSON, Parquet, CSV, URL,
            // Hugging Face) keeps the generic path, whose `value` the composer
            // falls back to.
            match speed_bench_typed_jsonl_path(&config.source) {
                Some(path) => {
                    crate::dataset::public_formats::speed_bench::load_speed_bench_jsonl(path)?
                }
                None => {
                    // Dropping the caps above is what lets the category search
                    // reach a matching row past the entry cap, and it also
                    // removes the bound on the source read. That bound is a
                    // decode bound on most arms: the transport fetches a
                    // `.jsonl` or unlabeled URL body whole at any cap, so only
                    // a whole-document `.json` prefix read (and the authored
                    // Hugging Face source cap) bounded the transfer. The
                    // registry still truncates the composed rows, so a run can
                    // look correct while nothing bounded the read it took; say
                    // so where the bound is dropped, in terms that hold on
                    // every arm. The pinned resolver arm above is unaffected:
                    // it reads its own cache and filters that, not this config.
                    if let (Some(category), Some(cap)) = (category.as_ref(), original_prefix_cap) {
                        tracing::warn!(
                            "SPEED-Bench: category '{category}' selection reads the whole \
                             source; the {cap}-row read bound is cleared so a matching row \
                             past it can still be found, which leaves the source read \
                             unbounded. The entry cap, when one is set, bounds the composed \
                             rows."
                        );
                    }
                    load_public_rows_capped(&source_config).await?
                }
            }
        };
        // The registry truncates to `max_rows` before the composer's category
        // filter runs, so a category request must be scoped here or the budget is
        // spent on rows the composer would reject.
        Ok(scope_rows_to_requested_category(
            rows,
            category.as_deref(),
            original_prefix_cap,
        ))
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
    // Route-conditional contract: the pinned resolver ignores the read cap,
    // validates and filters the complete cache, then the registry truncates it.
    // The ordinary URL/Parquet route returns a prefix without filtering and may
    // consume the cap. Do not pass max_rows into the pinned resolver's reader.
    // A category request is the exception on that ordinary route: `load` clears
    // the source caps so the category can be found past the cap, announces that
    // the read is no longer bounded, and keeps the original prefix bound for
    // malformed-row admission.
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
            implementation: "SpeedBenchDatasetLoader",
        },
        id: "speed_bench",
        registration_order: 13,
        register: |registry| registry.register_declared(
            "speed_bench",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpeedBenchDatasetLoader::PUBLIC),
                ::std::sync::Arc::new(SpeedBenchComposer)
            )
        ),
    }
);

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SpeedBenchDatasetLoader",
        },
        id: "speed_bench_qualitative",
        registration_order: 25,
        register: |registry| registry.register_declared(
            "speed_bench_qualitative",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpeedBenchDatasetLoader {
                    name: "speed_bench_qualitative",
                    split_filename: Some("qualitative.jsonl")
                }),
                ::std::sync::Arc::new(SpeedBenchComposer)
            )
        ),
    }
);

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SpeedBenchDatasetLoader",
        },
        id: "speed_bench_throughput_1k",
        registration_order: 26,
        register: |registry| registry.register_declared(
            "speed_bench_throughput_1k",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpeedBenchDatasetLoader {
                    name: "speed_bench_throughput_1k",
                    split_filename: Some("throughput_1k.jsonl")
                }),
                ::std::sync::Arc::new(SpeedBenchComposer)
            )
        ),
    }
);

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SpeedBenchDatasetLoader",
        },
        id: "speed_bench_throughput_2k",
        registration_order: 27,
        register: |registry| registry.register_declared(
            "speed_bench_throughput_2k",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpeedBenchDatasetLoader {
                    name: "speed_bench_throughput_2k",
                    split_filename: Some("throughput_2k.jsonl")
                }),
                ::std::sync::Arc::new(SpeedBenchComposer)
            )
        ),
    }
);

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SpeedBenchDatasetLoader",
        },
        id: "speed_bench_throughput_8k",
        registration_order: 28,
        register: |registry| registry.register_declared(
            "speed_bench_throughput_8k",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpeedBenchDatasetLoader {
                    name: "speed_bench_throughput_8k",
                    split_filename: Some("throughput_8k.jsonl")
                }),
                ::std::sync::Arc::new(SpeedBenchComposer)
            )
        ),
    }
);

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SpeedBenchDatasetLoader",
        },
        id: "speed_bench_throughput_16k",
        registration_order: 29,
        register: |registry| registry.register_declared(
            "speed_bench_throughput_16k",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpeedBenchDatasetLoader {
                    name: "speed_bench_throughput_16k",
                    split_filename: Some("throughput_16k.jsonl")
                }),
                ::std::sync::Arc::new(SpeedBenchComposer)
            )
        ),
    }
);

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SpeedBenchDatasetLoader",
        },
        id: "speed_bench_throughput_32k",
        registration_order: 30,
        register: |registry| registry.register_declared(
            "speed_bench_throughput_32k",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpeedBenchDatasetLoader {
                    name: "speed_bench_throughput_32k",
                    split_filename: Some("throughput_32k.jsonl")
                }),
                ::std::sync::Arc::new(SpeedBenchComposer)
            )
        ),
    }
);

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SpeedBenchDatasetLoader",
        },
        id: "speed_bench_throughput_100k",
        registration_order: 31,
        register: |registry| registry.register_declared(
            "speed_bench_throughput_100k",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SpeedBenchDatasetLoader {
                    name: "speed_bench_throughput_100k",
                    split_filename: Some("throughput_100k.jsonl")
                }),
                ::std::sync::Arc::new(SpeedBenchComposer)
            )
        ),
    }
);

impl Composer for MtBenchComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        if let Some(first) = rows.first() {
            // A typed row already proved the `prompt` column exists — the
            // decode only succeeds on a row that carries it — and holds no
            // `Value` tree to inspect. The check below is the generic path's,
            // where the column and the diagnostic's column list both live.
            if first.typed.is_none() {
                let object = require_object(&first.value, &first.origin)?;
                if !object.contains_key("prompt") {
                    return Err(DatasetError::Validation(format!(
                        "{}: MT-Bench prompt column is missing; available columns: {}",
                        first.origin,
                        object.keys().cloned().collect::<Vec<_>>().join(", ")
                    )));
                }
            }
        }
        // A row whose `prompt` list is absent, empty, or all-empty text yields
        // no turn and is dropped by `compose_prompt_lists`; the oracle states
        // that count at debug (`MTBenchDatasetLoader.convert_to_conversations`,
        // `dataset/loader/mt_bench.py`: `Converted {n} MT-Bench rows
        // (skipped {k})`). Every retained row becomes exactly one conversation,
        // so the shortfall is the dropped-row count.
        let row_count = rows.len();
        let conversations = compose_prompt_lists(
            rows,
            "prompt",
            true,
            config,
            tokenizer,
            segments,
            session_ids,
        )?;
        if row_count > 0 && conversations.is_empty() {
            aiperf_core::oracle_log!(MtBenchAllRowsSkipped { skipped: row_count });
        }
        aiperf_core::oracle_log!(PromptListDecodedPrefix { format: "mt_bench" });
        aiperf_core::oracle_log!(MtBenchRowsConverted {
            converted: conversations.len(),
            skipped: row_count.saturating_sub(conversations.len()),
        });
        Ok(conversations)
    }
}

impl Composer for SpecBenchComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let multi_turn = bool_option(config, "multi_turn", false)?;
        // A row whose `turns` list is absent, empty, or all-empty text yields
        // no turn and is dropped by `compose_prompt_lists`; the oracle states
        // that count at debug (`SpecBenchLoader.convert_to_conversations`,
        // `dataset/loader/spec_bench.py`: `Converted {n} rows (skipped {k}
        // empty)`). Every retained row becomes exactly one conversation, so the
        // shortfall is the dropped-row count.
        let row_count = rows.len();
        let conversations = compose_prompt_lists(
            rows,
            "turns",
            multi_turn,
            config,
            tokenizer,
            segments,
            session_ids,
        )?;
        aiperf_core::oracle_log!(PromptListDecodedPrefix {
            format: "spec_bench"
        });
        aiperf_core::oracle_log!(SpecBenchRowsConverted {
            converted: conversations.len(),
            skipped: row_count.saturating_sub(conversations.len()),
        });
        Ok(conversations)
    }
}

impl Composer for MmvuComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let video_column = string_option(config, "video_column").unwrap_or_else(|| "video".into());
        let mut finalizer = config.finalizer()?;

        // The joined prompt is the only text this format tokenizes, and it is
        // built from the question and its choices. Build every prompt once, up
        // front, so the whole corpus can be counted as one batch; the serial
        // pass below then moves each prompt into its turn instead of rebuilding
        // it. A row with no prompt text carries `None` and contributes nothing
        // to the batch. A row whose prompt exists but whose video column is
        // empty is counted and then dropped: deciding that up front would mean
        // parsing the media column twice, and the prompt it discards is small
        // beside the video the row lacks.
        let mut prompts = Vec::<Option<String>>::with_capacity(rows.len());
        let mut total_bytes = 0_usize;
        for row in &rows {
            let prompt = mmvu_prompt(&row.value);
            if let Some(prompt) = &prompt {
                total_bytes += prompt.len();
            }
            prompts.push(prompt);
        }
        // Counts stay aligned with `prompts` by row index rather than by
        // consumption order, so a row skipped for having no video cannot shift
        // another row's count.
        // `count_texts_in_order` divides the batch across the process-wide
        // pool, so the preparation is amortized against work the pool divides
        // and the bound scales with that width.
        #[expect(
            clippy::expect_used,
            reason = "invariant: count_texts_in_order returns one count per text, and the texts are exactly the authored prompts"
        )]
        let mut token_counts = tokenizer
            .prepare_batch_for(total_bytes, tokenizer.count_batch_parallelism())
            .then(|| {
                let texts: Vec<&str> = prompts.iter().flatten().map(String::as_str).collect();
                let mut counts = count_texts_in_order(tokenizer, &texts).into_iter();
                prompts
                    .iter()
                    .map(|prompt| {
                        prompt
                            .as_ref()
                            .map(|_| counts.next().expect("one batch count per authored prompt"))
                    })
                    .collect::<Vec<_>>()
            });

        let mut conversations = Vec::with_capacity(rows.len());
        let mut skipped = 0_usize;
        for (row_index, (row, prompt)) in rows.iter().zip(prompts).enumerate() {
            let object = require_object(&row.value, &row.origin)?;
            let Some(prompt) = prompt else {
                skipped += 1;
                continue;
            };
            let videos = media_from_value(object.get(&video_column), MediaKind::Video)?;
            if videos.is_empty() {
                // Per-row accounting for a missing video, at DEBUG, not INFO:
                // the row cap on a public MMVU load can reach tens of
                // thousands, so one INFO line per dropped row would dominate a
                // user-visible load. The all-skipped warning below is the
                // INFO-level signal and the cap shortfall names the count. A
                // missing prompt is only counted, never warned per row, for the
                // same reason.
                tracing::debug!(
                    row = row_index,
                    column = %video_column,
                    "MMVU row has no video in the configured video column; skipping it"
                );
                skipped += 1;
                continue;
            }
            let precomputed_text_tokens = match token_counts
                .as_mut()
                .and_then(|counts| counts[row_index].take())
            {
                Some(count) => Some(u32::try_from(count?).map_err(|_| {
                    DatasetError::Validation("text token count exceeds u32".into())
                })?),
                None => None,
            };
            let mut groups = vec![AuthoredMedia {
                kind: MediaKind::Text,
                name: String::new(),
                contents: vec![Cow::Owned(prompt)],
            }];
            groups.extend(videos);
            let mut conversation = Conversation::new(session_ids.next_id());
            conversation.turns.push(compose_media_turn(
                groups,
                config,
                tokenizer,
                segments,
                &mut finalizer,
                None,
                precomputed_text_tokens,
            )?);
            conversations.push(conversation);
        }
        // The oracle warns when every row was skipped (`mmvu.py:93-96`),
        // including rows dropped for a missing prompt, which get no per-row
        // warning of their own.
        if skipped > 0 && conversations.is_empty() {
            tracing::warn!(
                skipped,
                "all {skipped} MMVU rows were skipped; no conversations loaded"
            );
        }
        warn_on_short_conversation_cap(config, rows.len(), conversations.len(), skipped);
        Ok(conversations)
    }
}

/// The joined prompt [`MmvuComposer`] authors for one row, or `None` when the
/// row carries no prompt text.
///
/// The oracle's output is the trimmed question, one space, then the accepted
/// choices in insertion order. A `format!` per choice, then `join`, then the
/// outer `format!` copies the row's text four times over; one buffer avoids it.
/// A non-object row yields `None` here and is rejected by `require_object` in
/// the serial pass, so the batch prepass never turns a shape error into a count
/// error.
fn mmvu_prompt(value: &Value) -> Option<String> {
    let object = value.as_object()?;
    let question = object
        .get("question")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let mut prompt = String::new();
    prompt.push_str(question);
    if let Some(choices) = object.get("choices").and_then(Value::as_object) {
        for (key, value) in choices {
            // The oracle drops falsy choice values (`if v`); a
            // present-but-empty string is dropped too.
            let Some(value) = value.as_str().filter(|value| !value.is_empty()) else {
                continue;
            };
            if !prompt.is_empty() {
                prompt.push(' ');
            }
            prompt.push_str(key);
            prompt.push('.');
            prompt.push_str(value);
        }
    }
    (!prompt.is_empty()).then_some(prompt)
}

/// Prompt bytes one prepass worker should see before another worker is worth
/// starting.
///
/// The prepass is one `encode` per selected message, so its cost follows the
/// prompt bytes it tokenizes, not the host's core count. Sized from the corpus
/// instead of the cores, the pass beat the unbounded global pool by 2.4x on the
/// short qualitative split and 1.1-2.0x on the throughput splits on a 144-core
/// host, while a 144-worker pool measured 5.7-11.5% slower than 96 on the large
/// splits.
const PREPASS_BYTES_PER_THREAD: usize = 128 * 1024;
/// Smallest prepass pool.
///
/// Below a couple of megabytes of prompt text more workers only add startup and
/// scheduling cost. This is also the size an mt_bench-scale corpus sees, so it
/// is a floor independent of the corpus.
const PREPASS_MIN_THREADS: usize = 16;
/// Largest prepass pool. The pass is memory-bound at the top of the range.
const PREPASS_MAX_THREADS: usize = 96;

/// Workers for the SPEED-Bench composer prepass.
///
/// Deliberately local to [`SpeedBenchComposer`] rather than a shared helper:
/// the SPEED-Bench splits this prepass serves have comparable row counts, so
/// total prompt bytes stands in for per-row work. (They are not identical: the
/// `qualitative` skeleton carries 880 rows and the throughput skeletons 1536.) A format with many tiny rows and a large total would
/// over-predict its pool from the same formula, so it must size on bytes per row
/// instead of adopting this one blindly.
///
/// `ceiling` is the width of the shared rayon pool, not the raw CPU count: an
/// operator can narrow that pool with `RAYON_NUM_THREADS` (or its deprecated
/// `RAYON_RS_NUM_CPUS` fallback), and this pool must never be wider than the
/// cap they set.
fn prepass_threads(total_prompt_bytes: usize, ceiling: usize) -> usize {
    (total_prompt_bytes / PREPASS_BYTES_PER_THREAD)
        .clamp(PREPASS_MIN_THREADS, PREPASS_MAX_THREADS)
        .min(ceiling.max(1))
}

// The width variables and their `rayon-core`-exact parsing live in the
// lower-level `crate::dataset` module, because the load-timing recorder's thread
// census needs the same answer. One implementation, two callers.
#[cfg(test)]
use crate::dataset::rayon_width::rayon_shared_width;
use crate::dataset::rayon_width::{RayonSharedWidth, rayon_shared_width_from_env};

/// Width of the shared rayon pool: the CPUs this process may use, narrowed by
/// whichever rayon width variable wins.
///
/// `available_parallelism` honours the affinity mask and a cgroup CPU quota but
/// ignores the rayon variables, while the shared pool honours them. A
/// dedicated pool is sized explicitly, and rayon ignores the variables for an
/// explicitly sized pool, so folding the resolved width in here keeps a
/// dedicated prepass pool from being wider than the cap every other rayon pool
/// in the process respects. This cap never exceeds
/// the shared pool's width, which is what makes the fallback below sound: it is
/// taken when the work wants at least as many workers as this cap, and a pin
/// narrower than the CPU count is then exactly the shared pool's width.
///
/// Narrow a process CPU width by a resolved rayon shared width.
///
/// A `HostDefault` resolved width imposes no ceiling of its own, so the CPU
/// count stands; a pin narrows it. This is the one copy of the arithmetic, so
/// the test-only value-taking companion and the production environment reader
/// cannot drift.
fn cap_from_width(cpus: usize, width: RayonSharedWidth) -> usize {
    match width {
        RayonSharedWidth::Pinned(pin) => cpus.max(1).min(pin),
        RayonSharedWidth::HostDefault => cpus.max(1),
    }
}

/// Test-only companion of [`prepass_thread_cap`]: the same cap from explicit
/// environment values.
///
/// `primary` is `RAYON_NUM_THREADS` and `deprecated` is `RAYON_RS_NUM_CPUS`.
/// Taking them as values keeps the precedence testable without process-global
/// environment state.
#[cfg(test)]
fn resolve_prepass_thread_cap(
    cpus: usize,
    primary: Option<&str>,
    deprecated: Option<&str>,
) -> usize {
    cap_from_width(cpus, rayon_shared_width(primary, deprecated))
}

/// [`cap_from_width`] over the process environment.
///
/// A non-Unicode value reads as unset here (`read_raw` reports it as an error),
/// which matches rayon: `env::var(...).ok()` discards it and falls through.
pub(crate) fn prepass_thread_cap(cpus: usize) -> usize {
    cap_from_width(cpus, rayon_shared_width_from_env())
}

/// Dedicated prepass pool width, or `None` when the shared pool already
/// provides the width the work wants.
///
/// The work asks for `prepass_threads(bytes, cap)`. A dedicated pool only
/// narrows the shared one, so it is worth starting only when it would be
/// strictly narrower than the cap; otherwise the shared pool already provides
/// that width. Both the ceiling and this fallback compare against the same
/// `cap`, which is what honours the operator's rayon pin at either site.
pub(crate) fn prepass_pool_threads(total_prompt_bytes: usize, cap: usize) -> Option<usize> {
    let threads = prepass_threads(total_prompt_bytes, cap);
    (threads < cap).then_some(threads)
}

/// Run the SPEED-Bench per-row prepass with the pool supplied rather than
/// discovered.
///
/// `None` runs the work serially on the calling thread. The result is
/// index-aligned with `rows` exactly as the parallel arm is:
/// `par_iter().collect()` on an indexed iterator and `iter().collect()` both
/// preserve source order and values.
///
/// The serial arm is the failure contract shared with
/// `support.rs::prepass_pool`: a dedicated pool that could not start degrades
/// to the calling thread rather than to rayon's process-wide pool, which is
/// unbounded and *panics* when its own lazy initialization fails. A serial
/// fallback always succeeds, so a pool-start failure costs throughput instead
/// of aborting the dataset build.
///
/// `prepare` is a function item taking the per-load context separately, not a
/// closure capturing it: a closure's inferred return type cannot name its
/// argument's lifetime, so it cannot return a value that borrows the row (the
/// same reason `huggingface.rs::run_prepass_borrowing` takes a function item).
fn run_prepass_on<'a, C, T, F>(
    pool: Option<&rayon::ThreadPool>,
    rows: &'a [RawRow],
    context: &C,
    prepare: F,
) -> Result<Vec<T>>
where
    T: Send + 'a,
    F: Fn(&'a RawRow, &C) -> Result<T> + Sync,
    C: Sync,
{
    match pool {
        Some(pool) => pool.install(|| {
            rows.par_iter()
                .map(|row| prepare(row, context))
                .collect::<Result<Vec<_>>>()
        }),
        None => rows
            .iter()
            .map(|row| prepare(row, context))
            .collect::<Result<Vec<_>>>(),
    }
}

/// Total prompt bytes the prepass is about to encode.
///
/// Sums the `content` lengths of the messages the prepass selects, read off the
/// already-decoded rows. A row later classified as a placeholder is counted here
/// but never tokenized, which over-counts slightly in the safe direction - it can
/// only raise the pool, never lower it below the work. It walks the row structure and reads each
/// string's stored length - no payload bytes are visited, decoded or copied -
/// so sizing costs one structural traversal, not a second pass over the data.
/// Rows a category filter would reject are not counted, because they would
/// over-predict the workers the remaining rows can use.
pub(crate) fn selected_prompt_bytes(
    rows: &[RawRow],
    category: Option<&str>,
    multi_turn: bool,
) -> usize {
    rows.iter()
        .filter(|row| match &row.typed {
            // The decode guarantees valid UTF-8, so the authored category
            // compares as bytes without a second validation pass.
            Some(TypedRowPayload::SpeedBench(typed)) => {
                crate::dataset::public_formats::speed_bench::matches_category(
                    category,
                    Some(&typed.category),
                )
            }
            _ => crate::dataset::public_formats::speed_bench::matches_category(
                category,
                row.value["category"].as_str().map(str::as_bytes),
            ),
        })
        .map(|row| match &row.typed {
            Some(TypedRowPayload::SpeedBench(typed)) => {
                let messages = typed.messages.as_slice();
                let selected = if multi_turn {
                    messages
                } else {
                    &messages[..messages.len().min(1)]
                };
                selected
                    .iter()
                    .map(|message| message.content.len())
                    .sum::<usize>()
            }
            _ => {
                let messages = row.value["messages"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice);
                let selected = if multi_turn {
                    messages
                } else {
                    &messages[..messages.len().min(1)]
                };
                selected
                    .iter()
                    .filter_map(|message| message["content"].as_str())
                    .map(str::len)
                    .sum()
            }
        })
        .sum()
}

/// The authored text of a typed-channel field.
///
/// The decode reached these bytes through a borrowed or owned `str`, so they
/// are valid UTF-8; a failure here is reported rather than assumed away.
fn typed_text(bytes: &Bytes) -> Result<&str> {
    std::str::from_utf8(bytes)
        .map_err(|_| DatasetError::Validation("SPEED-Bench row text is not valid UTF-8".into()))
}

impl Composer for SpeedBenchComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        _session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let category = string_option(config, "category");
        let multi_turn = bool_option(config, "multi_turn", true)?;
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::new();

        // Tokenizing every selected message is the dominant per-row cost and
        // touches only the row's own JSON, not the shared segment pool (there
        // is no session-id generator here - `id` comes straight from the row)
        // - precompute the ordered (role, content, tokens) list for every row
        // in parallel, then do the sequential intern pass.
        struct Prepared<'a> {
            id: &'a str,
            category: &'a str,
            turns: Vec<(&'a str, &'a str, Vec<u32>)>,
        }
        enum Selection<'a> {
            /// The row's category does not match the requested filter.
            Filtered,
            /// The row still holds unresolved placeholder text.
            Placeholder,
            /// The row is fully prepared and tokenized.
            Ready(Prepared<'a>),
        }
        /// Validate one row and tokenize the messages `multi_turn` selects.
        fn prepare_row<'a>(
            row: &'a RawRow,
            category: Option<&str>,
            multi_turn: bool,
            tokenizer: &dyn TextTokenizer,
        ) -> Result<Selection<'a>> {
            // The loader already decoded the fixed SPEED-Bench shape for a
            // local JSONL split, so there is no `Value` tree to walk. Every
            // other producer (whole-document JSON, Parquet, CSV, remote and
            // Hugging Face sources) still hands over the decoded row.
            if let Some(TypedRowPayload::SpeedBench(typed)) = &row.typed {
                return prepare_typed_row(typed, category, multi_turn, tokenizer);
            }
            if !is_speed_bench_row(&row.value) {
                return Err(DatasetError::Validation(format!(
                    "{}: invalid SPEED-Bench row",
                    row.origin
                )));
            }
            let object = require_object(&row.value, &row.origin)?;
            let row_category = required_string(object, "category", &row.origin)?;
            // Filter before counting placeholders: the counts must
            // describe the rows the user asked for. Counting whole-file
            // would refuse a fully prepared category because some other
            // category is unprepared.
            if !crate::dataset::public_formats::speed_bench::matches_category(
                category,
                Some(row_category.as_bytes()),
            ) {
                return Ok(Selection::Filtered);
            }
            // is_speed_bench_row() above already validated question_id is a
            // string and messages is a non-empty array of {role, content}.
            let invalid =
                || DatasetError::Validation(format!("{}: invalid SPEED-Bench row", row.origin));
            let id = row.value["question_id"].as_str().ok_or_else(invalid)?;
            let messages = row.value["messages"].as_array().ok_or_else(invalid)?;
            // Count every unresolved row rather than failing on the
            // first, so the message reports the true scale of the problem
            // in one run. The check spans all of the row's messages, not
            // only the ones `multi_turn` would select, matching upstream
            // `SpeedBenchRow.has_placeholder_turn`.
            if has_placeholder_message(messages) {
                return Ok(Selection::Placeholder);
            }
            let selected = if multi_turn {
                messages.as_slice()
            } else {
                &messages[..1]
            };
            let mut turns = Vec::with_capacity(selected.len());
            for message in selected {
                // Validated by is_speed_bench_row(): role/content are strings.
                let role = message["role"].as_str().ok_or_else(invalid)?;
                let content = message["content"].as_str().ok_or_else(invalid)?;
                let tokens = tokenizer.encode(content)?;
                turns.push((role, content, tokens));
            }
            Ok(Selection::Ready(Prepared {
                id,
                category: row_category,
                turns,
            }))
        }

        /// Typed-channel counterpart of [`prepare_row`]'s `Value` body.
        ///
        /// The caller has handed over a typed row and the request's category;
        /// the category filter, placeholder scan and message selection happen
        /// here.
        fn prepare_typed_row<'a>(
            typed: &'a SpeedBenchRow,
            category: Option<&str>,
            multi_turn: bool,
            tokenizer: &dyn TextTokenizer,
        ) -> Result<Selection<'a>> {
            let row_category = typed_text(&typed.category)?;
            // Filter before counting placeholders, matching the `Value` path.
            if !crate::dataset::public_formats::speed_bench::matches_category(
                category,
                Some(row_category.as_bytes()),
            ) {
                return Ok(Selection::Filtered);
            }
            if has_placeholder_message_typed(&typed.messages) {
                return Ok(Selection::Placeholder);
            }
            let selected = if multi_turn {
                typed.messages.as_slice()
            } else {
                &typed.messages[..typed.messages.len().min(1)]
            };
            let mut turns = Vec::with_capacity(selected.len());
            for message in selected {
                let role = typed_text(&message.role)?;
                let content = typed_text(&message.content)?;
                turns.push((role, content, tokenizer.encode(content)?));
            }
            Ok(Selection::Ready(Prepared {
                id: typed_text(&typed.question_id)?,
                category: row_category,
                turns,
            }))
        }

        /// Per-load context [`run_prepass_on`] applies to every row.
        struct PrepassContext<'c> {
            category: Option<&'c str>,
            multi_turn: bool,
            tokenizer: &'c dyn TextTokenizer,
        }

        /// [`prepare_row`] as a function item [`run_prepass_on`] can call with
        /// its per-load context.
        fn prepare_speed_bench_row<'a>(
            row: &'a RawRow,
            context: &PrepassContext<'_>,
        ) -> Result<Selection<'a>> {
            prepare_row(row, context.category, context.multi_turn, context.tokenizer)
        }

        let total = rows.len();
        // Size the pool from the prompt bytes this pass will tokenize. A
        // dedicated pool only narrows the shared one, so the sizing answers
        // three cases: start a dedicated pool, run on the shared pool that is
        // already as wide as the work wants, or - when a dedicated pool was
        // wanted but could not start - run serially on the calling thread.
        // Every case computes the same rows in the same order.
        let selected: Vec<Selection> = if rows.is_empty() {
            Vec::new()
        } else {
            let cpus = std::thread::available_parallelism().map_or(1, usize::from);
            let cap = prepass_thread_cap(cpus);
            let total_prompt_bytes = selected_prompt_bytes(&rows, category.as_deref(), multi_turn);
            let pool_threads = prepass_pool_threads(total_prompt_bytes, cap);
            let pool = pool_threads.and_then(|threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|index| format!("aiperf-speed-bench-prepass-{index}"))
                    .build()
                    .ok()
            });
            // State the batch total and the width the encode below will
            // actually run at, before the first encode, as
            // `compose_prompt_lists` does. A single `aiperf profile` build is
            // always cold - `warm_encode_path` runs only after it - so without
            // this call every row encodes on a backend's unprepared path.
            //
            // The width is the one the chosen executor really has: the
            // dedicated pool's worker count when it started, the shared pool's
            // width when no dedicated pool was needed, and 1 when a wanted
            // pool could not start and the work degrades to the calling
            // thread. Stating the requested width instead
            // (`pool_threads.unwrap_or(cap)`) is wrong in both non-dedicated
            // cases: `cap = min(cpus, pin)` is never larger than the shared
            // pool's width, and a failed pool leaves no parallelism at all.
            // `scaled_amortize_bound` grows with the stated parallelism, so an
            // overstated width makes the break-even LARGER and therefore
            // DEFERS publication the divided work could have repaid -- it does
            // not cause premature publication. A backend without a one-time
            // setup (the default) pays nothing either way.
            let width = match (&pool, pool_threads) {
                (Some(pool), _) => pool.current_num_threads(),
                // No dedicated pool is needed: the shared pool is the executor.
                (None, None) => rayon::current_num_threads(),
                // A dedicated pool was wanted but could not start: serial.
                (None, Some(_)) => 1,
            };
            tokenizer.prepare_batch_for(total_prompt_bytes, width);
            let context = PrepassContext {
                category: category.as_deref(),
                multi_turn,
                tokenizer,
            };
            match (&pool, pool_threads) {
                (Some(pool), _) => {
                    run_prepass_on(Some(pool), &rows, &context, prepare_speed_bench_row)?
                }
                // A dedicated pool was wanted but could not start. Degrade to
                // the calling thread rather than to rayon's process-wide pool,
                // which is unbounded and panics when its own lazy
                // initialization fails - a pool-start failure must cost
                // throughput, not abort the dataset build.
                (None, Some(_)) => run_prepass_on(None, &rows, &context, prepare_speed_bench_row)?,
                // No dedicated pool is needed: the shared pool already provides
                // the width the sizing matched.
                (None, None) => rows
                    .par_iter()
                    .map(|row| prepare_speed_bench_row(row, &context))
                    .collect::<Result<Vec<_>>>()?,
            }
        };

        let mut matched = 0_usize;
        let mut placeholders = 0_usize;
        // Rows the category filter excluded. The row cap is applied to the
        // source before this composer runs, so a non-matching row consumes a
        // slot that the matching rows past the cap can no longer fill:
        // `[matching, other, matching, matching]` capped at three source rows
        // yields two conversations, not three. Choosing a category therefore
        // does not imply choosing fewer matching conversations, and the
        // shortfall is reported below.
        let mut filtered = 0_usize;
        let mut prepared_rows = Vec::new();
        for selection in selected {
            match selection {
                Selection::Filtered => {
                    filtered += 1;
                }
                Selection::Placeholder => {
                    matched += 1;
                    placeholders += 1;
                }
                Selection::Ready(prepared) => {
                    matched += 1;
                    prepared_rows.push(prepared);
                }
            }
        }

        if placeholders > 0 {
            let scope = match &category {
                Some(category) => format!("category '{category}'"),
                None => "this file".to_string(),
            };
            return Err(DatasetError::Validation(format!(
                "{}: {placeholders} of {matched} SPEED-Bench rows in {scope} still contain \
             placeholder text instead of prompts, so it cannot be benchmarked. \
             SPEED-Bench ships without the prompt text for rows whose source datasets do \
             not permit redistribution. Let AIPerf fetch and resolve it instead of pointing \
             at a file: aiperf profile --public-dataset {} ... \
             One of the sources, cais/hle, is gated: accept its terms at {HLE_ACCESS_URL} \
             (approval is automatic, and required per user -- HuggingFace grants access to \
             individuals, not organizations), then run 'hf auth login'. \
             Full instructions: {SPEED_BENCH_DOCS_URL}",
                source_label(&rows),
                suggested_public_dataset(&rows, category.as_deref()),
            )));
        }

        if let Some(category) = &category
            && matched == 0
        {
            // `total` is the rows this composer was handed. A category request
            // reads the whole source, so the count is the source size unless an
            // entry cap truncated it, and the message must say which: a reader
            // told "this file has N rows" looks for a smaller file, and a
            // reader told "the cap bounds it" on an uncapped request looks for
            // a cap that does not exist.
            return Err(DatasetError::Validation(format!(
                "{}: SPEED-Bench category filter '{category}' matched none of the {total} rows \
             this build examined; a category request searches the whole source, so only an \
             entry cap can make this count smaller than the source. \
             Verify the category exists in this split -- the qualitative and \
             throughput splits have different category names.",
                source_label(&rows),
            )));
        }

        for prepared in prepared_rows {
            let mut conversation = Conversation::new(prepared.id);

            for (role, content, tokens) in prepared.turns {
                let input_tokens = Some(tokens.len() as u64);
                // `intern_text` packs the bytes into the segment store's chunk
                // arena, so it only needs a borrow. Copying into an owned
                // `Bytes` first allocated and memcpy'd every prompt a second
                // time for nothing; the store's own pack is the one copy the
                // handle requires.
                let handle = segments.intern_text(
                    role,
                    content.as_bytes(),
                    u32::try_from(tokens.len()).map_err(|_| {
                        DatasetError::Validation("text token count exceeds u32".into())
                    })?,
                )?;

                let mut turn = Turn {
                    role: Some(role.into()),
                    input_tokens,
                    // Stamp the row's category so per-request records stay
                    // self-describing: one run over an aggregate split
                    // (`speed_bench_qualitative`, `speed_bench_throughput_*`)
                    // breaks down per category from `metadata.source_kind`
                    // alone, without the source JSONL.
                    source_kind: Some(prepared.category.to_string()),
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
            conversations.push(conversation);
        }
        warn_on_short_conversation_cap(config, total, conversations.len(), filtered);
        Ok(conversations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::loader::DatasetSource;
    use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
    use aiperf_core::rng::RngRoot;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::json;
    use std::sync::{Arc, Mutex};

    /// A positional sequence is not a `mt_bench` row.
    ///
    /// A derived struct decoder accepts a sequence as well as a map, so
    /// `[["alpha"]]` would decode into a typed prompt row and bypass the
    /// loader's "dataset row must be an object" refusal. The typed path must
    /// decline it and leave the row on the generic `Value` path.
    #[test]
    fn mt_bench_typed_decode_rejects_a_positional_array() {
        let case: &[u8] = br#"[["alpha"]]"#;
        let bytes = Bytes::copy_from_slice(case);
        assert!(
            decode_mt_bench_row(&bytes, case).is_none(),
            "a positional array must not decode as a typed mt_bench row"
        );
        assert!(serde_json::from_slice::<Value>(case).is_ok());
    }

    /// A discarded member is validated exactly as the `Value` reader validates
    /// it.
    ///
    /// `IgnoredAny` accepts every one of these, so a corpus the generic path
    /// rejects would silently load through the typed path. Each case below is
    /// one the `Value` reader refuses; the typed decoder must refuse it too.
    #[test]
    fn mt_bench_typed_decode_rejects_what_the_value_reader_rejects() {
        let mut nested = Vec::from(br#"{"prompt":["alpha"],"extra":"#.as_slice());
        nested.extend(std::iter::repeat_n(b'[', 200));
        nested.extend(std::iter::repeat_n(b']', 200));
        nested.push(b'}');

        let mut invalid_utf8 = Vec::from(br#"{"prompt":["alpha"],"extra":"#.as_slice());
        invalid_utf8.push(0xFF);
        invalid_utf8.extend_from_slice(br#""}"#);

        let cases: [&[u8]; 4] = [
            br#"{"prompt":["alpha"],"extra":1e999}"#,
            br#"{"prompt":["alpha"],"extra":"\uD800"}"#,
            &invalid_utf8,
            &nested,
        ];

        for case in cases {
            // The generic reader rejects it — that is the behaviour to match.
            assert!(
                serde_json::from_slice::<Value>(case).is_err(),
                "case is not actually rejected by the Value reader: {:?}",
                String::from_utf8_lossy(case)
            );
            let bytes = Bytes::copy_from_slice(case);
            assert!(
                decode_mt_bench_row(&bytes, case).is_none(),
                "typed decode accepted a row the Value reader rejects: {:?}",
                String::from_utf8_lossy(case)
            );
        }
    }

    /// A row whose first key is serde_json's raw-value sentinel is not a typed
    /// `mt_bench` row.
    ///
    /// With the `raw_value` feature, `Value` reparses that map's string
    /// payload, so the row's shape is the reparsed document's and any trailing
    /// member is an error. The typed visitor reads keys as ordinary strings, so
    /// it must decline such a row and leave the generic `Value` path to decide
    /// it, which is the generic `Value` path's own decision.
    #[test]
    fn mt_bench_typed_decode_declines_a_raw_value_sentinel_first_row() {
        const SENTINEL: &str = "$serde_json::private::RawValue";
        let sentinel = |payload: &str| format!(r#"{{"{SENTINEL}":{payload},"prompt":["alpha"]}}"#);
        // The loader hands `decode_mt_bench_row` a line that is a subslice of
        // the corpus buffer, and a retained prompt turn is a `slice_ref` of
        // that buffer; reproduce the same ownership so a row the typed decoder
        // wrongly accepts is reported by the assertion, not by `slice_ref`.
        let declines = |case: &str| {
            let bytes = Bytes::copy_from_slice(case.as_bytes());
            let line = bytes.clone();
            decode_mt_bench_row(&bytes, &line).is_none()
        };

        // `Value` reparses the payload, so each of these rows is a decode error.
        for case in [
            sentinel(r#""not json""#),
            sentinel(r#""1e999""#),
            sentinel(r#""{\"a\":1}""#),
        ] {
            assert!(
                serde_json::from_slice::<Value>(case.as_bytes()).is_err(),
                "the generic reader accepts {case}"
            );
            assert!(
                declines(&case),
                "typed decode accepted a row the Value reader rejects: {case}"
            );
        }

        // `Value` reparses this one to an object carrying the prompt column, so
        // the generic path composes it. The typed decoder must decline it
        // rather than read the sentinel as an ordinary key.
        let accepted = format!(r#"{{"{SENTINEL}":"{{\"prompt\":[\"alpha\"]}}"}}"#);
        let generic: Value = serde_json::from_slice(accepted.as_bytes()).unwrap();
        assert_eq!(generic["prompt"][0], "alpha");
        assert!(
            declines(&accepted),
            "typed decode must defer a sentinel-first row to the generic path"
        );
    }

    fn mmvu_registry() -> LoaderRegistry {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(MmvuDatasetLoader),
                Arc::new(MmvuComposer),
            ))
            .unwrap();
        registry
    }

    /// A registry holding one prompt-list format, so a composer test can drive
    /// the real loader/composer pair.
    fn prompt_list_registry(format: &'static str) -> LoaderRegistry {
        let mut registry = LoaderRegistry::new();
        let registration = match format {
            "mt_bench" => DatasetFormatRegistration::new(
                Arc::new(MtBenchDatasetLoader),
                Arc::new(MtBenchComposer),
            ),
            "spec_bench" => DatasetFormatRegistration::new(
                Arc::new(SpecBenchDatasetLoader),
                Arc::new(SpecBenchComposer),
            ),
            other => panic!("unknown prompt-list format {other:?}"),
        };
        registry.register(registration).unwrap();
        registry
    }

    /// Build one prompt-list corpus and return its dataset.
    async fn compose_prompt_list_rows(
        format: &'static str,
        rows: Vec<Value>,
    ) -> crate::dataset::dataset::Dataset {
        prompt_list_registry(format)
            .build_dataset(
                Some(format),
                &LoadConfig::new(DatasetSource::Inline(json!(rows))),
                &ComposeConfig::new("fallback", RngRoot::new(Some(0))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap()
    }

    /// A row whose prompt list yields no turn is dropped, and the oracle states
    /// the dropped count at debug.
    ///
    /// `MTBenchDatasetLoader.convert_to_conversations`
    /// (`dataset/loader/mt_bench.py`) emits `Converted {n} MT-Bench rows
    /// (skipped {k})`; `SpecBenchLoader.convert_to_conversations`
    /// (`dataset/loader/spec_bench.py`) emits `Converted {n} rows (skipped {k}
    /// empty)`. A corpus that loses rows to empty prompt lists reports the
    /// dropped count.
    #[test]
    fn prompt_list_formats_report_the_rows_they_drop() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::prompt_list_formats_report_the_rows_they_drop"
            ),
            &[],
        ) {
            return;
        }
        for (format, column, expected) in [
            (
                "mt_bench",
                "prompt",
                "Converted 1 MT-Bench rows (skipped 2)",
            ),
            ("spec_bench", "turns", "Converted 1 rows (skipped 2 empty)"),
        ] {
            let rows = vec![
                json!({ column: ["kept"] }),
                json!({ column: [] }),
                json!({ column: [""] }),
            ];
            let (dataset, logs) = aiperf_test_support::tracing_capture::capture_logs_at_level(
                tracing::Level::DEBUG,
                || {
                    // Drive the build on this subscriber's calling thread.
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("current-thread runtime")
                        .block_on(compose_prompt_list_rows(format, rows))
                },
            );
            assert_eq!(
                dataset.conversations().len(),
                1,
                "{format}: only the non-empty row survives"
            );
            assert!(
                logs.contains(expected),
                "{format}: the dropped rows must be reported; captured logs: {logs:?}"
            );
        }
    }

    #[test]
    fn mt_bench_all_skipped_warning_is_visible_at_default_level() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::mt_bench_all_skipped_warning_is_visible_at_default_level"
            ),
            &[],
        ) {
            return;
        }
        for (rows, expected) in [
            (
                vec![json!({"prompt": []}), json!({"prompt": [0, false]})],
                true,
            ),
            (vec![json!({"prompt": ["kept"]})], false),
        ] {
            let (dataset, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(compose_prompt_list_rows("mt_bench", rows))
            });
            assert_eq!(dataset.conversations().is_empty(), expected);
            assert_eq!(logs.contains("All 2 rows skipped"), expected, "{logs}");
            if expected {
                assert!(
                    logs.contains(
                        "All 2 rows skipped - no conversations loaded. Check that 'prompt' \
                         holds non-empty prompt lists."
                    ),
                    "the oracle sentence must be reproduced verbatim: {logs}"
                );
                assert!(
                    !logs.contains("max_rows"),
                    "the default-visible oracle line must not append native scope: {logs}"
                );
            } else {
                // The negative leg must be able to fail: the kept corpus is one
                // row, so a warning that ignored `conversations.is_empty()`
                // would render "All 1 rows skipped" and only the absence of the
                // sentence itself catches it.
                assert!(
                    !logs.contains("rows skipped"),
                    "a corpus that keeps a conversation must not emit the all-skipped \
                     warning: {logs}"
                );
            }
            assert!(
                !logs.contains("Converted"),
                "DEBUG summary leaked at INFO: {logs}"
            );
        }
    }

    #[test]
    fn capped_spec_bench_reports_a_decoded_prefix_without_parsing_the_tail() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::capped_spec_bench_reports_a_decoded_prefix_without_parsing_the_tail"
            ),
            &[("AIPERF_SPEC_BENCH_URL_TYPED", Some("true"))],
        ) {
            return;
        }
        struct FixtureFetcher(Bytes);
        #[async_trait]
        impl crate::dataset::fetch::DatasetFetcher for FixtureFetcher {
            async fn fetch(
                &self,
                _url: &str,
                _cache_key: &str,
                _bearer: Option<&str>,
            ) -> Result<Bytes> {
                Ok(self.0.clone())
            }

            async fn fetch_uncached(
                &self,
                _url: &str,
                _bearer: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> Result<Bytes> {
                Ok(self.0.clone())
            }
        }
        for tail in [
            "{\"turns\":[\"tail must not contribute\"]}\n",
            "not valid JSON\n",
        ] {
            let source = format!("{{\"turns\":[\"kept\"]}}\n{tail}");
            let mut load = LoadConfig::new(DatasetSource::Url(
                "https://example.invalid/questions.jsonl".into(),
            ));
            load.max_rows = Some(1);
            load.fetcher = Arc::new(FixtureFetcher(Bytes::from(source)));
            let (dataset, logs) = aiperf_test_support::tracing_capture::capture_logs_at_level(
                tracing::Level::DEBUG,
                || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap()
                        .block_on(async {
                            let rows = SpecBenchDatasetLoader.load(&load).await.unwrap();
                            assert_eq!(rows.len(), 1);
                            assert!(matches!(
                                rows[0].typed.as_ref(),
                                Some(TypedRowPayload::SpecBench(_))
                            ));
                            prompt_list_registry("spec_bench")
                                .build_dataset(
                                    Some("spec_bench"),
                                    &load,
                                    &ComposeConfig::new("fallback", RngRoot::new(Some(0))),
                                    &TiktokenTokenizer::builtin(),
                                )
                                .await
                                .unwrap()
                        })
                },
            );
            assert_eq!(dataset.conversations().len(), 1);
            assert!(
                logs.contains("Converted 1 rows (skipped 0 empty)"),
                "{logs}"
            );
            assert!(!logs.contains("Converted 2 rows"), "{logs}");
            assert!(
                logs.contains("decoded prefix after the row cap (`--num-dataset-entries`"),
                "{logs}"
            );
            assert!(
                logs.contains("full-corpus totals only when the corpus fits"),
                "{logs}"
            );
        }
    }

    #[test]
    fn prompt_list_jsonl_routes_cover_typed_rows_all_dropped_and_absent_columns() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::prompt_list_jsonl_routes_cover_typed_rows_all_dropped_and_absent_columns"
            ),
            &[],
        ) {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        for (format, column) in [("mt_bench", "prompt"), ("spec_bench", "turns")] {
            for (case, source, converted, skipped) in [
                (
                    "mixed",
                    format!(
                        "{{\"{column}\":[\"kept\"]}}\n{{\"{column}\":[]}}\n{{\"{column}\":[\"\"]}}\n"
                    ),
                    1,
                    2,
                ),
                (
                    "all",
                    format!("{{\"{column}\":[]}}\n{{\"{column}\":[\"\"]}}\n"),
                    0,
                    2,
                ),
                ("missing", "{\"other\":[]}\n".to_owned(), 0, 1),
            ] {
                let path = directory.path().join(format!("{format}-{case}.jsonl"));
                std::fs::write(&path, source).unwrap();
                let load = LoadConfig::new(DatasetSource::Path(path));
                let (result, logs) = aiperf_test_support::tracing_capture::capture_logs_at_level(
                    tracing::Level::DEBUG,
                    || {
                        tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .unwrap()
                            .block_on(async {
                                let rows = if format == "mt_bench" {
                                    MtBenchDatasetLoader.load(&load).await?
                                } else {
                                    SpecBenchDatasetLoader.load(&load).await?
                                };
                                // `mixed` is typed on both formats. Empty and
                                // missing `turns` are typed for spec_bench, while
                                // `decode_mt_bench_row` declines an empty or
                                // missing `prompt` list by design.
                                let typed_expected = case == "mixed" || format == "spec_bench";
                                assert_eq!(
                                    rows[0].typed.is_some(),
                                    typed_expected,
                                    "{format}/{case}: typed decode expectation"
                                );
                                prompt_list_registry(format)
                                    .build_dataset(
                                        Some(format),
                                        &load,
                                        &ComposeConfig::new("fallback", RngRoot::new(Some(0))),
                                        &TiktokenTokenizer::builtin(),
                                    )
                                    .await
                            })
                    },
                );
                if format == "mt_bench" && case == "missing" {
                    let error = result.unwrap_err().to_string();
                    assert!(
                        error.contains("MT-Bench prompt column is missing"),
                        "{error}"
                    );
                    assert!(
                        !logs.contains("Converted"),
                        "no false summary after refusal"
                    );
                    continue;
                }
                assert_eq!(result.unwrap().conversations().len(), converted);
                let expected = if format == "mt_bench" {
                    format!("Converted {converted} MT-Bench rows (skipped {skipped})")
                } else {
                    format!("Converted {converted} rows (skipped {skipped} empty)")
                };
                assert!(logs.contains(&expected), "{format}/{case}: {logs}");
                if format == "mt_bench" && case == "all" {
                    assert!(logs.contains("Check that 'prompt' holds non-empty prompt lists"));
                }
            }
        }
    }

    async fn compose_rows(rows: Vec<Value>) -> crate::dataset::dataset::Dataset {
        compose_rows_with(rows, &TiktokenTokenizer::builtin()).await
    }

    async fn compose_rows_with(
        rows: Vec<Value>,
        tokenizer: &dyn TextTokenizer,
    ) -> crate::dataset::dataset::Dataset {
        mmvu_registry()
            .build_dataset(
                Some("mmvu"),
                &LoadConfig::new(DatasetSource::Inline(json!(rows))),
                &ComposeConfig::new("fallback", RngRoot::new(Some(0))),
                tokenizer,
            )
            .await
            .unwrap()
    }

    /// MMVU prompt-shape coverage checks question/choice joins,
    /// falsy-choice filtering, insertion order and skipping rows with empty
    /// prompts or no video (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[tokio::test]
    async fn mmvu_prompt_shapes_match_the_oracle_matrix() {
        for (row, expected) in [
            (
                json!({"question": "Q?", "choices": {"A": "x", "B": "y"}}),
                "Q? A.x B.y",
            ),
            (json!({"question": "Q?", "choices": {}}), "Q?"),
            (json!({"question": "", "choices": {"A": "x"}}), "A.x"),
            // The oracle drops falsy choice values (`if v`); an empty string
            // choice is dropped, not rendered as `B.`.
            (
                json!({"question": "Q?", "choices": {"A": "x", "B": ""}}),
                "Q? A.x",
            ),
            // Insertion order is preserved.
            (
                json!({"question": "Q?", "choices": {"B": "y", "A": "x"}}),
                "Q? B.y A.x",
            ),
        ] {
            let mut row = row;
            row["video"] = json!("http://x/v.mp4");
            let dataset = compose_rows(vec![row]).await;
            assert_eq!(dataset.conversations().len(), 1, "one conversation");
            let turn = &dataset.conversations()[0].turns[0];
            let text_group = turn
                .content
                .iter()
                .find(|group| group.kind == MediaKind::Text)
                .expect("a text group");
            // Text groups intern as text-only payloads (no message wrapper);
            // read the bytes back through the store directly.
            let store = dataset.segments();
            let bytes: Vec<u8> = text_group
                .handles
                .iter()
                .flat_map(|handle| {
                    let node = store.node(*handle).expect("text node");
                    store
                        .bytes(node.bytes.expect("text bytes"))
                        .unwrap()
                        .to_vec()
                })
                .collect();
            assert_eq!(bytes.as_slice(), expected.as_bytes(), "{expected}");
        }
        // Empty prompt and missing/empty video are skipped (both engines).
        for row in [
            json!({"question": "", "choices": {}, "video": "http://x/v.mp4"}),
            json!({"question": "Q?", "choices": {"A": "x"}}),
            json!({"question": "Q?", "choices": {"A": "x"}, "video": ""}),
        ] {
            assert!(
                compose_rows(vec![row]).await.conversations().is_empty(),
                "row must skip"
            );
        }
        // Recorded native extension: a {"url": ...} dict is accepted as a
        // video (the oracle skips it — `_extract_videos` admits only strings
        // or HF bytes-dicts).
        let dataset = compose_rows(vec![
            json!({"question": "Q", "choices": {"A": "x"}, "video": {"url": "http://x/v.mp4"}}),
        ])
        .await;
        assert_eq!(
            dataset.conversations().len(),
            1,
            "url-dict video is accepted natively"
        );
        let turn = &dataset.conversations()[0].turns[0];
        assert!(
            turn.content
                .iter()
                .any(|group| group.kind == MediaKind::Video),
            "the video group is present"
        );
    }

    /// `can_load` requires the question + choices record shape.
    #[test]
    fn mmvu_can_load_requires_question_and_choices() {
        let loader = MmvuDatasetLoader;
        let probe = |value: Value| DatasetProbe {
            path: None,
            value: Some(value),
        };
        assert!(loader.can_load(&probe(json!({"question": "Q", "choices": {}}))));
        assert!(loader.can_load(&probe(json!({"question": "", "choices": {"A": "x"}}))));
        assert!(!loader.can_load(&probe(json!({"question": "Q"}))));
        assert!(!loader.can_load(&probe(json!({"choices": {"A": "x"}}))));
        assert!(!loader.can_load(&probe(json!({"text": "hi"}))));
    }

    /// The one-buffer prompt build trims the question and joins the accepted
    /// choices in insertion order with exactly one space.
    #[tokio::test]
    async fn mmvu_builds_one_prompt_buffer_with_a_trimmed_question() {
        let dataset = compose_rows(vec![json!({
            "question": "  Which?  ",
            "choices": {"B": "beta", "A": "alpha"},
            "video": "http://x/v.mp4",
        })])
        .await;
        let turn = &dataset.conversations()[0].turns[0];
        let text_group = turn
            .content
            .iter()
            .find(|group| group.kind == MediaKind::Text)
            .expect("a text group");
        let store = dataset.segments();
        let bytes: Vec<u8> = text_group
            .handles
            .iter()
            .flat_map(|handle| {
                let node = store.node(*handle).expect("text node");
                store
                    .bytes(node.bytes.expect("text bytes"))
                    .unwrap()
                    .to_vec()
            })
            .collect();
        assert_eq!(bytes.as_slice(), b"Which? B.beta A.alpha");
    }

    /// A tiktoken tokenizer that records the composer's batch seam calls.
    ///
    /// It delegates every call to the real tokenizer, so the rank table is
    /// actually published, and counts the batches the composer asks for.
    struct BatchRecordingTokenizer {
        inner: TiktokenTokenizer,
        count_batch_calls: std::sync::atomic::AtomicUsize,
    }

    impl TextTokenizer for BatchRecordingTokenizer {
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
            self.inner.prepare_encode_path(total_bytes);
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
            "batch-recording"
        }
    }

    /// A row skipped for having no video or no prompt must not shift another
    /// row's count: the batch counts are keyed by row index, not by the order
    /// the serial pass consumes them.
    #[tokio::test]
    async fn mmvu_batch_encode_keeps_each_prompt_count_with_its_row() {
        let tokenizer = BatchRecordingTokenizer {
            inner: TiktokenTokenizer::builtin(),
            count_batch_calls: std::sync::atomic::AtomicUsize::new(0),
        };
        // A repeated build takes the parallel batch.
        tokenizer.inner.warm_encode_path();
        tokenizer.inner.warm_encode_path();
        let dataset = compose_rows_with(
            vec![
                json!({"question": "first", "choices": {"A": "alpha"}, "video": "http://x/1.mp4"}),
                // Skipped: no video, so this prompt must not consume a count.
                json!({"question": "skipped", "choices": {"A": "beta"}}),
                json!({"question": "third", "choices": {"A": "gamma"}, "video": "http://x/3.mp4"}),
                // Skipped: empty prompt.
                json!({"question": "", "choices": {}, "video": "http://x/4.mp4"}),
                json!({"question": "fifth", "choices": {"A": "delta"}, "video": "http://x/5.mp4"}),
            ],
            &tokenizer,
        )
        .await;
        assert_eq!(
            tokenizer
                .count_batch_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the warm build must take the parallel batch"
        );
        let conversations = dataset.conversations();
        assert_eq!(
            conversations.len(),
            3,
            "only the video-bearing rows compose"
        );
        let mut checked = 0;
        for conversation in conversations {
            for group in &conversation.turns[0].content {
                if group.kind != MediaKind::Text {
                    continue;
                }
                for &handle in &group.handles {
                    let node = dataset.segments().required_node(handle).unwrap();
                    let aiperf_core::segment_store::ContentMetadata::Text { token_count, .. } =
                        node.metadata
                    else {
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
        assert_eq!(checked, 3, "every composed prompt was checked");
    }

    /// The sizing curve: the floor holds under ~2 MiB, the count is one worker
    /// per 128 KiB, the ceiling holds past ~12 MiB, and the pool never exceeds
    /// the CPUs this process may actually use.
    #[test]
    fn prepass_threads_follow_the_measured_curve() {
        assert_eq!(prepass_threads(0, 144), PREPASS_MIN_THREADS);
        assert_eq!(
            prepass_threads(PREPASS_BYTES_PER_THREAD * PREPASS_MIN_THREADS - 1, 144),
            PREPASS_MIN_THREADS
        );
        assert_eq!(
            prepass_threads(PREPASS_BYTES_PER_THREAD * 40, 144),
            40,
            "one worker per 128 KiB of prompt text"
        );
        assert_eq!(
            prepass_threads(PREPASS_BYTES_PER_THREAD * 1000, 144),
            PREPASS_MAX_THREADS
        );
        assert_eq!(prepass_threads(PREPASS_BYTES_PER_THREAD * 1000, 32), 32);
        assert_eq!(prepass_threads(PREPASS_BYTES_PER_THREAD * 1000, 1), 1);
    }

    /// The shared pool's width is the ceiling, so a cap below the floor is
    /// absolute: an operator pinning eight workers keeps the prepass at eight
    /// even for a corpus that would otherwise ask for 96.
    #[test]
    fn a_ceiling_below_the_floor_wins() {
        assert_eq!(prepass_threads(0, 8), 8);
        assert_eq!(prepass_threads(PREPASS_BYTES_PER_THREAD * 1000, 8), 8);
        assert_eq!(prepass_threads(PREPASS_BYTES_PER_THREAD * 1000, 0), 1);
    }

    /// With only the deprecated variable set, rayon falls through to it and the
    /// prepass ceiling follows the operator's pin.
    #[test]
    fn deprecated_num_cpus_caps_when_primary_is_absent() {
        assert_eq!(resolve_prepass_thread_cap(144, None, Some("8")), 8);
    }

    /// A primary value rayon cannot parse falls through to the deprecated
    /// variable, exactly as rayon's own resolution does.
    #[test]
    fn deprecated_num_cpus_caps_when_primary_is_unparsable() {
        assert_eq!(resolve_prepass_thread_cap(144, Some("many"), Some("8")), 8);
    }

    /// A positive `RAYON_NUM_THREADS` wins over the deprecated variable.
    #[test]
    fn primary_num_threads_wins_over_deprecated_num_cpus() {
        assert_eq!(resolve_prepass_thread_cap(144, Some("12"), Some("8")), 12);
    }

    /// `RAYON_NUM_THREADS=0` means "host default" and returns before rayon ever
    /// reads the deprecated variable, so it must not fall through to it. This is
    /// the case a plain `or_else` gets wrong: it would yield 8, not 144.
    #[test]
    fn zero_primary_ignores_deprecated_num_cpus() {
        assert_eq!(
            resolve_prepass_thread_cap(144, Some("0"), Some("8")),
            144,
            "an explicit zero pin must not be narrowed by RAYON_RS_NUM_CPUS"
        );
    }

    /// With neither variable set, the ceiling is the host CPU width.
    #[test]
    fn no_rayon_pin_uses_the_host_cpu_width() {
        assert_eq!(resolve_prepass_thread_cap(144, None, None), 144);
        assert_eq!(resolve_prepass_thread_cap(144, Some(""), Some("many")), 144);
    }

    /// An operator's `RAYON_NUM_THREADS` is part of the ceiling, so the pool
    /// this prepass asks for never exceeds it - even when the corpus would
    /// otherwise ask for three times the cap.
    #[test]
    fn rayon_num_threads_caps_the_prepass_pool() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::rayon_num_threads_caps_the_prepass_pool"),
            &[
                ("RAYON_NUM_THREADS", Some("8")),
                ("RAYON_RS_NUM_CPUS", None),
            ],
        ) {
            return;
        }
        let cap = prepass_thread_cap(144);
        assert_eq!(cap, 8);
        // Ceiling site: work that would otherwise ask for 24 workers asks for 8.
        assert_eq!(prepass_threads(PREPASS_BYTES_PER_THREAD * 24, cap), 8);
        // Fallback site: the shared pool is already eight wide, so no dedicated
        // pool is started at all.
        assert_eq!(
            prepass_pool_threads(PREPASS_BYTES_PER_THREAD * 24, cap),
            None
        );
        assert!(
            prepass_pool_threads(PREPASS_BYTES_PER_THREAD * 1000, cap)
                .is_none_or(|threads| threads <= cap),
            "a pinned pool must not be widened past the operator's cap"
        );
    }

    /// The deprecated variable is read through the same environment path: with
    /// only `RAYON_RS_NUM_CPUS` set, the prepass cap follows it.
    #[test]
    fn deprecated_num_cpus_caps_the_prepass_pool() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::deprecated_num_cpus_caps_the_prepass_pool"
            ),
            &[
                ("RAYON_NUM_THREADS", None),
                ("RAYON_RS_NUM_CPUS", Some("8")),
            ],
        ) {
            return;
        }
        let cap = prepass_thread_cap(144);
        assert_eq!(cap, 8);
        assert_eq!(
            prepass_pool_threads(PREPASS_BYTES_PER_THREAD * 24, cap),
            None
        );
    }

    /// The headline case through the real environment path: an explicit
    /// `RAYON_NUM_THREADS=0` selects the host width and does not fall through
    /// to `RAYON_RS_NUM_CPUS=8`.
    #[test]
    fn zero_num_threads_ignores_deprecated_num_cpus() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::zero_num_threads_ignores_deprecated_num_cpus"
            ),
            &[
                ("RAYON_NUM_THREADS", Some("0")),
                ("RAYON_RS_NUM_CPUS", Some("8")),
            ],
        ) {
            return;
        }
        assert_eq!(prepass_thread_cap(144), 144);
    }

    /// The default configuration is unchanged: with no operator cap the ceiling
    /// is the host's CPU width, so a large corpus still gets its own 96-worker
    /// pool instead of the shared, wider one.
    #[test]
    fn the_default_cap_is_the_host_cpu_width() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::the_default_cap_is_the_host_cpu_width"),
            &[("RAYON_NUM_THREADS", None), ("RAYON_RS_NUM_CPUS", None)],
        ) {
            return;
        }
        assert_eq!(prepass_thread_cap(144), 144);
        assert_eq!(
            prepass_pool_threads(PREPASS_BYTES_PER_THREAD * 1000, prepass_thread_cap(144)),
            Some(PREPASS_MAX_THREADS),
            "a large corpus still gets a dedicated 96-worker pool on a wide host"
        );
    }

    /// A minimal row whose origin names its position, so a prepass result can
    /// be checked for order and index alignment.
    fn row(index: usize) -> RawRow {
        RawRow {
            source_scope: None,
            value: json!({ "prompt": format!("row {index}") }),
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index },
        }
    }

    /// Without a dedicated pool the prepass runs serially on the calling
    /// thread instead of falling back to rayon's process-wide pool, whose
    /// failed initialization panics.
    ///
    /// `SpeedBenchComposer::compose` discovers its pool, so its serial arm is
    /// only reachable by making a real `ThreadPoolBuilder::build` fail. The
    /// test calls the pool-injected helper it delegates to with the pool
    /// forced to `None`, exercising that exact failure arm.
    /// `rayon::current_thread_index` is `None` on a plain thread and `Some` on
    /// a rayon worker, so a fallback that reached the process-wide pool would
    /// fail this assertion even though the values and their order were
    /// unchanged.
    #[test]
    fn prepass_without_a_pool_runs_serially_on_the_calling_thread() {
        let rows: Vec<RawRow> = (0..4).map(row).collect();
        let observed = Mutex::new(Vec::new());

        let prepared = run_prepass_on(None, &rows, &(), |row: &RawRow, _context| {
            observed
                .lock()
                .expect("the observation mutex is never poisoned")
                .push(rayon::current_thread_index());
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
        let indexes = observed.into_inner().expect("not poisoned");
        assert_eq!(indexes.len(), rows.len(), "every row must be visited once");
        assert!(
            indexes.iter().all(Option::is_none),
            "the no-pool fallback must run on the calling thread, never a \
             rayon worker: {indexes:?}"
        );

        // Prove the discriminator above is not vacuous: the same observation
        // taken through the process-wide pool - the fallback this arm must not
        // take - is always a worker index. Without this control, an arm that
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

    fn prompt_row(category: &str, messages: &[(&str, &str)]) -> crate::dataset::loader::RawRow {
        crate::dataset::loader::RawRow {
            source_scope: None,
            value: json!({
                "question_id": "00000000000000000000000000000001",
                "category": category,
                "messages": messages
                    .iter()
                    .map(|(role, content)| json!({"role": role, "content": content}))
                    .collect::<Vec<_>>(),
            }),
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: crate::dataset::loader::RowOrigin::Inline { index: 0 },
        }
    }

    /// A column the typed decoder drops must still be validated exactly as the
    /// `Value` reader validated it.
    ///
    /// `serde::de::IgnoredAny` skips numbers and nesting without the range and
    /// recursion limits `Value` enforces, so a row the generic reader rejected
    /// must not become loadable just because the offending member is a column
    /// the composer never reads.
    #[test]
    fn dropped_spec_bench_members_are_validated_like_value() {
        let deep = {
            let depth = 200;
            let mut line = String::from(r#"{"turns":["q"],"dropped":"#);
            line.push_str(&"[".repeat(depth));
            line.push_str(&"]".repeat(depth));
            line.push('}');
            line.into_bytes()
        };
        let cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "out-of-range number",
                br#"{"turns":["q"],"dropped":1e999}"#.to_vec(),
            ),
            ("nesting past the recursion limit", deep),
            (
                "first-key raw-value sentinel",
                br#"{"$serde_json::private::RawValue":"not json"}"#.to_vec(),
            ),
            (
                "nested raw-value sentinel",
                br#"{"turns":["q"],"dropped":{"$serde_json::private::RawValue":"not json"}}"#
                    .to_vec(),
            ),
        ];
        let mut accepted = Vec::new();
        for (case, line) in cases {
            assert!(
                serde_json::from_slice::<Value>(&line).is_err(),
                "{case}: the Value reader must reject this row"
            );
            if serde_json::from_slice::<SpecBenchRaw<'_>>(&line).is_ok() {
                accepted.push(case);
            }
        }
        assert!(
            accepted.is_empty(),
            "the typed decoder accepted rows the Value reader rejects: {accepted:?}"
        );
        // The validation must not reject a conforming row: the typed channel
        // still owns the reachability win.
        let valid = br#"{"turns":["q"],"dropped":{"nested":[1,2,3]}}"#;
        assert!(serde_json::from_slice::<SpecBenchRaw<'_>>(valid).is_ok());
    }

    /// The loader boundary must reject the same row the `Value` reader rejects,
    /// not silently accept it through the typed channel.
    #[test]
    fn spec_bench_loader_rejects_a_dropped_member_value_rejects() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("spec_bench.jsonl");
        std::fs::write(&path, "{\"turns\":[\"q\"],\"dropped\":1e999}\n").unwrap();
        assert!(
            load_spec_bench_jsonl(&path).is_err(),
            "a row the Value reader rejects must not load through the typed channel"
        );
    }

    /// Sizing counts exactly the `content` bytes the prepass will encode: every
    /// message when `multi_turn`, the first only when not, and no row a
    /// category filter rejects.
    #[test]
    fn selected_prompt_bytes_counts_only_the_encoded_messages() {
        let rows = vec![
            prompt_row("coding", &[("user", "abcd"), ("assistant", "efg")]),
            prompt_row("math", &[("user", "hijklm"), ("assistant", "n")]),
        ];
        assert_eq!(selected_prompt_bytes(&rows, None, true), 4 + 3 + 6 + 1);
        assert_eq!(selected_prompt_bytes(&rows, None, false), 4 + 6);
        assert_eq!(selected_prompt_bytes(&rows, Some("math"), true), 6 + 1);
        assert_eq!(selected_prompt_bytes(&[], None, true), 0);
    }

    fn compose_spec_bench(
        rows: Vec<RawRow>,
        options: serde_json::Map<String, Value>,
    ) -> Vec<Conversation> {
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
        compose.format_options = options;
        let mut segments = LayeredSegmentBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        SpecBenchComposer
            .compose(
                rows,
                &compose,
                &TiktokenTokenizer::builtin(),
                &mut segments,
                &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                &mut session_ids,
            )
            .unwrap()
    }

    /// The URL arm must take the typed channel exactly where the local JSONL
    /// arm does, and compose to the same conversations the generic remote
    /// reader produces for the same body.
    #[tokio::test]
    async fn spec_bench_url_bytes_take_the_typed_channel_and_compose_identically() {
        let corpus = concat!(
            "{\"turns\":[\"alpha\",\"beta\"]}\n",
            "{\"turns\":[\"esc\\nline\",\"café\"]}\n",
            "{\"turns\":\"not-an-array\"}\n",
            "{\"turns\":[1,2]}\n",
        );
        let bytes = Bytes::from_static(corpus.as_bytes());
        let typed_rows = load_spec_bench_remote_bytes(bytes.clone(), None).unwrap();
        assert_eq!(typed_rows.len(), 4);
        let typed = typed_rows
            .iter()
            .filter(|row| matches!(row.typed, Some(TypedRowPayload::SpecBench(_))))
            .count();
        assert_eq!(
            typed, 2,
            "only the representable rows take the typed channel"
        );
        assert!(
            typed_rows[0].value.is_null() && typed_rows[0].wire.is_none(),
            "typed rows keep no Value tree and no wire copy"
        );

        let value_rows = crate::dataset::loader::rows_from_owned_bytes(
            &bytes,
            None,
            crate::dataset::loader::JsonlFraming::Universal,
        )
        .unwrap();

        let mut options = serde_json::Map::new();
        options.insert("multi_turn".into(), Value::Bool(true));
        let typed_conversations = compose_spec_bench(typed_rows, options.clone());
        let value_conversations = compose_spec_bench(value_rows, options);

        assert_eq!(typed_conversations.len(), value_conversations.len());
        for (typed_conversation, value_conversation) in
            typed_conversations.iter().zip(value_conversations.iter())
        {
            assert_eq!(
                typed_conversation.turns.len(),
                value_conversation.turns.len()
            );
            for (typed_turn, value_turn) in typed_conversation
                .turns
                .iter()
                .zip(value_conversation.turns.iter())
            {
                assert_eq!(typed_turn.input_tokens, value_turn.input_tokens);
            }
        }
    }

    /// A capped URL-served read must stop decoding at the cap, not decode the
    /// whole body and truncate afterwards.
    ///
    /// The record past the cap is malformed: the uncapped decode reaches it and
    /// fails, so a capped load that succeeds proves the tail was never decoded.
    /// A row-count assertion alone cannot distinguish prefix decoding from
    /// decoding the full source and then truncating it.
    #[test]
    fn spec_bench_capped_url_bytes_stop_decoding_at_the_cap() {
        const CAP: usize = 2;
        let corpus = concat!(
            "{\"turns\":[\"alpha\"]}\n",
            "{\"turns\":[\"beta\"]}\n",
            "{\"turns\":[\"gamma\"],\"dropped\":1e999}\n",
        );
        let bytes = Bytes::from_static(corpus.as_bytes());

        // The tail record is genuinely malformed, so the uncapped decode is the
        // control: it must reach that record and reject it.
        let uncapped = load_spec_bench_remote_bytes(bytes.clone(), None)
            .expect_err("the uncapped decode must reach and reject the tail record");
        assert!(
            uncapped.to_string().contains("number out of range"),
            "{uncapped}"
        );

        let rows = load_spec_bench_remote_bytes(bytes, Some(CAP))
            .expect("a capped decode must stop before the malformed tail record");
        assert_eq!(rows.len(), CAP, "the cap is the retained prefix");
        assert!(
            rows.iter()
                .all(|row| matches!(row.typed, Some(TypedRowPayload::SpecBench(_)))),
            "the retained prefix stays on the typed channel"
        );
    }

    /// A `.json` or extension-less URL keeps the generic reader, which also
    /// splits whole-document JSON containers into rows.
    #[test]
    fn spec_bench_url_arm_is_limited_to_line_delimited_urls() {
        // The toggle is read once per process; assert the URL-shape half only.
        assert!(!url_shape_takes_typed_decode("https://example.test/x.json"));
        assert!(!url_shape_takes_typed_decode(
            "https://example.test/x.parquet"
        ));
        assert!(!url_shape_takes_typed_decode("https://example.test/x.csv"));
        assert!(!url_shape_takes_typed_decode("https://example.test/x"));
        assert!(url_shape_takes_typed_decode("https://example.test/x.jsonl"));
        assert!(url_shape_takes_typed_decode(
            "https://example.test/x.NDJSON?rev=1"
        ));
    }

    /// The shipped route must take the typed arm with no environment set; only
    /// an explicit `0` disables it for a same-binary A/B.
    #[test]
    fn spec_bench_url_arm_is_enabled_by_default() {
        assert!(
            url_typed_toggle_enabled(None),
            "an unset toggle must leave the typed arm on"
        );
        assert!(url_typed_toggle_enabled(Some("1")));
        assert!(url_typed_toggle_enabled(Some("true")));
        assert!(!url_typed_toggle_enabled(Some("0")));
    }

    /// A member the typed shape drops is still validated exactly as the
    /// whole-row `Value` decode validated it. `SpecBenchRaw` has no shape
    /// predicate, so without this check any JSON object line — including
    /// `{"meta":1e400}` — is accepted typed.
    #[test]
    fn typed_spec_bench_rows_keep_the_value_readers_validation() {
        let line = br#"{"question_id":"q","category":"coding","messages":[{"role":"user","content":"hi"}],"duration":1e400}"#;
        assert!(serde_json::from_slice::<Value>(line).is_err());
        assert!(decode_spec_bench_row(&Bytes::from_static(line), line).is_none());

        let object_only = br#"{"meta":1e400}"#;
        assert!(serde_json::from_slice::<Value>(object_only).is_err());
        assert!(decode_spec_bench_row(&Bytes::from_static(object_only), object_only).is_none());

        let deep = format!(
            r#"{{"turns":[],"meta":{}}}"#,
            "[".repeat(200) + &"]".repeat(200)
        );
        assert!(serde_json::from_str::<Value>(&deep).is_err());
        let deep_bytes = Bytes::from(deep.into_bytes());
        assert!(decode_spec_bench_row(&deep_bytes, deep_bytes.as_ref()).is_none());
    }

    /// The load rejects the row end-to-end: it falls back to the generic
    /// `Value` path, which reports the reader's own error.
    #[test]
    fn spec_bench_load_rejects_an_out_of_range_dropped_member() {
        let directory = tempfile::tempdir().expect("temporary fixture directory");
        let path = directory.path().join("spec_bench.jsonl");
        std::fs::write(
            &path,
            br#"{"question_id":"q","category":"coding","messages":[],"duration":1e400}"#,
        )
        .expect("write fixture");
        let error = load_spec_bench_jsonl(&path).expect_err("an out-of-range member must reject");
        assert!(error.to_string().contains("number out of range"), "{error}");
    }

    /// `default_media_column` is the one owner of the format → media mapping,
    /// and the registry forwards each loader's `declares_hf_media()` into
    /// `LoadConfig`. The two must agree: if the mapping's `"mmvu"` key drifted
    /// from this loader's name, `auto` would silently inline base64 media.
    #[test]
    fn mmvu_declares_hf_media_through_the_shared_mapping() {
        use crate::dataset::loader::DatasetLoader as _;
        // The default `declares_hf_media` is exactly
        // `default_media_column(self.name()).is_some()`, so this assertion
        // already pins the mapping's `"mmvu"` key to this loader's name.
        assert!(MmvuDatasetLoader.declares_hf_media());
    }
}
