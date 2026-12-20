// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Independent-pool multimodal sampling.
//!
//! Each file or named inline collection is a pool. With unit batch sizes one
//! entry is sampled with replacement from every pool and merged; once a
//! modality that some entry carries has a non-unit batch size, modality
//! associations are deliberately flattened before sampling.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use aiperf_core::rng::namespace::{
    DATASET_LOADER_RANDOM_POOL, DATASET_LOADER_RANDOM_POOL_SAMPLING,
};
use aiperf_core::rng::{
    ConfiguredRandomGenerator, RandomGenerator, RuntimeRngBackend, configured_runtime_rng_backend,
};
use async_trait::async_trait;
use bytes::Bytes;
use serde::Deserialize;
use serde_json::{Map, Value};
use smallvec::SmallVec;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::{
    DatasetLoader, DatasetProbe, DatasetSource, JsonlFraming, LoadConfig, RawRow, RowOrigin,
    jsonl_rows, jsonl_rows_releasing,
};
use crate::dataset::loaders::compose::{ComposeConfig, Composer, SessionIdGenerator};
use crate::dataset::model::{ContentGroup, Conversation, Turn};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::segment::MediaKind;

/// Oracle-backed corpus size when random-pool conversation count is unauthored.
pub const DEFAULT_NUM_CONVERSATIONS: usize = 100;

/// Loader for one or more independent random content pools.
#[derive(Debug, Clone, Copy, Default)]
pub struct RandomPoolDatasetLoader;

/// Composer that samples random-pool rows with replacement.
#[derive(Debug, Clone, Copy, Default)]
pub struct RandomPoolComposer;

#[derive(Debug, Clone, Deserialize)]
struct NamedContents {
    #[serde(default)]
    name: String,
    /// Omitted contents are allowed so a UUID-only image reference can be
    /// authored; an empty group without UUIDs stays an empty group, which
    /// composition skips exactly as an explicit empty list always did.
    #[serde(default)]
    contents: Vec<String>,
    /// Image-only vLLM cache-reuse IDs aligned 1:1 with `contents`. The oracle
    /// keeps these on the unbatched path; batching refuses them because
    /// flattening would discard the association.
    #[serde(default)]
    uuids: Vec<String>,
}

/// One authored media group: its name, contents, and any image cache UUIDs.
///
/// Borrowed from the pool entry that owns the authored row. Associated
/// sampling visits the same entry once per output conversation, so an owned
/// copy here would duplicate the authored payload `num_conversations` times
/// only for the segment store to content-address it back to one handle.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PoolGroup<'a> {
    name: &'a str,
    contents: &'a [String],
    uuids: &'a [String],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum Contents {
    Strings(Vec<String>),
    Named(Vec<NamedContents>),
}

#[derive(Debug, Clone, Deserialize)]
struct PoolEntry {
    #[serde(default, rename = "type")]
    _type: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    texts: Option<Contents>,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    images: Option<Contents>,
    #[serde(default)]
    audio: Option<String>,
    #[serde(default)]
    audios: Option<Contents>,
    #[serde(default)]
    video: Option<String>,
    #[serde(default)]
    videos: Option<Contents>,
}

impl PoolEntry {
    fn parse(value: Value, origin: &impl std::fmt::Display) -> Result<Self> {
        Self::check_shape(&value, origin)?;
        let entry: Self = serde_json::from_value(value).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid random_pool row: {error}"))
        })?;
        Self::finish(entry, origin)
    }

    /// [`Self::parse`] over a borrowed row value.
    ///
    /// The load pass validates each row and then keeps the owned `Value` for
    /// the composer, so validating through a clone would deep-copy the row —
    /// map, keys, and every authored text or image payload — only to throw the
    /// copy away.
    fn parse_ref(value: &Value, origin: &impl std::fmt::Display) -> Result<Self> {
        Self::check_shape(value, origin)?;
        let entry: Self = Self::deserialize(value).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid random_pool row: {error}"))
        })?;
        Self::finish(entry, origin)
    }

    /// Row-shape rules the oracle applies before the typed decode.
    fn check_shape(value: &Value, origin: &impl std::fmt::Display) -> Result<()> {
        crate::dataset::loader::refuse_mismatched_row_type(value, origin, "random_pool")?;
        if !value.is_object() {
            return Err(DatasetError::Validation(format!(
                "{origin}: random_pool row must be a JSON object"
            )));
        }
        for field in ["texts", "images", "audios", "videos"] {
            if value
                .get(field)
                .and_then(Value::as_array)
                .is_some_and(|groups| {
                    groups
                        .iter()
                        .any(|group| !group.is_string() && !group.is_object())
                })
            {
                return Err(DatasetError::Validation(format!(
                    "{origin}: random_pool {field} entries must be strings or JSON objects"
                )));
            }
        }
        // `contents` is optional only so a UUID-only image reference can omit
        // it. Omission must not also accept a group that carries neither
        // contents nor uuids: `#[serde(default)]` collapses that absence into
        // an empty list, so the presence check has to happen on the raw value
        // before deserialization loses the distinction.
        for field in ["texts", "images", "audios", "videos"] {
            let Some(groups) = value.get(field).and_then(Value::as_array) else {
                continue;
            };
            for group in groups.iter().filter_map(Value::as_object) {
                if !group.contains_key("contents") && !group.contains_key("uuids") {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: random_pool {field} groups require `contents` or `uuids`"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Post-decode normalization and validation shared by both parses.
    fn finish(mut entry: Self, origin: &impl std::fmt::Display) -> Result<Self> {
        for (single, multiple, label) in [
            (&mut entry.text, &mut entry.texts, "text/texts"),
            (&mut entry.image, &mut entry.images, "image/images"),
            (&mut entry.audio, &mut entry.audios, "audio/audios"),
            (&mut entry.video, &mut entry.videos, "video/videos"),
        ] {
            if single.is_some() && multiple.is_some() {
                if single.as_ref().is_some_and(String::is_empty) {
                    // An empty singular must not hide authored plural content.
                    *single = None;
                } else if multiple.as_ref().is_some_and(|contents| match contents {
                    Contents::Strings(values) => values.is_empty(),
                    Contents::Named(groups) => groups.is_empty(),
                }) {
                    *multiple = None;
                } else {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: {label} are mutually exclusive"
                    )));
                }
            }
        }
        let populated = [
            entry.text.as_ref().is_some_and(|value| !value.is_empty()),
            has_contents(entry.texts.as_ref()),
            entry.image.as_ref().is_some_and(|value| !value.is_empty()),
            has_image_contents(entry.images.as_ref()),
            entry.audio.as_ref().is_some_and(|value| !value.is_empty()),
            has_contents(entry.audios.as_ref()),
            entry.video.as_ref().is_some_and(|value| !value.is_empty()),
            has_contents(entry.videos.as_ref()),
        ]
        .into_iter()
        .any(|value| value);
        if !populated {
            return Err(DatasetError::Validation(format!(
                "{origin}: random_pool row requires at least one modality"
            )));
        }
        // Image cache UUIDs are retained on the unbatched path, so they must
        // satisfy the 1:1 alignment `ContentGroup.uuids` requires. Mirror the
        // oracle's `Image._validate_uuid_alignment`: UUID-only references
        // normalize omitted contents to empty strings, otherwise lengths must
        // match and no UUID may be empty.
        if let Some(Contents::Named(groups)) = &mut entry.images {
            for group in groups {
                if group.uuids.is_empty() {
                    continue;
                }
                if group.contents.is_empty() {
                    group.contents = vec![String::new(); group.uuids.len()];
                } else if group.uuids.len() != group.contents.len() {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: grouped image uuids length ({}) must match contents length ({})",
                        group.uuids.len(),
                        group.contents.len()
                    )));
                }
                if group.uuids.iter().any(String::is_empty) {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: grouped image uuids must not contain empty strings"
                    )));
                }
            }
        }
        Ok(entry)
    }

    fn groups<'a>(&'a self, kind: MediaKind, default_name: &'a str) -> Vec<PoolGroup<'a>> {
        let (single, multiple) = match kind {
            MediaKind::Text => (&self.text, &self.texts),
            MediaKind::Image => (&self.image, &self.images),
            MediaKind::Audio => (&self.audio, &self.audios),
            MediaKind::Video => (&self.video, &self.videos),
        };
        match (single, multiple) {
            (Some(value), None) => vec![PoolGroup {
                name: default_name,
                contents: std::slice::from_ref(value),
                uuids: &[],
            }],
            (None, Some(Contents::Strings(values))) => vec![PoolGroup {
                name: default_name,
                contents: values.as_slice(),
                uuids: &[],
            }],
            (None, Some(Contents::Named(groups))) => groups
                .iter()
                .map(|group| PoolGroup {
                    name: group.name.as_str(),
                    contents: group.contents.as_slice(),
                    // Cache UUIDs are an image-only vLLM extension; carrying
                    // them on another modality would violate the 1:1
                    // `ContentGroup.uuids` contract for no defined meaning.
                    uuids: if kind == MediaKind::Image {
                        group.uuids.as_slice()
                    } else {
                        &[]
                    },
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    fn has_modality(&self, kind: MediaKind) -> bool {
        let (single, multiple) = match kind {
            MediaKind::Text => (&self.text, &self.texts),
            MediaKind::Image => (&self.image, &self.images),
            MediaKind::Audio => (&self.audio, &self.audios),
            MediaKind::Video => (&self.video, &self.videos),
        };
        single.is_some()
            || match multiple {
                Some(Contents::Strings(values)) => !values.is_empty(),
                Some(Contents::Named(groups)) => !groups.is_empty(),
                None => false,
            }
    }

    fn carries_batch_metadata(&self) -> bool {
        [
            (self.texts.as_ref(), false),
            (self.images.as_ref(), true),
            (self.audios.as_ref(), false),
            (self.videos.as_ref(), false),
        ]
        .into_iter()
        .any(|(contents, checks_uuids)| match contents {
            Some(Contents::Named(groups)) => groups
                .iter()
                .any(|group| !group.name.is_empty() || (checks_uuids && !group.uuids.is_empty())),
            _ => false,
        })
    }
}

fn has_contents(contents: Option<&Contents>) -> bool {
    match contents {
        Some(Contents::Strings(values)) => values.iter().any(|value| !value.is_empty()),
        Some(Contents::Named(groups)) => groups
            .iter()
            .flat_map(|group| &group.contents)
            .any(|value| !value.is_empty()),
        None => false,
    }
}

/// An image group is populated by content or by a UUID-only cache reference:
/// the oracle normalizes omitted contents to empty strings for a group that
/// authors `uuids`, so such a row still carries a modality.
fn has_image_contents(contents: Option<&Contents>) -> bool {
    match contents {
        Some(Contents::Named(groups)) => groups
            .iter()
            .any(|group| !group.uuids.is_empty() || group.contents.iter().any(|v| !v.is_empty())),
        other => has_contents(other),
    }
}

/// Read a pool source, releasing the authored bytes for whole-file inputs.
///
/// [`RandomPoolComposer`] reads only `RawRow::value` and the group key, so a
/// whole-file reader has no reason to keep its source buffer alive through
/// every row's `wire`. Inline and in-memory sources carry no shared corpus
/// buffer and keep their per-row bytes.
fn load_pool_rows(source: &DatasetSource) -> Result<Vec<RawRow>> {
    match source {
        DatasetSource::Path(_) => jsonl_rows_releasing(source),
        _ => jsonl_rows(source),
    }
}

#[async_trait]
impl DatasetLoader for RandomPoolDatasetLoader {
    fn name(&self) -> &str {
        "random_pool"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        if let Some(path) = probe.path.as_deref().filter(|path| path.is_dir()) {
            return directory_has_random_pool(path);
        }
        probe.value.as_ref().is_some_and(|value| {
            value.get("type").and_then(Value::as_str) == Some("random_pool")
                && PoolEntry::parse_ref(value, &"probe").is_ok()
        })
    }

    fn accepts_directory(&self) -> bool {
        true
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let mut rows = Vec::new();
        match &config.source {
            DatasetSource::Path(path) if path.is_dir() => {
                let mut files = std::fs::read_dir(path)?
                    .map(|entry| entry.map_err(DatasetError::from))
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .map(|entry| entry.path())
                    .filter(|path| path.is_file())
                    .collect::<Vec<_>>();
                files.sort();
                for file in files {
                    let group = file
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("pool")
                        .to_string();
                    for mut row in load_pool_rows(&DatasetSource::Path(file))? {
                        PoolEntry::parse_ref(&row.value, &row.origin)?;
                        row.group_key = Some(group.clone());
                        rows.push(row);
                    }
                }
            }
            DatasetSource::Inline(Value::Object(pools)) if pools.values().all(Value::is_array) => {
                push_named_pool_rows(pools, &mut rows)?;
            }
            // Only an authored object has named-pool semantics. Bytes may be
            // an array-derived singleton row with identical text (for example
            // {"texts":["hello"]}); its ordinary JSONL semantics must survive.
            DatasetSource::InlineObject(bytes) => {
                let value: Value = serde_json::from_slice(bytes)?;
                if let Value::Object(ref pools) = value
                    && pools.values().all(Value::is_array)
                {
                    // Value establishes shape/order only. Each row's wire is
                    // captured separately so numeric lexemes remain exact.
                    // RawValue's reserved token can make Value expose keys
                    // that are not present in the literal authored object.
                    // Never index one independently decoded view with another.
                    let shape_mismatch = || {
                        DatasetError::Validation(
                        "random_pool inline object shape differs between validation and raw capture".into()
                    )
                    };
                    let raw_pools: BTreeMap<String, Box<serde_json::value::RawValue>> =
                        serde_json::from_slice(bytes).map_err(|_| shape_mismatch())?;
                    if raw_pools.len() != pools.len() {
                        return Err(shape_mismatch());
                    }
                    for pool in pools.keys() {
                        let raw_pool = raw_pools.get(pool).ok_or_else(shape_mismatch)?;
                        let entries: Vec<Box<serde_json::value::RawValue>> =
                            serde_json::from_str(raw_pool.get()).map_err(|_| shape_mismatch())?;
                        for (index, raw) in entries.iter().enumerate() {
                            let origin = RowOrigin::JsonPointer {
                                path: None,
                                pointer: format!("/{pool}/{index}"),
                            };
                            let value: Value = serde_json::from_str(raw.get())?;
                            PoolEntry::parse_ref(&value, &origin)?;
                            rows.push(RawRow {
                                source_scope: None,
                                value,
                                wire: Some(Bytes::copy_from_slice(raw.get().as_bytes())),
                                session_id: None,
                                group_key: Some(pool.clone()),
                                typed: None,
                                origin,
                            });
                        }
                    }
                } else {
                    rows = load_pool_rows(&config.source)?;
                    for row in &mut rows {
                        PoolEntry::parse_ref(&row.value, &row.origin)?;
                        row.group_key = Some("<inline>".into());
                    }
                }
            }
            source => {
                rows = load_pool_rows(source)?;
                for row in &mut rows {
                    PoolEntry::parse_ref(&row.value, &row.origin)?;
                    row.group_key = Some("<inline>".into());
                }
            }
        }
        if rows.is_empty() {
            return Err(DatasetError::Validation(
                "random_pool source contains no rows".into(),
            ));
        }
        Ok(rows)
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "RandomPoolDatasetLoader",
        },
        id: "random_pool",
        registration_order: 19,
        register: |registry| registry.register_declared(
            "random_pool",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(RandomPoolDatasetLoader),
                ::std::sync::Arc::new(RandomPoolComposer),
            )
        ),
    }
);

/// Append one grouped row per pool entry, in first-seen pool order (the map
/// preserves authored order), with the pool name as the group key.
fn push_named_pool_rows(pools: &Map<String, Value>, rows: &mut Vec<RawRow>) -> Result<()> {
    for (pool, values) in pools {
        let Some(values) = values.as_array() else {
            return Err(DatasetError::Validation(format!(
                "random_pool: pool {pool:?} must be a JSON array of entries"
            )));
        };
        for (index, value) in values.iter().cloned().enumerate() {
            let origin = RowOrigin::JsonPointer {
                path: None,
                pointer: format!("/{pool}/{index}"),
            };
            // Validate the retained value in place: the owned entry is pushed
            // as the row, so parsing through a clone would deep-copy the map,
            // every key, and every authored payload only to discard it.
            PoolEntry::parse_ref(&value, &origin)?;
            rows.push(RawRow {
                source_scope: None,
                value,
                wire: None,
                session_id: None,
                group_key: Some(pool.clone()),
                typed: None,
                origin,
            });
        }
    }
    Ok(())
}

/// Oracle `_validate_path` semantics:
/// walk the directory recursively, validate the first non-empty line of every
/// file, and disqualify the whole directory when any one file is invalid; at
/// least one file must carry a valid line. A shallow any-valid probe would
/// admit directories the oracle refuses. An unreadable directory or entry
/// makes the directory eligible even without a valid shard, so the actual load
/// reports a top-level I/O fault concretely rather than the registry
/// misreporting it as an unrecognized dataset. An unreadable directory is
/// skipped and the walk continues; an unreadable entry ends that directory's
/// listing. The load reads only top-level files, so a fault in a nested
/// directory does not reach it.
fn directory_has_random_pool(directory: &Path) -> bool {
    fn validate(path: &Path, found_valid: &mut bool, faulted: &mut bool) -> bool {
        if path.is_dir() {
            let Ok(entries) = std::fs::read_dir(path) else {
                *faulted = true;
                return true;
            };
            for entry in entries {
                let Ok(entry) = entry else {
                    *faulted = true;
                    return true;
                };
                if !validate(&entry.path(), found_valid, faulted) {
                    return false;
                }
            }
            return true;
        }
        if !path.is_file() {
            return true;
        }
        // Only the first non-empty line is validated, as in the oracle; a
        // file without one neither qualifies nor disqualifies the directory.
        // The shard is read up to that first record only: detection must not
        // materialize an entire multi-gigabyte pool file to shape-check it.
        let Some(line) = crate::dataset::loaders::first_record_line(path, JsonlFraming::LfOnly)
        else {
            return true;
        };
        let valid = serde_json::from_slice::<Value>(&line)
            .ok()
            .is_some_and(|value| PoolEntry::parse(value, &"probe").is_ok());
        if valid {
            *found_valid = true;
        }
        valid
    }
    let mut found_valid = false;
    let mut faulted = false;
    validate(directory, &mut found_valid, &mut faulted) && (found_valid || faulted)
}

impl Composer for RandomPoolComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let num_conversations =
            option_usize(config, "num_conversations", DEFAULT_NUM_CONVERSATIONS)?;
        let batches = BatchSizes {
            text: option_usize(config, "text_batch_size", 1)?,
            image: option_usize(config, "image_batch_size", 1)?,
            audio: option_usize(config, "audio_batch_size", 1)?,
            video: option_usize(config, "video_batch_size", 1)?,
        };
        let backend = configured_runtime_rng_backend();
        let mut pools = BTreeMap::<String, Vec<PoolEntry>>::new();
        let mut pool_order = Vec::new();
        for row in rows {
            let pool = row.group_key.clone().unwrap_or_else(|| "<inline>".into());
            if backend == RuntimeRngBackend::Python && !pools.contains_key(&pool) {
                pool_order.push(pool.clone());
            }
            pools
                .entry(pool)
                .or_default()
                .push(PoolEntry::parse(row.value, &row.origin)?);
        }
        let namespace = match backend {
            RuntimeRngBackend::Rust => DATASET_LOADER_RANDOM_POOL_SAMPLING,
            RuntimeRngBackend::Python => DATASET_LOADER_RANDOM_POOL,
        };
        let mut rng: ConfiguredRandomGenerator = config.rng_root.derive_generator(namespace);
        let sampled = if batches.is_requested(&pools) {
            sample_flattened(&pools, num_conversations, batches, &mut rng)?
        } else if backend == RuntimeRngBackend::Python {
            // Names are recorded at first insertion, and no pool is removed.
            let ordered = pool_order.iter().map(|name| (name, &pools[name]));
            sample_associated(ordered, num_conversations, &mut rng)
        } else {
            sample_associated(&pools, num_conversations, &mut rng)
        };
        let mut finalizer = config.finalizer()?;
        // One memo per build: a directory source keys a pool per shard file, so
        // an associated sample contributes each pool's entry texts to every
        // conversation and the same authored text is encoded many times. It is
        // scoped to this build so a rebuilt dataset pays the same one-time
        // encoder setup it did before. Its keys borrow the pools, which outlive
        // it, so it copies no text.
        let mut text_lengths = TextLengthMemo::default();
        let mut conversations = Vec::with_capacity(sampled.len());
        for groups in sampled {
            let mut turn = Turn::default();
            for group in groups {
                intern_group(
                    &mut turn,
                    group,
                    config,
                    tokenizer,
                    segments,
                    &mut text_lengths,
                )?;
            }
            finalizer.finalize_turn(&mut turn)?;
            let mut conversation = Conversation::new(session_ids.next_id());
            conversation.turns.push(turn);
            conversations.push(conversation);
        }
        Ok(conversations)
    }
}

#[derive(Debug, Clone, Copy)]
struct BatchSizes {
    text: usize,
    image: usize,
    audio: usize,
    video: usize,
}

impl BatchSizes {
    fn is_requested(self, pools: &BTreeMap<String, Vec<PoolEntry>>) -> bool {
        [
            MediaKind::Text,
            MediaKind::Image,
            MediaKind::Audio,
            MediaKind::Video,
        ]
        .into_iter()
        .any(|kind| {
            self.get(kind) != 1
                && pools
                    .values()
                    .flatten()
                    .any(|entry| entry.has_modality(kind))
        })
    }

    fn get(self, kind: MediaKind) -> usize {
        match kind {
            MediaKind::Text => self.text,
            MediaKind::Image => self.image,
            MediaKind::Audio => self.audio,
            MediaKind::Video => self.video,
        }
    }
}

/// One sampled group, borrowed from the pool that produced it.
///
/// `contents` references the pool entry (associated sampling) or the flattened
/// pool (batched sampling). The segment store interns by content, so copying
/// the authored text here would allocate one payload per output conversation
/// that is immediately reduced back to a single handle.
#[derive(Debug, Clone)]
struct SampledGroup<'a> {
    kind: MediaKind,
    name: &'a str,
    /// Inline capacity covers the usual single- or few-content authored group;
    /// a larger flattened batch spills to the heap without copying any text.
    contents: SmallVec<[&'a str; 4]>,
    uuids: &'a [String],
}

fn sample_associated<'a>(
    pools: impl IntoIterator<Item = (&'a String, &'a Vec<PoolEntry>)>,
    count: usize,
    rng: &mut ConfiguredRandomGenerator,
) -> Vec<Vec<SampledGroup<'a>>> {
    let mut output = vec![Vec::new(); count];
    for (pool_name, entries) in pools {
        let default_name = Path::new(pool_name)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or(pool_name);
        let entries = entries.iter().collect::<Vec<_>>();
        for (groups, entry) in output
            .iter_mut()
            .zip(sample_with_replacement(rng, &entries, count))
        {
            for kind in [
                MediaKind::Text,
                MediaKind::Image,
                MediaKind::Audio,
                MediaKind::Video,
            ] {
                groups.extend(entry.groups(kind, default_name).into_iter().map(|group| {
                    SampledGroup {
                        kind,
                        name: group.name,
                        contents: group.contents.iter().map(String::as_str).collect(),
                        uuids: group.uuids,
                    }
                }));
            }
        }
    }
    output
}

// CPython choices consumes random() per pick, unlike choice's rejection draws.
// Keep the native stream unchanged and sample references, not cloned pool entries.
#[expect(
    clippy::expect_used,
    reason = "invariant: associated pools contain loaded rows and empty modalities are skipped before sampling"
)]
fn sample_with_replacement<'a, T>(
    rng: &mut ConfiguredRandomGenerator,
    pool: &[&'a T],
    count: usize,
) -> Vec<&'a T> {
    match rng {
        ConfiguredRandomGenerator::Python(generator) => generator
            .choices(pool, count)
            .expect("associated pools contain loaded rows; empty modalities are skipped"),
        ConfiguredRandomGenerator::Rust(generator) => (0..count)
            .map(|_| {
                generator
                    .choice(pool)
                    .copied()
                    .expect("associated pools contain loaded rows; empty modalities are skipped")
            })
            .collect(),
    }
}

fn sample_flattened<'a>(
    pools: &'a BTreeMap<String, Vec<PoolEntry>>,
    count: usize,
    batches: BatchSizes,
    rng: &mut ConfiguredRandomGenerator,
) -> Result<Vec<Vec<SampledGroup<'a>>>> {
    if pools.len() > 1 {
        return Err(DatasetError::Validation(format!(
            "random_pool batching cannot flatten {} named pools; use one pool or unit batch sizes",
            pools.len()
        )));
    }
    if pools
        .values()
        .flatten()
        .any(PoolEntry::carries_batch_metadata)
    {
        return Err(DatasetError::Validation(
            "random_pool batching cannot discard named-group or image UUID metadata".into(),
        ));
    }
    // Borrow the authored contents rather than cloning them: the flattened
    // pool is drawn from once per conversation, so an owned pool would copy
    // every entry `num_conversations` times before interning dedups it again.
    let mut flat = HashMap::<MediaKind, Vec<&'a String>>::new();
    for entries in pools.values() {
        for entry in entries {
            for kind in [
                MediaKind::Text,
                MediaKind::Image,
                MediaKind::Audio,
                MediaKind::Video,
            ] {
                for group in entry.groups(kind, "") {
                    flat.entry(kind).or_default().extend(group.contents);
                }
            }
        }
    }
    // The oracle gates on the built flat pools: a modality counts only when its
    // flattened pool is non-empty and its batch size is above zero. Gating on
    // per-entry field presence instead would emit content-less turns where the
    // oracle refuses.
    let has_output = [
        MediaKind::Text,
        MediaKind::Image,
        MediaKind::Audio,
        MediaKind::Video,
    ]
    .into_iter()
    .any(|kind| batches.get(kind) > 0 && flat.get(&kind).is_some_and(|pool| !pool.is_empty()));
    if !has_output {
        return Err(DatasetError::Validation(
            "random_pool batch sizes produce turns with no content: every modality is \
             absent from the pool or has batch size zero"
                .into(),
        ));
    }
    // The Python backend draws flattened batches image, text, audio, video,
    // matching the oracle's pool construction order; the native default retains
    // its text-first order.
    let modality_order = match rng {
        ConfiguredRandomGenerator::Python(_) => [
            MediaKind::Image,
            MediaKind::Text,
            MediaKind::Audio,
            MediaKind::Video,
        ],
        ConfiguredRandomGenerator::Rust(_) => [
            MediaKind::Text,
            MediaKind::Image,
            MediaKind::Audio,
            MediaKind::Video,
        ],
    };
    let mut output = Vec::with_capacity(count);
    for _ in 0..count {
        let mut groups = Vec::new();
        for kind in modality_order {
            let Some(pool) = flat.get(&kind) else {
                continue;
            };
            let batch_size = batches.get(kind);
            if pool.is_empty() || batch_size == 0 {
                continue;
            }
            let contents = sample_with_replacement(rng, pool, batch_size)
                .into_iter()
                .map(String::as_str)
                .collect();
            groups.push(SampledGroup {
                kind,
                name: "",
                contents,
                // Flattened batching refuses uuid-carrying entries above, so a
                // flattened group never owns cache UUIDs.
                uuids: &[],
            });
        }
        output.push(groups);
    }
    Ok(output)
}

/// Per-build memo for distinct pooled text payloads.
///
/// `TextTokenizer::encode` is a pure function of the payload for the life of a
/// build, and `LayeredSegmentBuilder::intern_text_str` content-addresses the
/// bytes, so a repeat of a text resolves to the identical handle and the
/// identical token count with or without the memo. Caching both lets a repeat
/// skip the encode *and* the intern — the fingerprint hash over the payload,
/// the dedup compare, and the UTF-8 check the byte-taking entry point would
/// repeat on every draw.
///
/// The key is the full payload, borrowed from the pool entry that owns it. A
/// digest key would let two distinct texts collide and silently reuse the wrong
/// count; string equality cannot. Borrowing rather than owning the key also
/// means the memo copies no text: the pool already holds every key for the life
/// of the build, so a hit costs a hash and a comparison and a miss costs one map
/// entry. That is what makes the bound below a bound on map overhead instead of
/// a bound on corpus bytes.
#[derive(Debug, Default)]
struct TextLengthMemo<'a> {
    entries: HashMap<&'a str, TextMemo>,
}

/// One memoized pooled text: its authoritative token count and the segment
/// handle the first intern resolved.
#[derive(Debug, Clone, Copy)]
struct TextMemo {
    length: u32,
    handle: Handle,
}

/// Map overhead one build's memo may retain, in bytes.
///
/// The memo exists to collapse a source's cross-pool fan-out, so its useful
/// size is bounded by the authored corpus rather than by the number of interned
/// occurrences, which grows with the conversation count. Because the keys are
/// borrowed, the only bytes it holds are one `(&str, TextMemo)` bucket plus
/// hashbrown's control byte per entry — about 40 bytes each at a 7/8 load
/// factor — so this budget fixes the memo's footprint independently of corpus
/// size. Past the bound texts are still encoded and interned correctly; the memo
/// simply stops growing, so it retains `min(distinct texts, entries)` entries.
///
/// The bound has to cover a real pool, not just a toy one: a corpus with more
/// distinct texts than the bound pays a full encode and intern for every draw of
/// every text past it, which is the whole cost the memo exists to remove.
const MAX_TEXT_LENGTH_MEMO_BYTES: usize = 8 << 20;
/// Entries [`MAX_TEXT_LENGTH_MEMO_BYTES`] buys at the ~40 bytes each the map
/// charges.
const MAX_TEXT_LENGTH_MEMO_ENTRIES: usize = MAX_TEXT_LENGTH_MEMO_BYTES / 40;

impl<'a> TextLengthMemo<'a> {
    /// Token count and segment handle for `text`, encoding and interning only on
    /// a miss (or past the bound).
    ///
    /// Every text this composer interns uses the `user` role, so the handle is a
    /// function of the payload alone and can be keyed by it.
    fn intern(
        &mut self,
        text: &'a str,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
    ) -> Result<TextMemo> {
        if let Some(memo) = self.entries.get(text) {
            return Ok(*memo);
        }
        let length = u32::try_from(tokenizer.count(text)?)
            .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?;
        // `text` is already UTF-8 by construction, so the `&str` entry point
        // stores the same node without re-validating the payload.
        let handle = segments.intern_text_str("user", text, length)?;
        let memo = TextMemo { length, handle };
        if self.entries.len() < MAX_TEXT_LENGTH_MEMO_ENTRIES {
            self.entries.insert(text, memo);
        }
        Ok(memo)
    }
}

fn intern_group<'a>(
    turn: &mut Turn,
    group: SampledGroup<'a>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    text_lengths: &mut TextLengthMemo<'a>,
) -> Result<()> {
    let mut handles = SmallVec::new();
    for content in group.contents.iter().copied() {
        let handle = if group.kind == MediaKind::Text {
            let memo = text_lengths.intern(content, tokenizer, segments)?;
            turn.input_tokens = Some(
                turn.input_tokens
                    .unwrap_or(0)
                    .checked_add(u64::from(memo.length))
                    .ok_or_else(|| {
                        DatasetError::Validation("input token count overflowed u64".into())
                    })?,
            );
            memo.handle
        } else if content.is_empty() && !group.uuids.is_empty() {
            // A UUID-only cache reference: the group authors `uuids`, so an
            // empty content slot is the normalized form of omitted contents
            // and carries no payload to resolve. An empty content on a group
            // without UUIDs is a malformed path and still fails in the
            // resolver. The oracle raises the same way for singular media
            // (`open_image("")`); it returns embedded named groups unchanged,
            // so native is deliberately stricter for that form.
            segments.intern_media(group.kind, Bytes::new())?
        } else {
            let bytes = config.media_resolver.resolve(group.kind, content)?;
            segments.intern_media(group.kind, bytes)?
        };
        handles.push(handle);
    }
    if !handles.is_empty() {
        turn.content.push(ContentGroup {
            kind: group.kind,
            name: group.name.to_string().into(),
            handles,
            uuids: group.uuids.iter().cloned().collect(),
            intentional_empty: false,
        });
    }
    Ok(())
}

fn option_usize(config: &ComposeConfig, key: &str, default: usize) -> Result<usize> {
    config
        .format_options
        .get(key)
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| {
                    DatasetError::Validation(format!("random_pool option {key} must be a usize"))
                })
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

#[cfg(test)]
mod tests {
    #[test]
    fn authored_pool_names_match_serde_fields_and_aliases() {
        crate::dataset::loader::assert_authored_fields_match_serde::<super::PoolEntry>(
            super::super::authored_fields::POOL_FIELDS,
            &[],
        );
    }

    /// Same enforcement on the random_pool row model.
    #[test]
    fn row_type_literal_is_enforced_on_explicit_random_pool() {
        let err = PoolEntry::parse(
            serde_json::json!({"type": "single_turn", "text": "x"}),
            &"row 0",
        )
        .expect_err("a single_turn row must not parse as random_pool");
        assert!(err.to_string().contains("incompatible"), "{err}");
        PoolEntry::parse(
            serde_json::json!({"type": "random_pool", "text": "x"}),
            &"row 0",
        )
        .expect("matching literal");
    }

    use std::io::Write;
    use std::sync::Arc;

    use aiperf_core::model::exchange::TokenizerResult;
    use aiperf_core::rng::RngRoot;
    use aiperf_core::segment_store::SegmentStore;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::json;

    use super::*;
    use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};

    fn random_pool_registry() -> LoaderRegistry {
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(RandomPoolDatasetLoader),
                Arc::new(RandomPoolComposer),
            ))
            .unwrap();
        registry
    }

    #[tokio::test]
    async fn inline_object_raw_capture_shape_mismatch_is_a_validation_error() {
        // The Value visitor interprets a FIRST reserved raw-value key's string
        // as JSON; raw map capture retains the literal authored object keys.
        let input = br#"{"$serde_json::private::RawValue":"{\"queries\":[{\"text\":\"hello\"}]}"}"#;
        let error = RandomPoolDatasetLoader
            .load(&LoadConfig::new(DatasetSource::InlineObject(
                Bytes::from_static(input),
            )))
            .await
            .expect_err("different validation/raw shapes must fail closed without a panic");
        assert!(matches!(error, DatasetError::Validation(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("shape differs between validation and raw capture"),
            "{error}"
        );

        // This is shape agreement, not a blanket reserved-name prohibition:
        // the same literal name is a normal pool when it is not the first key.
        let literal = br#"{"queries":[{"text":"neighbor"}],"$serde_json::private::RawValue":[{"text":"literal"}]}"#;
        let rows = RandomPoolDatasetLoader
            .load(&LoadConfig::new(DatasetSource::InlineObject(
                Bytes::from_static(literal),
            )))
            .await
            .expect("ordinary named pools remain supported");
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[1].group_key.as_deref(),
            Some("$serde_json::private::RawValue")
        );
        assert_eq!(rows[1].value["text"], "literal");
    }

    #[tokio::test]
    async fn exact_inline_topology_keeps_plural_rows_and_named_pools_distinct() {
        let directory = tempfile::tempdir().unwrap();
        for field in ["texts", "images", "audios", "videos"] {
            let row = json!({field: ["hello"]});
            for count in [1, 2] {
                let values = vec![row.clone(); count];
                let text = values
                    .iter()
                    .map(Value::to_string)
                    .collect::<Vec<_>>()
                    .join("\n");
                let path = directory.path().join("rows.jsonl");
                std::fs::write(&path, &text).unwrap();
                for source in [
                    DatasetSource::Bytes(Bytes::from(text)),
                    DatasetSource::Inline(json!(values)),
                    DatasetSource::Path(path),
                ] {
                    let rows = RandomPoolDatasetLoader
                        .load(&LoadConfig::new(source))
                        .await
                        .unwrap();
                    assert_eq!(rows.len(), count, "{field} ordinary rows");
                    for loaded in rows {
                        assert_eq!(loaded.value, row);
                        assert_eq!(loaded.group_key.as_deref(), Some("<inline>"));
                    }
                }
            }
        }
        for name in [
            "queries", "text", "image", "audio", "video", "texts", "images", "audios", "videos",
        ] {
            let pools = json!({name: [{"text":"first"}, {"text":"second"}], "z_neighbor": [{"text":"neighbor"}]});
            let expected = RandomPoolDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Inline(pools.clone())))
                .await
                .unwrap();
            let actual = RandomPoolDatasetLoader
                .load(&LoadConfig::new(DatasetSource::InlineObject(Bytes::from(
                    pools.to_string(),
                ))))
                .await
                .unwrap();
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.value, expected.value);
                assert_eq!(actual.group_key, expected.group_key);
                assert!(actual.wire.is_some());
            }
        }
        // Order follows the authored object, never BTreeMap's key order; the
        // decoded view is not the authoritative wire for ignored wide fields.
        let text = r#"{"z":[{"text":"z","id":18446744073709551616}],"a":[{"text":"a","id":18446744073709551617}]}"#;
        let rows = RandomPoolDatasetLoader
            .load(&LoadConfig::new(DatasetSource::InlineObject(
                Bytes::from_static(text.as_bytes()),
            )))
            .await
            .unwrap();
        assert_eq!(rows[0].group_key.as_deref(), Some("z"));
        assert_eq!(rows[1].group_key.as_deref(), Some("a"));
        assert_eq!(
            rows[0].wire.as_deref().unwrap(),
            br#"{"text":"z","id":18446744073709551616}"#
        );
        assert_eq!(
            rows[1].wire.as_deref().unwrap(),
            br#"{"text":"a","id":18446744073709551617}"#
        );
        // The same bytes can be a valid ordinary row OR an invalid named-pool
        // map. The explicit topology, not a bytes heuristic, owns that choice.
        let ambiguous = Bytes::from_static(br#"{"texts":["hello"]}"#);
        assert!(
            RandomPoolDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Bytes(ambiguous.clone())))
                .await
                .is_ok()
        );
        assert!(
            RandomPoolDatasetLoader
                .load(&LoadConfig::new(DatasetSource::InlineObject(ambiguous)))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn positional_pool_rows_require_objects() {
        let directory = tempfile::tempdir().unwrap();
        for row in [
            json!(["random_pool", "hello"]),
            json!([null, "hello"]),
            json!([null, null, ["hello"]]),
            json!({"text": "hello"}),
        ] {
            let path = directory.path().join("pool.jsonl");
            std::fs::write(&path, format!("{row}\n")).unwrap();
            for (source, origin) in [
                (
                    DatasetSource::Inline(json!([row.clone()])),
                    "inline record 0",
                ),
                (
                    DatasetSource::Inline(json!({"queries": [row.clone()]})),
                    "/queries/0",
                ),
                (DatasetSource::Path(path.clone()), "pool.jsonl:1"),
                (
                    DatasetSource::Path(directory.path().to_owned()),
                    "pool.jsonl:1",
                ),
            ] {
                let result = random_pool_registry()
                    .build_dataset(
                        Some("random_pool"),
                        &LoadConfig::new(source),
                        &ComposeConfig::new("model", RngRoot::new(Some(7))),
                        &TiktokenTokenizer::builtin(),
                    )
                    .await;
                if row.is_object() {
                    assert!(result.is_ok(), "{result:?}");
                } else {
                    let error = result.unwrap_err().to_string();
                    assert!(
                        error.contains(&format!("{origin}: random_pool row must be a JSON object")),
                        "{error}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn positional_named_pool_groups_require_objects() {
        let directory = tempfile::tempdir().unwrap();
        for field in ["texts", "images", "audios", "videos"] {
            for contents in [json!([]), json!(["hello"])] {
                for is_object in [false, true] {
                    let group = if is_object {
                        json!({"name": "query", "contents": contents})
                    } else {
                        json!(["query", contents])
                    };
                    let control = if field == "texts" { "image" } else { "text" };
                    let row = json!({control: "control", field: [group]});
                    let path = directory.path().join("pool.jsonl");
                    std::fs::write(&path, format!("{row}\n")).unwrap();
                    for (source, origin) in [
                        (
                            DatasetSource::Inline(json!([row.clone()])),
                            "inline record 0",
                        ),
                        (
                            DatasetSource::Inline(json!({"queries": [row.clone()]})),
                            "/queries/0",
                        ),
                        (DatasetSource::Path(path.clone()), "pool.jsonl:1"),
                        (
                            DatasetSource::Path(directory.path().to_owned()),
                            "pool.jsonl:1",
                        ),
                    ] {
                        let result = RandomPoolDatasetLoader.load(&LoadConfig::new(source)).await;
                        if is_object {
                            assert!(result.is_ok(), "{row}: {result:?}");
                        } else {
                            let error = result.unwrap_err().to_string();
                            assert!(
                                error.contains(&format!(
                                    "{origin}: random_pool {field} entries must be strings or JSON objects"
                                )),
                                "{row}: {error}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn directory_probe_recurses_and_disqualifies_on_any_invalid_file() {
        // Oracle `_validate_path`: recursion reaches nested pools, one invalid
        // file anywhere disqualifies the directory, and at least one valid file
        // is required.
        let directory = tempfile::tempdir().unwrap();
        let probe = || DatasetProbe {
            value: None,
            path: Some(directory.path().to_path_buf()),
        };
        assert!(!RandomPoolDatasetLoader.can_load(&probe()));

        // A valid pool nested in a subdirectory counts.
        let nested = directory.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        std::fs::write(nested.join("deep.jsonl"), "{\"text\":\"deep\"}\n").unwrap();
        assert!(RandomPoolDatasetLoader.can_load(&probe()));

        // Files without a non-empty line neither qualify nor disqualify.
        std::fs::write(directory.path().join("blank.jsonl"), "\n  \n").unwrap();
        assert!(RandomPoolDatasetLoader.can_load(&probe()));

        // One invalid file anywhere disqualifies the whole directory, even
        // alongside valid ones.
        std::fs::write(directory.path().join("bad.jsonl"), "not json\n").unwrap();
        assert!(!RandomPoolDatasetLoader.can_load(&probe()));
        std::fs::remove_file(directory.path().join("bad.jsonl")).unwrap();
        std::fs::write(nested.join("bad.jsonl"), "{\"text\":123}\n").unwrap();
        assert!(!RandomPoolDatasetLoader.can_load(&probe()));
    }

    #[tokio::test]
    async fn multi_pool_directory_with_batch_size_refuses_like_the_oracle() {
        // The pinned oracle refuses named-pool batching, both in the loader and
        // at the CLI converter: a multi-pool directory with a non-unit batch
        // size is an error on both engines, never a flatten across pools.
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("a.jsonl"), "{\"text\":\"a\"}\n").unwrap();
        std::fs::write(directory.path().join("b.jsonl"), "{\"text\":\"b\"}\n").unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("text_batch_size".into(), Value::from(2));
        let error = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(DatasetSource::Path(directory.path().to_path_buf())),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect_err("named-pool batching must fail");
        assert!(error.to_string().contains("named pools"), "{error}");
    }

    #[tokio::test]
    async fn subdirectory_only_directory_load_declines_without_rows() {
        // Oracle-defect facet: the oracle detects this directory
        // recursively and then hangs on zero-turn conversations through its
        // non-recursive loader. Native detection matches the oracle; the
        // non-recursive native loader declines fail-closed instead.
        let directory = tempfile::tempdir().unwrap();
        let nested = directory.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        std::fs::write(nested.join("deep.jsonl"), "{\"text\":\"deep\"}\n").unwrap();
        let probe = DatasetProbe {
            value: None,
            path: Some(directory.path().to_path_buf()),
        };
        assert!(RandomPoolDatasetLoader.can_load(&probe));
        let error = RandomPoolDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(
                directory.path().to_path_buf(),
            )))
            .await
            .expect_err("a directory with no direct pool files carries no rows");
        assert!(error.to_string().contains("no rows"), "{error}");
    }

    #[tokio::test]
    async fn every_named_pool_contributes_and_sampling_reproduces() {
        let source = DatasetSource::Inline(json!({
            "queries": [{"text":"q1"},{"text":"q2"}],
            "images": [{"image":"https://example.com/1.png"}]
        }));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("num_conversations".into(), Value::from(3));
        let registry = random_pool_registry();
        let first = registry
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(source.clone()),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let second = registry
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(first.conversations(), second.conversations());
        assert_eq!(first.conversations().len(), 3);
        assert!(first.conversations().iter().all(|conversation| {
            let turn = &conversation.turns[0];
            turn.content
                .iter()
                .any(|group| group.kind == MediaKind::Text)
                && turn
                    .content
                    .iter()
                    .any(|group| group.kind == MediaKind::Image)
        }));
    }

    #[tokio::test]
    async fn inline_pool_names_can_be_modality_fields() {
        for name in ["text", "image", "audio", "video", "texts", "images"] {
            for with_neighbor in [false, true] {
                let mut source = json!({name: [{"text": "t1"}, {"text": "t2"}]});
                if with_neighbor {
                    source["b_pool"] = json!([{"text": "b1"}]);
                }
                let rows = RandomPoolDatasetLoader
                    .load(&LoadConfig::new(DatasetSource::Inline(source.clone())))
                    .await
                    .unwrap();
                let named = rows
                    .iter()
                    .filter(|row| row.group_key.as_deref() == Some(name))
                    .collect::<Vec<_>>();
                assert_eq!(named.len(), 2, "{source}");
                assert_eq!(named[0].value, json!({"text": "t1"}));
                assert_eq!(named[1].value, json!({"text": "t2"}));

                let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
                compose
                    .format_options
                    .insert("num_conversations".into(), Value::from(2));
                let dataset = random_pool_registry()
                    .build_dataset(
                        Some("random_pool"),
                        &LoadConfig::new(DatasetSource::Inline(source)),
                        &compose,
                        &TiktokenTokenizer::builtin(),
                    )
                    .await
                    .unwrap();
                assert_eq!(dataset.conversations().len(), 2);
                for conversation in dataset.conversations() {
                    let groups = &conversation.turns[0].content;
                    assert_eq!(groups.len(), if with_neighbor { 2 } else { 1 });
                    assert!(groups.iter().any(|group| group.name == name));
                    if with_neighbor {
                        assert!(groups.iter().any(|group| group.name == "b_pool"));
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn inline_modality_named_pools_reject_malformed_rows() {
        for name in ["text", "image"] {
            for row in [json!({"text": ["not a string"]}), json!({}), json!(42)] {
                let pools = json!({name: [row]});
                for source in [
                    DatasetSource::Inline(pools.clone()),
                    DatasetSource::InlineObject(Bytes::from(pools.to_string())),
                ] {
                    let error = RandomPoolDatasetLoader
                        .load(&LoadConfig::new(source))
                        .await
                        .unwrap_err();
                    assert!(error.to_string().contains(&format!("/{name}/0")), "{error}");
                }
            }
        }
    }

    #[test]
    fn native_pool_draws_retain_choice_and_text_first_order() {
        let root = RngRoot::new(Some(42));
        let mut rng = ConfiguredRandomGenerator::Rust(
            root.derive_generator("dataset.loader.random_pool.sampling"),
        );
        let mut reference: aiperf_core::rng::RustRandomGenerator =
            root.derive_generator("dataset.loader.random_pool.sampling");
        let entries = (0..5)
            .map(|index| {
                PoolEntry::parse(
                    json!({"text":format!("t{index}"),"image":format!("i{index}")}),
                    &"fixture",
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let pools = BTreeMap::from([("pool.jsonl".to_owned(), entries)]);
        let associated = sample_associated(&pools, 8, &mut rng);
        for groups in associated {
            let entry = reference.choice(&pools["pool.jsonl"]).unwrap();
            assert_eq!(
                groups[0].contents.iter().copied().collect::<Vec<_>>(),
                [entry.text.as_deref().unwrap()]
            );
            assert_eq!(
                groups[1].contents.iter().copied().collect::<Vec<_>>(),
                [entry.image.as_deref().unwrap()]
            );
        }
        let batches = BatchSizes {
            text: 3,
            image: 2,
            audio: 0,
            video: 0,
        };
        let sampled = sample_flattened(&pools, 8, batches, &mut rng).unwrap();
        let texts = pools["pool.jsonl"]
            .iter()
            .map(|entry| entry.text.clone().unwrap())
            .collect::<Vec<_>>();
        let images = pools["pool.jsonl"]
            .iter()
            .map(|entry| entry.image.clone().unwrap())
            .collect::<Vec<_>>();
        for groups in sampled {
            let expected_texts = (0..3)
                .map(|_| reference.choice(&texts).unwrap().as_str())
                .collect::<Vec<_>>();
            let expected_images = (0..2)
                .map(|_| reference.choice(&images).unwrap().as_str())
                .collect::<Vec<_>>();
            assert_eq!(groups[0].kind, MediaKind::Text);
            assert_eq!(
                groups[0].contents.iter().copied().collect::<Vec<_>>(),
                expected_texts
            );
            assert_eq!(groups[1].kind, MediaKind::Image);
            assert_eq!(
                groups[1].contents.iter().copied().collect::<Vec<_>>(),
                expected_images
            );
        }
    }

    #[test]
    fn python_flattened_draws_match_actual_oracle_batches() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../../contracts/dataset/v1/pool_goldens.json"
        ))
        .unwrap();
        for case in fixture["batch_cases"].as_array().unwrap() {
            let entries = case["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| PoolEntry::parse(row.clone(), &"oracle fixture").unwrap())
                .collect();
            let pools = BTreeMap::from([("pool.jsonl".to_owned(), entries)]);
            let options = &case["options"];
            let batches = BatchSizes {
                text: options["prompt_batch_size"].as_u64().unwrap() as usize,
                image: options["image_batch_size"].as_u64().unwrap_or(1) as usize,
                audio: options["audio_batch_size"].as_u64().unwrap_or(1) as usize,
                video: options["video_batch_size"].as_u64().unwrap_or(1) as usize,
            };
            let mut rng = ConfiguredRandomGenerator::Python(
                RngRoot::new(case["run_seed"].as_u64())
                    .derive_generator("dataset.loader.random_pool"),
            );
            let sampled = sample_flattened(&pools, 8, batches, &mut rng).unwrap();
            for (groups, expected) in sampled.iter().zip(case["turns"].as_array().unwrap()) {
                for (kind, key) in [
                    (MediaKind::Text, "texts"),
                    (MediaKind::Image, "images"),
                    (MediaKind::Audio, "audios"),
                    (MediaKind::Video, "videos"),
                ] {
                    let contents = groups
                        .iter()
                        .filter(|group| group.kind == kind)
                        .map(|group| &group.contents)
                        .collect::<Vec<_>>();
                    assert_eq!(
                        serde_json::to_value(contents).unwrap(),
                        expected[key],
                        "seed={} modality={key}",
                        case["run_seed"]
                    );
                }
            }
        }
    }

    /// The unbatched (associated) sampler against recorded oracle
    /// compositions. `cases` carries the exact per-conversation text and group
    /// names the pinned Python oracle produced for each seed, so this pins the
    /// draws themselves rather than a count of distinct entries: associated
    /// sampling draws every shard *with replacement*, which is why a distinct
    /// count would be a weaker, wrong-shaped expectation.
    ///
    /// The sampler must reproduce these byte-for-byte; borrowing the sampled
    /// text instead of copying it may not move a draw.
    #[test]
    fn python_associated_draws_match_actual_oracle_compositions() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../../contracts/dataset/v1/pool_goldens.json"
        ))
        .unwrap();
        let entries = fixture["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| PoolEntry::parse(row.clone(), &"oracle fixture").unwrap())
            .collect::<Vec<_>>();
        for case in fixture["cases"].as_array().unwrap() {
            let pools = BTreeMap::from([("pool.jsonl".to_owned(), entries.clone())]);
            let count = case["count"].as_u64().unwrap() as usize;
            let mut rng = ConfiguredRandomGenerator::Python(
                RngRoot::new(case["run_seed"].as_u64())
                    .derive_generator("dataset.loader.random_pool"),
            );
            let sampled = sample_associated(&pools, count, &mut rng);
            assert_eq!(sampled.len(), count, "seed={}", case["run_seed"]);
            let texts = sampled
                .iter()
                .map(|groups| {
                    groups
                        .iter()
                        .filter(|group| group.kind == MediaKind::Text)
                        .map(|group| group.contents.iter().cloned().collect::<Vec<_>>())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            assert_eq!(
                serde_json::to_value(&texts).unwrap(),
                case["texts"],
                "seed={} dataset_seed={}",
                case["run_seed"],
                case["dataset_seed"]
            );
            let names = sampled
                .iter()
                .map(|groups| groups.iter().map(|group| group.name).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            assert_eq!(
                serde_json::to_value(&names).unwrap(),
                case["names"],
                "seed={} dataset_seed={}",
                case["run_seed"],
                case["dataset_seed"]
            );
        }
    }

    #[test]
    fn singular_plural_collisions_preserve_nonempty_content() {
        for (single, plural, kind) in [
            ("text", "texts", MediaKind::Text),
            ("image", "images", MediaKind::Image),
            ("audio", "audios", MediaKind::Audio),
            ("video", "videos", MediaKind::Video),
        ] {
            for (singular, multiple) in [
                (json!("value"), json!([])),
                (json!(""), json!(["value"])),
                (Value::Null, json!(["value"])),
                (json!("value"), Value::Null),
            ] {
                let entry =
                    PoolEntry::parse(json!({single: singular, plural: multiple}), &"collision")
                        .unwrap();
                let groups = entry.groups(kind, "pool");
                assert_eq!(groups.len(), 1, "{single}/{plural}");
                assert_eq!(groups[0].name, "pool", "{single}/{plural}");
                assert_eq!(
                    groups[0]
                        .contents
                        .iter()
                        .map(String::as_str)
                        .collect::<Vec<_>>(),
                    ["value"],
                    "{single}/{plural}"
                );
                assert!(groups[0].uuids.is_empty(), "{single}/{plural}");
                assert!(entry.has_modality(kind));
            }
            for multiple in [json!(["other"]), json!([""]), json!([{"contents": []}])] {
                let error =
                    PoolEntry::parse(json!({single: "value", plural: multiple}), &"collision")
                        .unwrap_err();
                assert!(error.to_string().contains("mutually exclusive"));
            }
            assert!(PoolEntry::parse(json!({single: "", plural: []}), &"collision").is_err());
        }
    }

    #[test]
    fn empty_singular_does_not_enter_flattened_sampling_pool() {
        let entry =
            PoolEntry::parse(json!({"text": "", "texts": ["value"]}), &"collision").unwrap();
        let pools = BTreeMap::from([("pool".to_string(), vec![entry])]);
        let batches = BatchSizes {
            text: 2,
            image: 1,
            audio: 1,
            video: 1,
        };
        let root = RngRoot::new(Some(42));
        for mut rng in [
            ConfiguredRandomGenerator::Python(root.derive_generator("collision")),
            ConfiguredRandomGenerator::Rust(root.derive_generator("collision")),
        ] {
            let turns = sample_flattened(&pools, 2, batches, &mut rng).unwrap();
            for groups in turns {
                assert_eq!(groups.len(), 1);
                assert_eq!(
                    groups[0].contents.iter().copied().collect::<Vec<_>>(),
                    ["value", "value"]
                );
            }
        }
    }

    #[test]
    fn empty_singular_preserves_named_plural_metadata() {
        let entry = PoolEntry::parse(
            json!({"image": "", "images": [{
                "name": "pictures", "contents": ["one.png"], "uuids": ["cache-id"]
            }]}),
            &"collision",
        )
        .unwrap();
        let groups = entry.groups(MediaKind::Image, "pool");
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].name, "pictures");
        assert_eq!(groups[0].contents, ["one.png".to_string()].as_slice());
        assert_eq!(groups[0].uuids, ["cache-id".to_string()].as_slice());
        assert!(entry.carries_batch_metadata());
        let Some(Contents::Named(groups)) = entry.images else {
            panic!("named image metadata was discarded");
        };
        assert_eq!(groups[0].uuids, ["cache-id"]);
    }

    #[test]
    fn flattened_sampling_honors_each_present_modality_batch() {
        let entry = PoolEntry::parse(
            json!({
                "texts": ["alpha", "beta"],
                "images": ["one.png", "two.png"],
                "audios": ["one.wav"],
                "videos": ["one.mp4"]
            }),
            &"fixture",
        )
        .unwrap();
        let pools = BTreeMap::from([("<inline>".to_string(), vec![entry])]);
        let batches = BatchSizes {
            text: 3,
            image: 2,
            audio: 0,
            video: 1,
        };
        let root = RngRoot::new(Some(11));
        // Both backends are pinned explicitly: the python default draws image
        // first (oracle pool construction order), the opt-in rust backend
        // keeps its text-first order.
        let backends = [
            (
                ConfiguredRandomGenerator::Python(root.derive_generator("test")),
                [MediaKind::Image, MediaKind::Text],
                [2, 3],
            ),
            (
                ConfiguredRandomGenerator::Rust(root.derive_generator("test")),
                [MediaKind::Text, MediaKind::Image],
                [3, 2],
            ),
        ];
        for (mut rng, order, lengths) in backends {
            let sampled = sample_flattened(&pools, 2, batches, &mut rng).unwrap();
            for groups in sampled {
                assert_eq!(groups.len(), 3);
                assert_eq!(groups[0].kind, order[0]);
                assert_eq!(groups[0].contents.len(), lengths[0]);
                assert_eq!(groups[1].kind, order[1]);
                assert_eq!(groups[1].contents.len(), lengths[1]);
                assert_eq!(groups[2].kind, MediaKind::Video);
                assert_eq!(groups[2].contents.len(), 1);
            }
        }
    }

    #[test]
    fn zero_batch_suppresses_each_modality_independently() {
        let entry = PoolEntry::parse(
            json!({
                "text": "alpha",
                "image": "one.png",
                "audio": "one.wav",
                "video": "one.mp4"
            }),
            &"fixture",
        )
        .unwrap();
        let pools = BTreeMap::from([("<inline>".to_string(), vec![entry])]);

        for disabled in [
            MediaKind::Text,
            MediaKind::Image,
            MediaKind::Audio,
            MediaKind::Video,
        ] {
            let mut batches = BatchSizes {
                text: 1,
                image: 1,
                audio: 1,
                video: 1,
            };
            match disabled {
                MediaKind::Text => {
                    batches.text = 0;
                    batches.image = 2;
                }
                MediaKind::Image => {
                    batches.image = 0;
                    batches.text = 2;
                }
                MediaKind::Audio => {
                    batches.audio = 0;
                    batches.text = 2;
                }
                MediaKind::Video => {
                    batches.video = 0;
                    batches.text = 2;
                }
            }
            let mut rng = RngRoot::new(Some(11)).derive_generator("test");
            let groups = sample_flattened(&pools, 1, batches, &mut rng).unwrap();
            assert!(
                groups[0].iter().all(|group| group.kind != disabled),
                "{disabled:?} was not suppressed"
            );
        }
    }

    #[tokio::test]
    async fn real_jsonl_text_batch_reaches_composed_groups() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("pool.jsonl");
        let mut file = std::fs::File::create(&path).unwrap();
        writeln!(file, r#"{{"text":"alpha"}}"#).unwrap();
        writeln!(file, r#"{{"text":"beta"}}"#).unwrap();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("text_batch_size".into(), Value::from(3));

        let dataset = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(DatasetSource::Path(path)),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let groups = &dataset.conversations()[0].turns[0].content;
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].kind, MediaKind::Text);
        assert_eq!(groups[0].handles.len(), 3);
    }

    #[tokio::test]
    async fn absent_modality_zero_preserves_named_pool_association() {
        let source = DatasetSource::Inline(json!({
            "queries": [{"texts": [{"name": "query", "contents": ["q1"]}]}],
            "passages": [{"texts": [{"name": "passage", "contents": ["p1"]}]}]
        }));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("image_batch_size".into(), Value::from(0));

        let dataset = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let mut names = dataset.conversations()[0].turns[0]
            .content
            .iter()
            .map(|group| group.name.as_ref())
            .collect::<Vec<_>>();
        names.sort_unstable();
        assert_eq!(names, ["passage", "query"]);
    }

    #[tokio::test]
    async fn batching_rejects_lossy_pool_identity_and_empty_turns() {
        for (source, option) in [
            (
                json!({"queries": [{"text": "q"}], "passages": [{"text": "p"}]}),
                ("text_batch_size", 2),
            ),
            (
                json!([{"texts": [{"name": "query", "contents": ["q"]}]}]),
                ("text_batch_size", 2),
            ),
            (
                json!([{"images": [{"name": "", "contents": ["one.png"], "uuids": ["cache-a"]}]}]),
                ("image_batch_size", 2),
            ),
        ] {
            let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
            compose
                .format_options
                .insert(option.0.into(), Value::from(option.1));
            let error = random_pool_registry()
                .build_dataset(
                    Some("random_pool"),
                    &LoadConfig::new(DatasetSource::Inline(source)),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .expect_err("lossy batching must fail");
            assert!(
                error.to_string().contains("metadata") || error.to_string().contains("pools"),
                "{error}"
            );
        }

        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("text_batch_size".into(), Value::from(0));
        let error = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(DatasetSource::Inline(json!([{"text": "q"}]))),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect_err("all-zero present modalities must fail");
        assert!(
            error.to_string().contains("turns with no content"),
            "{error}"
        );
    }

    #[test]
    fn flattened_gate_counts_only_nonempty_flat_pools() {
        // A named group with empty contents makes the entry carry the
        // modality without contributing to its flat pool; the oracle gates on
        // the built pools and refuses rather than emitting content-less turns.
        let entry = PoolEntry::parse(
            json!({"texts": [{"contents": []}], "image": "one.png"}),
            &"fixture",
        )
        .unwrap();
        let pools = BTreeMap::from([("<inline>".to_string(), vec![entry])]);
        let batches = BatchSizes {
            text: 1,
            image: 0,
            audio: 1,
            video: 1,
        };
        let mut rng = RngRoot::new(Some(11)).derive_generator("test");
        let error = sample_flattened(&pools, 1, batches, &mut rng)
            .expect_err("empty flat pools with zeroed batches must fail");
        assert!(
            error.to_string().contains("turns with no content"),
            "{error}"
        );
    }

    /// The unbatched path must keep an authored image cache UUID all
    /// the way into the materialized endpoint request.
    #[tokio::test]
    async fn unbatched_image_uuids_reach_the_composed_turn_and_request() {
        let source = DatasetSource::Inline(json!([{
            "images": [{
                "name": "",
                "contents": ["data:image/png;base64,AA=="],
                "uuids": ["cache-a"]
            }]
        }]));
        let compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        let dataset = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        let image = turn
            .content
            .iter()
            .find(|group| group.kind == MediaKind::Image)
            .expect("composed turn keeps the image group");
        assert_eq!(image.uuids.as_slice(), ["cache-a"]);
        let resolved =
            crate::dataset::request::resolve_turn(dataset.segments().as_ref(), turn).unwrap();
        assert_eq!(resolved.images.len(), 1);
        assert_eq!(resolved.images[0].uuids, ["cache-a"]);
        assert_eq!(resolved.images[0].contents.len(), 1);
    }

    /// Control: an image group with no authored UUIDs stays UUID-free.
    #[tokio::test]
    async fn unbatched_images_without_uuids_keep_empty_cache_ids() {
        let source = DatasetSource::Inline(json!([{
            "images": [{"name": "", "contents": ["data:image/png;base64,AA=="]}]
        }]));
        let compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        let dataset = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        let image = turn
            .content
            .iter()
            .find(|group| group.kind == MediaKind::Image)
            .expect("composed turn keeps the image group");
        assert!(image.uuids.is_empty());
        let resolved =
            crate::dataset::request::resolve_turn(dataset.segments().as_ref(), turn).unwrap();
        assert!(resolved.images[0].uuids.is_empty());
    }

    /// Control: batching still refuses uuid-carrying entries instead of
    /// flattening the association away.
    #[tokio::test]
    async fn batched_image_uuids_are_refused_rather_than_dropped() {
        let source = DatasetSource::Inline(json!([{
            "images": [{
                "name": "",
                "contents": ["data:image/png;base64,AA=="],
                "uuids": ["cache-a"]
            }]
        }]));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("image_batch_size".into(), Value::from(2));
        let error = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect_err("batching must not discard image UUIDs");
        assert!(error.to_string().contains("image UUID metadata"), "{error}");
    }

    /// Omitting `contents` is legal only because `uuids`
    /// supplies the content. A group that authors neither key is refused at
    /// load instead of becoming a silently skipped empty group, so the
    /// relaxation is the UUID-only reference, not a general "contents may be
    /// missing" rule.
    #[test]
    fn group_with_neither_contents_nor_uuids_is_refused() {
        for field in ["texts", "images", "audios", "videos"] {
            let error = PoolEntry::parse(json!({field: [{"name": "pets"}]}), &"row 0")
                .expect_err("a group with no contents and no uuids must fail closed");
            assert!(
                error
                    .to_string()
                    .contains("groups require `contents` or `uuids`"),
                "{error}"
            );
        }
        // Both accepted group forms carry a real row through: a UUID-only
        // cache reference counts as content because its uuids are non-empty,
        // and an explicit empty group is fine alongside a real modality.
        PoolEntry::parse(
            json!({"images": [{"name": "pets", "uuids": ["cache-a"]}]}),
            &"row 0",
        )
        .expect("a UUID-only image group populates the row");
        PoolEntry::parse(
            json!({
                "text": "hello",
                "images": [{"name": "pets", "contents": []}],
            }),
            &"row 0",
        )
        .expect("an explicit empty group is accepted beside a real modality");
        // The row-level rule still applies: a row whose only content is an
        // empty group has no modality, so it is refused. An empty group is
        // legal; a row containing nothing else is not.
        let error = PoolEntry::parse(
            json!({"images": [{"name": "pets", "contents": []}]}),
            &"row 0",
        )
        .expect_err("a row with only an empty group has no modality");
        assert!(
            error.to_string().contains("requires at least one modality"),
            "{error}"
        );
        // A bare string entry is not a group and stays accepted.
        PoolEntry::parse(json!({"images": ["one.png"]}), &"row 0").expect("string entries");
    }

    /// A UUID-only image group is a cache reference: the oracle normalizes
    /// omitted contents to empty strings, and the native path must keep the
    /// UUIDs with empty content slots through composition and materialization.
    #[tokio::test]
    async fn uuid_only_image_group_normalizes_to_empty_contents() {
        // The advertised form omits `contents` entirely; the explicit empty
        // list is the same authoring intent and both must normalize.
        for group in [
            json!({"name": "", "uuids": ["cache-a", "cache-b"]}),
            json!({"name": "", "contents": [], "uuids": ["cache-a", "cache-b"]}),
        ] {
            let source = DatasetSource::Inline(json!([{"images": [group]}]));
            let compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
            let dataset = random_pool_registry()
                .build_dataset(
                    Some("random_pool"),
                    &LoadConfig::new(source),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap();
            let turn = &dataset.conversations()[0].turns[0];
            let image = turn
                .content
                .iter()
                .find(|group| group.kind == MediaKind::Image)
                .expect("composed turn keeps the image group");
            assert_eq!(image.handles.len(), 2);
            assert_eq!(image.uuids.as_slice(), ["cache-a", "cache-b"]);
            let resolved =
                crate::dataset::request::resolve_turn(dataset.segments().as_ref(), turn).unwrap();
            assert_eq!(resolved.images[0].uuids, ["cache-a", "cache-b"]);
            assert_eq!(resolved.images[0].contents, ["", ""]);
        }
    }

    /// The UUID-only exemption must not widen to ordinary
    /// empty media. An empty content on a group without `uuids` is a malformed
    /// path and still fails at load. The oracle raises for singular media
    /// (`open_image("")`); it returns embedded named groups unchanged, so
    /// native is deliberately stricter for that second form.
    /// The media-read failure is an `Io` error whose cause names the file.
    ///
    /// `DatasetError::Io` renders only the class label on purpose
    /// (`io_conversion_renders_the_message_once`): the cause stays
    /// reachable through `Error::source()` instead of being printed twice. The
    /// media resolver puts the path in that cause, so the assertion follows the
    /// cause rather than the `Display` string.
    fn assert_media_read_failure(error: &crate::dataset::error::DatasetError) {
        let source = std::error::Error::source(error).expect("the io::Error must remain the cause");
        let io = source
            .downcast_ref::<std::io::Error>()
            .expect("the cause must be the media read's std::io::Error");
        assert!(io.to_string().contains("failed to read media file"), "{io}");
    }

    #[tokio::test]
    async fn empty_media_without_uuids_still_fails_to_resolve() {
        for source in [
            json!([{"text": "q", "image": ""}]),
            json!([{"text": "q", "images": [{"name": "", "contents": [""]}]}]),
        ] {
            let compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
            let error = random_pool_registry()
                .build_dataset(
                    Some("random_pool"),
                    &LoadConfig::new(DatasetSource::Inline(source)),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .expect_err("an empty path without uuids must fail closed");
            assert_media_read_failure(&error);
        }
    }

    /// The same empty string is refused on the batched path,
    /// so a flat pool cannot silently carry a missing image and under-fill a
    /// batch where the oracle would have failed.
    #[tokio::test]
    async fn batched_empty_media_without_uuids_still_fails_to_resolve() {
        // One authored empty image and a batch of two: every draw from the
        // flattened pool is the empty string, so the failure is deterministic
        // rather than dependent on which entry the sampler picks.
        let source = DatasetSource::Inline(json!([{"text": "t", "image": ""}]));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("image_batch_size".into(), Value::from(2));
        let error = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect_err("a batched empty path must fail closed");
        assert_media_read_failure(&error);
    }

    #[test]
    fn image_uuid_alignment_must_match_contents() {
        let error = PoolEntry::parse(
            json!({"images": [{"contents": ["a.png", "b.png"], "uuids": ["cache-a"]}]}),
            &"row 0",
        )
        .expect_err("misaligned uuids must fail closed");
        assert!(
            error.to_string().contains("must match contents length"),
            "{error}"
        );
    }

    #[test]
    fn empty_image_uuid_is_refused() {
        let error = PoolEntry::parse(
            json!({"images": [{"contents": ["a.png"], "uuids": [""]}]}),
            &"row 0",
        )
        .expect_err("an empty uuid must fail closed");
        assert!(
            error.to_string().contains("must not contain empty strings"),
            "{error}"
        );
    }

    /// Tokenizer that records every `encode` payload it is asked for.
    struct RecordingTokenizer<'a> {
        inner: &'a dyn TextTokenizer,
        encoded: std::sync::Mutex<Vec<String>>,
    }

    impl RecordingTokenizer<'_> {
        fn encoded(&self) -> Vec<String> {
            self.encoded.lock().expect("recording tokenizer").clone()
        }
    }

    impl TextTokenizer for RecordingTokenizer<'_> {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            self.encoded
                .lock()
                .expect("recording tokenizer")
                .push(text.to_owned());
            self.inner.encode(text)
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            self.inner.decode(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }
    }

    #[tokio::test]
    async fn directory_pools_encode_each_distinct_text_once() {
        // Production shape: 300 rows split across three shard files, each row
        // carrying two texts, sampled into 300 conversations. Associated
        // sampling draws one entry from each shard pool per conversation, so
        // the build interns 300 * 3 * 2 = 1800 text values even though only a
        // few hundred payloads are distinct.
        let directory = tempfile::tempdir().unwrap();
        let shard_rows = 100;
        for shard in 0..3 {
            let path = directory.path().join(format!("shard-{shard:02}.jsonl"));
            let mut file = std::fs::File::create(&path).unwrap();
            for local in 0..shard_rows {
                let row = local + shard * shard_rows;
                writeln!(
                    file,
                    r#"{{"type":"random_pool","texts":["row {row:04} alpha","row {row:04} beta"]}}"#
                )
                .unwrap();
            }
        }
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(0x5EED)));
        compose
            .format_options
            .insert("num_conversations".into(), Value::from(300));
        let inner = TiktokenTokenizer::builtin();
        let recording = RecordingTokenizer {
            inner: &inner,
            encoded: std::sync::Mutex::new(Vec::new()),
        };
        let dataset = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(DatasetSource::Path(directory.path().to_owned())),
                &compose,
                &recording,
            )
            .await
            .unwrap();
        let interned: usize = dataset
            .conversations()
            .iter()
            .map(|conversation| {
                conversation.turns[0]
                    .content
                    .iter()
                    .map(|group| group.handles.len())
                    .sum::<usize>()
            })
            .sum();
        let encoded = recording.encoded();
        let distinct = encoded
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len();
        println!(
            "random_pool interned_text_values={interned} encode_calls={} distinct_texts={distinct}",
            encoded.len()
        );
        assert_eq!(interned, 1800, "the production fixture interns 1800 texts");
        // The property under test: the memo collapses the 1800 interned texts
        // to one encode per distinct payload. Without it this would be 1800.
        // `distinct < interned` is deliberately not asserted as evidence: each
        // shard is sampled with replacement, so how many of the fixture's 600
        // authored payloads are actually drawn is fixture shape, not the memo.
        assert_eq!(
            encoded.len(),
            distinct,
            "every distinct payload is encoded exactly once"
        );
    }

    #[tokio::test]
    async fn distinct_pooled_texts_are_encoded_once_and_stay_distinct() {
        // Each pool contributes its entry's whole `texts` array to every
        // conversation, so "alpha" is sampled once per pool per conversation
        // while "beta" and the long variant are not. Four conversations intern
        // sixteen text values, but only three are distinct.
        let source = json!({
            "left": [{"texts": ["alpha", "beta"]}],
            "right": [{"texts": ["alpha", "alpha alpha alpha"]}]
        });
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose
            .format_options
            .insert("num_conversations".into(), Value::from(4));
        let inner = TiktokenTokenizer::builtin();
        let recording = RecordingTokenizer {
            inner: &inner,
            encoded: std::sync::Mutex::new(Vec::new()),
        };
        let dataset = random_pool_registry()
            .build_dataset(
                Some("random_pool"),
                &LoadConfig::new(DatasetSource::Inline(source)),
                &compose,
                &recording,
            )
            .await
            .unwrap();

        // A shared memo entry would either re-encode a text or conflate two
        // distinct ones. Both show up here: the multiset of encode calls must
        // be exactly the distinct payloads, and the long variant is a memo key
        // collision probe because its token count differs from "alpha"'s while
        // sharing a long prefix with it.
        let mut encoded = recording.encoded();
        encoded.sort_unstable();
        let mut expected = vec![
            "alpha".to_owned(),
            "alpha alpha alpha".to_owned(),
            "beta".to_owned(),
        ];
        expected.sort_unstable();
        assert_eq!(encoded, expected, "one encode per distinct text");
        let alpha_len = inner.encode("alpha").unwrap().len() as u64;
        let beta_len = inner.encode("beta").unwrap().len() as u64;
        let long_len = inner.encode("alpha alpha alpha").unwrap().len() as u64;
        assert_ne!(
            alpha_len, long_len,
            "collision probe needs distinct lengths"
        );

        let mut alpha_handles = Vec::new();
        for conversation in dataset.conversations() {
            let turn = &conversation.turns[0];
            let text_groups = turn
                .content
                .iter()
                .filter(|group| group.kind == MediaKind::Text)
                .collect::<Vec<_>>();
            assert_eq!(text_groups.len(), 2, "one text group per pool");
            let left = &text_groups[0].handles;
            let right = &text_groups[1].handles;
            assert_eq!(left.len(), 2);
            assert_eq!(right.len(), 2);
            // The same authored text sampled from either pool resolves to one
            // content-addressed handle; the other texts stay distinct.
            assert_eq!(left[0], right[0], "repeated text must share a handle");
            assert_ne!(left[0], left[1]);
            assert_ne!(right[0], right[1]);
            assert_ne!(left[1], right[1]);
            alpha_handles.push((left[0], right[0]));
            assert_eq!(
                turn.input_tokens,
                Some(2 * alpha_len + beta_len + long_len),
                "memoized counts must sum exactly as the repeated encodes did"
            );
        }
        assert!(
            alpha_handles.windows(2).all(|pair| pair[0] == pair[1]),
            "every conversation interning the same bytes must see the same handle"
        );
    }

    #[test]
    fn text_length_memo_does_not_collide_distinct_payloads() {
        let inner = TiktokenTokenizer::builtin();
        let recording = RecordingTokenizer {
            inner: &inner,
            encoded: std::sync::Mutex::new(Vec::new()),
        };
        let mut segments = LayeredSegmentBuilder::new();
        let mut memo = TextLengthMemo::default();
        let alpha = memo.intern("alpha", &recording, &mut segments).unwrap();
        let padded = memo.intern("alpha ", &recording, &mut segments).unwrap();
        let long = memo
            .intern("alpha alpha alpha", &recording, &mut segments)
            .unwrap();
        // Repeats resolve from the memo without another encode.
        assert_eq!(
            memo.intern("alpha", &recording, &mut segments)
                .unwrap()
                .length,
            alpha.length
        );
        assert_eq!(
            memo.intern("alpha alpha alpha", &recording, &mut segments)
                .unwrap()
                .length,
            long.length
        );
        assert_eq!(
            recording.encoded(),
            vec!["alpha", "alpha ", "alpha alpha alpha"],
            "distinct payloads must never share a memo entry"
        );
        assert_ne!(
            alpha.length, long.length,
            "a conflated key would reuse the wrong length"
        );
        assert_eq!(padded.length, inner.encode("alpha ").unwrap().len() as u32);
    }

    #[test]
    fn text_length_memo_falls_through_when_capped() {
        let inner = TiktokenTokenizer::builtin();
        let recording = RecordingTokenizer {
            inner: &inner,
            encoded: std::sync::Mutex::new(Vec::new()),
        };
        let mut segments = LayeredSegmentBuilder::new();
        let dummy = segments.intern_text_str("user", "x", 1).unwrap();
        let fillers: Vec<String> = (0..MAX_TEXT_LENGTH_MEMO_ENTRIES)
            .map(|index| format!("filler-{index}"))
            .collect();
        let mut memo = TextLengthMemo {
            entries: fillers
                .iter()
                .map(|filler| {
                    (
                        filler.as_str(),
                        TextMemo {
                            length: 1,
                            handle: dummy,
                        },
                    )
                })
                .collect(),
        };
        let memoized = memo.intern("alpha", &recording, &mut segments).unwrap();
        assert_eq!(
            memoized.length,
            inner.encode("alpha").unwrap().len() as u32,
            "a capped memo still returns the encoded length"
        );
        assert_eq!(
            memo.entries.len(),
            MAX_TEXT_LENGTH_MEMO_ENTRIES,
            "a capped memo must not grow"
        );
        // Past the bound the text is encoded every time rather than cached, and
        // the repeat must resolve to the same content-addressed handle without
        // growing the memo.
        let repeat = memo.intern("alpha", &recording, &mut segments).unwrap();
        assert_eq!(repeat.length, memoized.length);
        assert_eq!(
            repeat.handle, memoized.handle,
            "a capped memo must re-intern the same text to the same handle"
        );
        assert_eq!(
            memo.entries.len(),
            MAX_TEXT_LENGTH_MEMO_ENTRIES,
            "a capped memo must not grow on a repeat either"
        );
        assert_eq!(recording.encoded(), vec!["alpha", "alpha"]);
        // Resolve the handle the capped path returned. Without this the test
        // would pass even if a full memo handed back an unrelated segment.
        let store = segments.freeze().unwrap();
        let node = store
            .node(memoized.handle)
            .expect("the capped handle must resolve in the store");
        assert_eq!(
            node.role(),
            Some("user"),
            "the capped intern keeps its role"
        );
        assert_eq!(
            node.token_count(),
            Some(memoized.length as usize),
            "the resolved node carries the length the memo reported"
        );
        assert_eq!(
            store
                .bytes(node.bytes.expect("a text node carries its payload"))
                .unwrap(),
            b"alpha",
            "the capped handle must address the interned text, not another node"
        );
    }

    /// The bound must clear a real pool: a corpus with more distinct texts than the bound
    /// pays a full encode for every draw of every text past it, which is exactly
    /// the cost the memo exists to remove.
    #[test]
    fn text_length_memo_retains_past_the_former_entry_cap() {
        let inner = TiktokenTokenizer::builtin();
        let recording = RecordingTokenizer {
            inner: &inner,
            encoded: std::sync::Mutex::new(Vec::new()),
        };
        let mut segments = LayeredSegmentBuilder::new();
        let dummy = segments.intern_text_str("user", "x", 1).unwrap();
        // Fill past 8 192 entries with texts that are never looked
        // up again, then memoize one text beyond it.
        let fillers: Vec<String> = (0..8_192).map(|index| format!("filler-{index}")).collect();
        let mut memo = TextLengthMemo::default();
        for filler in &fillers {
            memo.entries.insert(
                filler.as_str(),
                TextMemo {
                    length: 1,
                    handle: dummy,
                },
            );
        }
        let late = memo.intern("late text", &recording, &mut segments).unwrap();
        assert_eq!(
            memo.intern("late text", &recording, &mut segments)
                .unwrap()
                .length,
            late.length,
            "a text past 8 192 entries must be served from the memo"
        );
        assert_eq!(
            recording.encoded(),
            vec!["late text"],
            "a text past 8 192 entries must be encoded once, not once per draw"
        );
    }

    #[test]
    fn text_length_memo_key_is_the_whole_payload() {
        let inner = TiktokenTokenizer::builtin();
        let recording = RecordingTokenizer {
            inner: &inner,
            encoded: std::sync::Mutex::new(Vec::new()),
        };
        let mut segments = LayeredSegmentBuilder::new();
        let mut memo = TextLengthMemo::default();
        // Same prefix, more tokens: a truncated or hashed key would conflate
        // these, and the second lookup would reuse the first length.
        let short = memo.intern("alpha", &recording, &mut segments).unwrap();
        let longer = memo
            .intern("alpha alpha", &recording, &mut segments)
            .unwrap();
        assert_ne!(short.length, longer.length);
        assert_eq!(recording.encoded(), vec!["alpha", "alpha alpha"]);
    }
}
