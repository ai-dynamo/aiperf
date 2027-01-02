// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset loader registry and `load -> compose -> store` orchestration.

use std::any::TypeId;
use std::collections::HashMap;
use std::sync::Arc;

use crate::dataset::dataset::Dataset;
use crate::dataset::dataset_timing::{ArenaCounts, DatasetLoadTimingRecorder};
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::{
    DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow, parquet, probe_source,
    trace_source_label,
};
use crate::dataset::model::Conversation;
use crate::dataset::runtime_dataset::DatasetOrigin;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::registry::registry_option::RegistryCapabilityProjection;
use aiperf_core::registry::registry_option::RegistryCategory;
use aiperf_core::registry::registry_option::RegistryComponentId;
use aiperf_core::registry::registry_option::RegistrySubject;
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
use serde_json::Value;

use crate::dataset::loaders::compose::{
    ComposeConfig, Composer, SessionIdGenerator, apply_common_contexts,
};
use crate::dataset::loaders::synthetic::{SyntheticComposer, SyntheticDatasetLoader};

fn resident_segment_builder() -> Result<LayeredSegmentBuilder> {
    // Pack resident bytes densely; overlays keep the smaller default growth unit.
    Ok(LayeredSegmentBuilder::with_chunk_target(
        aiperf_core::segment_store::layered::MAX_CHUNK_BYTES,
    )?)
}

/// Rows a conversation-capped streaming build reads per window.
///
/// The build stops as soon as the composer has produced the requested
/// conversations, so this only bounds how many rows are in flight at once. A
/// streaming loader may cap its own page below this (the Hugging Face `/rows`
/// reader uses 100), which is why the loop stops on an *empty* batch rather
/// than a short one.
const STREAMING_CONVERSATION_WINDOW: usize = 256;

/// Reject local Parquet input for a format whose loader cannot read it.
///
/// The oracle validates this at config resolution
/// (`config/dataset/resolver.py:200`), before any format-specific reader opens
/// the file as text, so a format that cannot read Parquet names the remedy
/// instead of reporting a JSON parse error.
fn check_parquet_input(
    registration: &DatasetFormatRegistration,
    source: &DatasetSource,
) -> Result<()> {
    let DatasetSource::Path(path) = source else {
        return Ok(());
    };
    if !parquet::is_parquet_input(path)? {
        return Ok(());
    }
    parquet::require_parquet_reader(
        &registration.name,
        registration.loader.reads_parquet(),
        registration.loader.reads_parquet_directories(),
        path.is_dir(),
    )
}

/// Drop every row cap a filtering loader must not see.
///
/// `LoadConfig::max_rows` is the compose bound, but a Hugging Face source
/// carries its own `max_rows` that the loader reads as the fetch bound
/// (`crate::dataset::huggingface::load_public_rows`). Both copies are set from
/// the same authored value, so clearing only the compose field leaves the
/// fetch truncated at the cap before the loader's filter runs — the filter
/// then drops rows the cap already excluded and the load returns fewer rows
/// than the author asked for. A filtering loader needs the whole source, so
/// both copies are cleared together.
fn clear_row_cap_for_filtering_loader(config: &mut LoadConfig) {
    config.max_rows = None;
    if let DatasetSource::HuggingFace { max_rows, .. } = &mut config.source {
        *max_rows = None;
    }
}

/// One paired loader/composer plugin registration.
#[derive(Clone)]
pub struct DatasetFormatRegistration {
    /// Stable format name.
    pub name: String,
    /// Pure parser/fetcher.
    pub loader: Arc<dyn DatasetLoader>,
    /// Format-specific canonical composer.
    pub composer: Arc<dyn Composer>,
}

impl DatasetFormatRegistration {
    /// Pair one loader with its composer, taking the format name from the loader.
    pub fn new(loader: Arc<dyn DatasetLoader>, composer: Arc<dyn Composer>) -> Self {
        Self {
            name: loader.name().to_string(),
            loader,
            composer,
        }
    }
}

/// Ordered registry used for explicit format lookup and structural auto-detection.
#[derive(Clone, Default)]
pub struct LoaderRegistry {
    formats: Vec<DatasetFormatRegistration>,
    by_name: HashMap<RegistryId, usize>,
}

impl LoaderRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a registry holding only this crate's core loader bundle.
    pub fn with_core_formats() -> Result<Self> {
        let mut registry = Self::new();
        registry.register_core_formats()?;
        Ok(registry)
    }

    /// Register this crate's core loader bundle into an existing registry.
    ///
    /// Seams that only need the core loader bundle use this; a composition
    /// root that needs the complete stock set uses
    /// [`Self::register_builtin_formats`].
    pub fn register_core_formats(&mut self) -> Result<()> {
        crate::dataset::loaders::BuiltinDatasetFormats::apply(self)
    }

    /// Create a registry holding every built-in dataset format.
    pub fn with_builtin_formats() -> Result<Self> {
        let mut registry = Self::new();
        registry.register_builtin_formats()?;
        Ok(registry)
    }

    /// Register the stock built-in dataset-format selection into an existing
    /// registry.
    ///
    /// The stock set is five independently selectable bundles — core loaders,
    /// ASR, Baseten trace, Exgentic, and the public/benchmark formats — and
    /// this is the one stock selection every stock composition path applies;
    /// core-only seams use `register_core_formats`. The selected
    /// declarations are applied in one pass so they keep the single global
    /// `registration_order` sequence detection, listing, and diagnostics read;
    /// applying the bundles one at a time would append each bundle's formats in
    /// application order instead. A linked declaration whose bundle is not
    /// selected here stays unavailable. Selection does not link: composition
    /// roots call the single link point `aiperf_workloads::dataset::link()`,
    /// which anchors every stock bundle module.
    pub fn register_builtin_formats(&mut self) -> Result<()> {
        let bundle_type_ids = [
            crate::dataset::loaders::builtin_dataset_formats_bundle_type_id(),
            crate::dataset::asr::builtin_asr_dataset_formats_bundle_type_id(),
            crate::dataset::baseten::builtin_baseten_dataset_formats_bundle_type_id(),
            crate::dataset::exgentic::builtin_exgentic_dataset_formats_bundle_type_id(),
            crate::dataset::public_formats::builtin_public_dataset_formats_bundle_type_id(),
        ];
        super::declaration::apply_dataset_format_bundles(self, &bundle_type_ids)
    }

    /// Register a format; duplicate normalized names are rejected.
    pub fn register(&mut self, registration: DatasetFormatRegistration) -> Result<()> {
        let id = RegistryId::new(&registration.name).map_err(|_| {
            DatasetError::Validation("dataset format registration name cannot be empty".into())
        })?;
        if self.by_name.contains_key(&id) {
            return Err(DatasetError::Validation(format!(
                "duplicate dataset loader registration {:?}",
                registration.name
            )));
        }
        if !registration.loader.row_cap_applies_before_compose()
            && registration.loader.row_cap_bounds_source_read()
        {
            return Err(DatasetError::Validation(format!(
                "dataset format '{}' cannot cap source reads when its composer owns the bound",
                registration.name
            )));
        }
        self.by_name.insert(id, self.formats.len());
        self.formats.push(registration);
        Ok(())
    }

    /// Register a format declaration after verifying its declared identity.
    pub fn register_declared(
        &mut self,
        declared_id: &str,
        registration: DatasetFormatRegistration,
    ) -> Result<()> {
        let declared_id = RegistryId::new(declared_id).map_err(|_| {
            DatasetError::Validation("dataset format declaration ID cannot be empty".into())
        })?;
        let registration_id = RegistryId::new(&registration.name).map_err(|_| {
            DatasetError::Validation("dataset format registration name cannot be empty".into())
        })?;
        if declared_id != registration_id {
            return Err(DatasetError::Validation(format!(
                "dataset format declaration {declared_id:?} does not match registration {:?}",
                registration.name
            )));
        }
        self.register(registration)
    }

    /// Resolve an explicitly selected format with dash/underscore-insensitive matching.
    pub fn get(&self, name: &str) -> Result<&DatasetFormatRegistration> {
        let normalized = RegistryId::new(name)
            .map_err(|_| DatasetError::LoaderNotFound(format!("format {name:?}")))?;
        self.by_name
            .get(normalized.as_str())
            .map(|index| &self.formats[*index])
            .ok_or_else(|| self.unknown_format_error(name))
    }

    /// An unrecognized explicit format names every registered
    /// format and suggests the closest one, mirroring the oracle's
    /// suggestion-plus-known-list UX (oracle config/config.py:917-952).
    fn unknown_format_error(&self, name: &str) -> DatasetError {
        let names = self.registered_format_names();
        let suggestion = aiperf_core::fsio::text::closest_match(name, names.iter().copied())
            .map_or_else(String::new, |candidate| {
                format!("; did you mean {candidate:?}?")
            });
        DatasetError::LoaderNotFound(format!(
            "format {name:?}; valid formats: {}{suggestion}",
            names.join(", ")
        ))
    }

    /// Every registered format name, sorted for deterministic diagnostics.
    fn registered_format_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self
            .formats
            .iter()
            .map(|registration| registration.name.as_str())
            .collect();
        names.sort_unstable();
        names
    }

    /// Resolve a compatible row-level format hint before structural detection.
    ///
    /// `source_label` is a **display** label: it is interpolated into the
    /// detection errors below, so it must be credential-free. Pass
    /// [`DatasetSource::redacted_label`](crate::dataset::DatasetSource::redacted_label),
    /// never a raw [`DatasetSource::label`](crate::dataset::DatasetSource::label),
    /// which returns a remote URL verbatim.
    pub fn detect(
        &self,
        probe: &DatasetProbe,
        source_label: &str,
    ) -> Result<&DatasetFormatRegistration> {
        // A Parquet probe carries both the path and the first record. The
        // oracle's `_detect_type` gives schema-only loaders first refusal from
        // the path alone, before any row is read, so `baseten_trace` claims its
        // capture instead of racing a row-shaped format. Only an unambiguous
        // path-only claim short-circuits; otherwise detection continues with
        // the record.
        if probe.value.is_some()
            && let Some(path) = probe.path.as_deref()
            && parquet::is_parquet_input(path)?
        {
            let path_only = DatasetProbe {
                value: None,
                path: probe.path.clone(),
            };
            let claimed: Vec<_> = self
                .formats
                .iter()
                .filter(|registration| registration.loader.can_load(&path_only))
                .collect();
            if let [registration] = claimed.as_slice() {
                return Ok(*registration);
            }
        }
        if let Some(name) = probe
            .value
            .as_ref()
            .and_then(|value| value.get("type"))
            .and_then(Value::as_str)
            && let Ok(registration) = self.get(name)
        {
            if registration.loader.can_load(probe) {
                return Ok(registration);
            }
            return Err(DatasetError::Validation(format!(
                "{source_label}: explicit type field {name:?} is incompatible with dataset loader {:?}; specify the dataset format explicitly (--custom-dataset-type or the Config `format:` field)",
                registration.name
            )));
        }
        // Unknown type values can belong to a format's own schema (e.g. Bailian).
        let matches: Vec<_> = self
            .formats
            .iter()
            .filter(|registration| registration.loader.can_load(probe))
            .collect();
        Self::resolve_matches(&matches, source_label, self.registered_format_names())
    }

    /// Resolve a **directory** probe against directory-capable loaders only.
    ///
    /// A plan-time directory probe carries the first child's decoded record but
    /// no path, so a file/value-only loader would otherwise match it by row
    /// shape alone — an annotated capture directory is ambiguous between its
    /// capture loader and the single-turn file loader. The oracle passes
    /// `data=None` for a directory, which keeps its file/value-only loaders out
    /// of directory detection; [`DatasetLoader::accepts_directory`] is the
    /// native equivalent.
    ///
    /// `source_label` is a display label and must be credential-free, exactly
    /// as for [`Self::detect`].
    pub fn detect_in_directory(
        &self,
        probe: &DatasetProbe,
        source_label: &str,
    ) -> Result<&DatasetFormatRegistration> {
        let matches: Vec<_> = self
            .formats
            .iter()
            .filter(|registration| {
                registration.loader.accepts_directory() && registration.loader.can_load(probe)
            })
            .collect();
        Self::resolve_matches(&matches, source_label, self.registered_format_names())
    }

    fn resolve_matches<'a>(
        matches: &[&'a DatasetFormatRegistration],
        source_label: &str,
        names: Vec<&str>,
    ) -> Result<&'a DatasetFormatRegistration> {
        match matches {
            // Name the registered formats and the explicit-format
            // escape hatch so an unrecognized file is actionable.
            [] => Err(DatasetError::LoaderNotFound(format!(
                "{source_label}; specify the dataset format explicitly (--custom-dataset-type or the Config `format:` field); valid formats: {}",
                names.join(", ")
            ))),
            [registration] => Ok(*registration),
            _ => Err(DatasetError::AmbiguousLoader(
                matches
                    .iter()
                    .map(|registration| registration.name.clone())
                    .collect(),
            )),
        }
    }

    /// Build a probe from a source without consuming it.
    pub fn probe(&self, source: &DatasetSource) -> Result<DatasetProbe> {
        probe_source(source)
    }

    /// Iterate registered format names in registration order.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.formats.iter().map(|f| f.name.as_str())
    }

    /// Project one selected format's pure option-validation capabilities.
    pub fn option_capability_projection(&self, name: &str) -> Result<RegistryCapabilityProjection> {
        let registration = self.get(name)?;
        Ok(RegistryCapabilityProjection::new(
            RegistrySubject::new(
                RegistryCategory::DatasetFormat,
                RegistryComponentId::new(&registration.name).map_err(|_| {
                    DatasetError::Validation("dataset format registration ID is invalid".into())
                })?,
            ),
            registration.loader.option_capabilities().iter().cloned(),
        ))
    }

    /// Execute the full linear pipeline and freeze a shareable dataset.
    ///
    /// When `load_config.window_size` is `Some(n)`, uses
    /// [`DatasetLoader::load_window`] for bounded-memory streaming ingestion:
    /// each batch is composed separately into the layered builder and frozen
    /// with [`LayeredSegmentBuilder::new_layer`]. A loader that cannot advance
    /// a window ([`DatasetLoader::supports_windowed_load`]) is built in one
    /// pass instead. When `None` (default), the full dataset is loaded in one
    /// pass.
    pub async fn build_dataset(
        &self,
        explicit_format: Option<&str>,
        load_config: &LoadConfig,
        compose_config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
    ) -> Result<Dataset> {
        self.build_dataset_with_format(explicit_format, load_config, compose_config, tokenizer)
            .await
            .map(|(dataset, _)| dataset)
    }

    /// Build a dataset and return the exact registration selected for this load.
    /// Auto-detected sources are probed only once, before loading; callers must
    /// not reopen a source to rediscover its type after the dataset is built.
    pub async fn build_dataset_with_format(
        &self,
        explicit_format: Option<&str>,
        load_config: &LoadConfig,
        compose_config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
    ) -> Result<(Dataset, String)> {
        self.build_dataset_with_format_timed(
            explicit_format,
            load_config,
            compose_config,
            tokenizer,
            None,
        )
        .await
    }

    /// [`Self::build_dataset_with_format`] with opt-in phase timing.
    ///
    /// When `timing` is `Some`, the three phases this registry owns are
    /// recorded: `select_format` (explicit lookup, or probe plus structural
    /// detection), `read_rows` (the loader's source open, read, decode, and
    /// parse), and `compose_freeze` (composition, common contexts, and the
    /// segment-store freeze). A format with its own sub-phases reports them
    /// from inside its loader, so they nest under `read_rows`.
    ///
    /// `compose_freeze` is itself attributed: `compose_rows` (the format
    /// composer), `apply_common_contexts`, `content_freeze` (sealing the
    /// segment store), `program_finish` (sealing the program arena), and
    /// `dataset_assemble` (validation and index compilation), whose own stages
    /// nest under it. A composer that owns distinguishable stages reports them
    /// under `compose_rows`; the single-turn composer reports its state setup,
    /// the corpus gather and batch decision, and its parse/intern loop.
    ///
    /// The windowed paths are the exception, and they differ in what a
    /// `compose_freeze` covers. The explicit-`window_size` path records one per
    /// window, covering that window's `compose_rows` and
    /// `apply_common_contexts`. The conversation-capped streaming path also
    /// records one per window, but covers only that window's `compose_rows`:
    /// `apply_common_contexts` runs once after the loop, outside any
    /// `compose_freeze` span, because it must see the final corpus order. On
    /// both paths the single `content_freeze`, `program_finish`, and
    /// `dataset_assemble` run once after the last window, outside any
    /// `compose_freeze` span, as does `read_rows`. Nesting them would require
    /// either folding the whole window loop and its reads into one span or
    /// emitting a second `compose_freeze` for the tail, and both would misstate
    /// what the phase measures.
    ///
    /// With `timing` `None` (every measured run) this is the same code path as
    /// before: no clock is read and no span is allocated.
    pub async fn build_dataset_with_format_timed(
        &self,
        explicit_format: Option<&str>,
        load_config: &LoadConfig,
        compose_config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<(Dataset, String)> {
        // A fresh build starts with no recorded truncation: a fallback that ran
        // in a previous build on a reused config must not colour this one's
        // shortfall diagnostic.
        if let Some(cell) = &load_config.row_cap_bounded_source_cell {
            cell.clear();
        }
        if let Some(window_size) = load_config.window_size {
            return self
                .build_dataset_windowed(
                    explicit_format,
                    load_config,
                    compose_config,
                    tokenizer,
                    window_size,
                    timing,
                )
                .await;
        }
        compose_config.check_cancellation()?;
        load_config.validate()?;
        let registration = self.select_registration(explicit_format, load_config, timing)?;
        self.build_dataset_single_pass(registration, load_config, compose_config, tokenizer, timing)
            .await
    }

    /// Resolve the format this load uses: the explicit name, or the probe's
    /// structural detection. Both build paths select the same way.
    fn select_registration(
        &self,
        explicit_format: Option<&str>,
        load_config: &LoadConfig,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<&DatasetFormatRegistration> {
        let _select = timing.map(|timing| timing.span("select_format"));
        match explicit_format {
            Some(name) => self.get(name),
            None => {
                let probe = self.probe(&load_config.source)?;
                self.detect(&probe, &load_config.source.redacted_label())
            }
        }
    }

    /// One-pass ingestion: read the whole source, apply the row cap once, and
    /// compose it in a single layer.
    ///
    /// This is also the path a loader that cannot advance a window takes — see
    /// [`DatasetLoader::supports_windowed_load`]. Reading once is what makes
    /// the cap a single prefix truncation and what guarantees termination.
    async fn build_dataset_single_pass(
        &self,
        registration: &DatasetFormatRegistration,
        load_config: &LoadConfig,
        compose_config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<(Dataset, String)> {
        check_parquet_input(registration, &load_config.source)?;
        let mut effective_load_config = load_config.clone();
        effective_load_config.rng_root = compose_config.rng_root;
        // Exact-payload loaders keep the decoded `Value` row only when the
        // token-native composition path will read it, so it stays one parse.
        effective_load_config.requires_raw_token_ids = compose_config.requires_raw_token_ids;
        // A format that defaults its media column still carries media when the
        // authored options omit it, so the `auto` Hugging Face route must see
        // the format's own declaration rather than only the option map.
        effective_load_config.hf_format_declares_media = registration.loader.declares_hf_media();
        // A loader that filters rows before returning needs the whole source:
        // the registry truncates below only when the composer does not own the
        // bound. Only a loader
        // that returns a prefix of the source may let the cap bound the read
        // itself (Parquet row groups, CSV records) instead of decoding the whole
        // corpus and discarding the tail.
        if !registration.loader.row_cap_bounds_source_read() {
            clear_row_cap_for_filtering_loader(&mut effective_load_config);
        }
        // A loader that advances a window can satisfy a *conversation* cap the
        // way the oracle does: keep reading rows until the composer has
        // produced the requested conversations. Truncating rows before
        // composition instead loses every row the composer skips — an empty
        // prompt, a missing column, a pair the token budget rejects — so a run
        // that asks for N entries silently replays fewer than N conversations.
        // See [`Self::build_dataset_streaming_conversations`].
        if let Some(max_conversations) = load_config.max_rows
            && !registration.loader.session_planned()
            && registration
                .loader
                .supports_windowed_load(&effective_load_config)
        {
            return self
                .build_dataset_streaming_conversations(
                    registration,
                    load_config,
                    compose_config,
                    tokenizer,
                    max_conversations,
                    timing,
                )
                .await;
        }
        let mut rows = {
            let _read = timing.map(|timing| timing.span("read_rows"));
            registration.loader.load(&effective_load_config).await?
        };
        super::authored_fields::validate(&rows, &registration.name)?;
        // Session-planned formats own their selection; a row cap could cut a
        // session mid-trajectory (the catalog's `session_planned` flag keeps
        // `max_rows` unset on sanctioned paths — this guard also covers
        // hand-written runs pairing the format with a non-catalog name).
        // A composer that filters rows also owns the bound: truncating first
        // would let a filtered-out row consume a slot the author meant for a
        // kept row, and a corpus whose first `max_rows` rows are all filtered
        // out would fail with "nothing matched" even though later rows match.
        if let Some(max_rows) = load_config.max_rows
            && registration
                .loader
                .row_cap_bounds_composed_rows(Some(max_rows))
        {
            if rows.len() > max_rows
                && let Some(cell) = &load_config.row_cap_bounded_source_cell
            {
                cell.record_truncated();
            }
            rows.truncate(max_rows);
        }
        let dataset = {
            let _compose = timing.map(|timing| timing.span("compose_freeze"));
            Self::build_from_rows(
                rows,
                registration,
                compose_config,
                tokenizer,
                load_config,
                timing,
            )?
        };
        Ok((dataset, registration.name.clone()))
    }

    /// Stream rows in windows and compose until the requested conversation
    /// count is reached, then stop.
    ///
    /// The oracle bounds a public-dataset load by **conversations**, not rows:
    /// `base_hf_dataset.py::_max_conversations` derives the cap and each
    /// `convert_to_conversations` breaks once `len(conversations) >=
    /// max_conversations`, so a row the composer drops does not shrink the
    /// corpus — the next row refills the slot. The single-pass path instead
    /// truncates *rows* to the cap before composition
    /// ([`Self::build_dataset_with_format_timed`]), so every skipped row is
    /// lost and the run replays fewer conversations than requested.
    ///
    /// This path keeps reading windows from a loader that advances one
    /// ([`DatasetLoader::supports_windowed_load`]) until the composer has produced
    /// `max_conversations` conversations or the source is exhausted. The
    /// build-scoped composer caps survivors before interning them. This is the
    /// count-correcting half of the accounting: a loader that cannot stream
    /// keeps the row cap and can still come out short, while this path makes
    /// the corpus come out right for the loaders that can.
    ///
    /// Only a loader that declares
    /// [`DatasetLoader::supports_windowed_load`] reaches
    /// here. Whole-source acquisition routes retain their bounded single-pass
    /// reads instead of clearing the source cap to refill filtered rows.
    async fn build_dataset_streaming_conversations(
        &self,
        registration: &DatasetFormatRegistration,
        load_config: &LoadConfig,
        compose_config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        max_conversations: usize,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<(Dataset, String)> {
        compose_config.check_cancellation()?;
        load_config.validate()?;
        let mut effective_load_config = load_config.clone();
        effective_load_config.rng_root = compose_config.rng_root;
        effective_load_config.requires_raw_token_ids = compose_config.requires_raw_token_ids;
        // As on the single-pass and windowed paths: the `auto` Hugging Face
        // route must see the format's own media declaration, and this path only
        // runs for an unpinned Hugging Face source, where that route decides.
        effective_load_config.hf_format_declares_media = registration.loader.declares_hf_media();
        // Viewer pages advance independently of max_rows. Keep the authored
        // caps for a possible first-page artifact fallback: it is a bounded
        // whole-source read, not a pager that can refill filtered slots.
        //
        // A filtering loader is the exception, and it is the one the
        // single-pass and windowed paths already apply: it needs the whole
        // source, so the read cap must not bound this path either. Without this
        // the same loader would see its cap here and not on the other two
        // paths. The per-call budget below (`max_conversations` minus what is
        // already composed) is what bounds the output. The in-tree `hf` loader
        // reports `row_cap_bounds_source_read() == true`, so it keeps its
        // authored caps and its artifact fallback stays a bounded read; this
        // branch is the out-of-tree filtering case only.
        if !registration.loader.row_cap_bounds_source_read() {
            clear_row_cap_for_filtering_loader(&mut effective_load_config);
        }
        registration.loader.reset_window();
        let mut composer = registration.composer.start_windowed(compose_config)?;
        let mut builder = resident_segment_builder()?;
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        let mut all_conversations = Vec::new();
        loop {
            if all_conversations.len() >= max_conversations {
                break;
            }
            let batch = {
                let _read = timing.map(|timing| timing.span("read_rows"));
                registration
                    .loader
                    .load_window(&effective_load_config, STREAMING_CONVERSATION_WINDOW)
                    .await?
            };
            if batch.is_empty() {
                break;
            }
            compose_config.check_cancellation()?;
            let _compose = timing.map(|timing| timing.span("compose_freeze"));
            let conversations = {
                let _rows = timing.map(|timing| timing.span("compose_rows"));
                composer.compose(
                    batch,
                    tokenizer,
                    &mut builder,
                    &mut programs,
                    &mut session_ids,
                    max_conversations - all_conversations.len(),
                )?
            };
            all_conversations.extend(conversations);
            builder.new_layer()?;
            programs.new_layer(builder.write_layer())?;
        }
        composer.finish(all_conversations.len())?;
        {
            let _contexts = timing.map(|timing| timing.span("apply_common_contexts"));
            apply_common_contexts(
                &mut all_conversations,
                compose_config,
                tokenizer,
                &mut builder,
            )?;
        }
        let dataset = freeze_composed_dataset(
            registration,
            load_config,
            compose_config,
            all_conversations,
            builder,
            programs,
            timing,
        )?;
        Ok((dataset, registration.name.clone()))
    }

    /// Windowed streaming ingestion: load in batches via
    /// [`DatasetLoader::load_window`], compose each batch into the layered
    /// builder, and freeze with [`LayeredSegmentBuilder::new_layer`] after
    /// each window. One build-scoped composer retains layout, model selection,
    /// output-length sampling, and format-specific inference across windows;
    /// the [`SessionIdGenerator`] counter persists too.
    ///
    /// Only a loader that declares
    /// [`DatasetLoader::supports_windowed_load`] enters the loop. Every other
    /// loader is built in one pass: it has no supported advancing cursor, and
    /// the default `load_window` reports a plugin contract error instead of
    /// re-reading the whole source and duplicating its rows.
    /// The loop therefore terminates on the loader's empty batch — the only
    /// exhaustion signal a cursor-based reader provides, since a paged reader
    /// may return a short window while rows remain.
    async fn build_dataset_windowed(
        &self,
        explicit_format: Option<&str>,
        load_config: &LoadConfig,
        compose_config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        window_size: usize,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<(Dataset, String)> {
        compose_config.check_cancellation()?;
        load_config.validate()?;
        let registration = self.select_registration(explicit_format, load_config, timing)?;
        check_parquet_input(registration, &load_config.source)?;
        let mut effective_load_config = load_config.clone();
        effective_load_config.rng_root = compose_config.rng_root;
        // Exact-payload loaders keep the decoded `Value` row only when the
        // token-native composition path will read it, so it stays one parse.
        effective_load_config.requires_raw_token_ids = compose_config.requires_raw_token_ids;
        // See `build_dataset_with_format`: the format's own media declaration
        // covers a defaulted media column the option map omits.
        effective_load_config.hf_format_declares_media = registration.loader.declares_hf_media();
        if !registration
            .loader
            .supports_windowed_load(&effective_load_config)
        {
            tracing::debug!(
                format = %registration.name,
                window_size,
                "dataset loader does not support windowed ingestion; using a single-pass read"
            );
            return self
                .build_dataset_single_pass(
                    registration,
                    load_config,
                    compose_config,
                    tokenizer,
                    timing,
                )
                .await;
        }
        // See `build_dataset_with_format`: a filtering loader needs the whole
        // source, and only a source-prefix loader may bound the read.
        if !registration.loader.row_cap_bounds_source_read() {
            clear_row_cap_for_filtering_loader(&mut effective_load_config);
        }
        // A previous windowed build may have stopped at its row cap with a
        // cursor mid-walk. Start this build from a fresh cursor so its first
        // page is a fresh confirmation, not a cache hit on the previous walk's
        // revision.
        registration.loader.reset_window();
        let mut composer = registration.composer.start_windowed(compose_config)?;
        let mut builder = resident_segment_builder()?;
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        let mut all_conversations = Vec::new();
        let mut total_rows = 0_usize;
        loop {
            // Stop on an exhausted budget *before* the read. A windowed read can
            // be a real remote request — the unpinned Hugging Face route pages
            // the Dataset Viewer over REST — so a throttle or transport error on
            // a read whose rows the cap would discard must not invalidate a
            // batch the cap has already completed. Checking the budget after the
            // read made the cap a post-hoc filter on a request that could fail.
            // A composer that filters rows owns the bound itself (see
            // `build_dataset_with_format`), so neither this budget check nor
            // the truncation below may apply to it.
            if !registration.loader.session_planned()
                && registration.loader.row_cap_applies_before_compose()
                && let Some(max_rows) = load_config.max_rows
                && total_rows >= max_rows
            {
                break;
            }
            let mut batch = {
                let _read = timing.map(|timing| timing.span("read_rows"));
                registration
                    .loader
                    .load_window(&effective_load_config, window_size)
                    .await?
            };
            if batch.is_empty() {
                break;
            }
            // Apply the row cap to this window exactly as the single-pass path
            // applies it to the whole load (`rows.truncate(max_rows)` above):
            // keep the rows the budget still allows and stop. Breaking on the
            // window that *crosses* the cap instead would drop that window
            // whole, so a cap smaller than the window composed nothing and a
            // cap that is not a window multiple under-delivered by up to
            // `window_size - 1` rows. A session-planned loader never gets a
            // cap, for the same reason the single-pass path skips it: a cap
            // could cut a session mid-trajectory. A composer that filters rows
            // also owns the bound, for the reason given in
            // `build_dataset_with_format`.
            if !registration.loader.session_planned()
                && registration.loader.row_cap_applies_before_compose()
                && let Some(max_rows) = load_config.max_rows
            {
                // The pre-read check guarantees `total_rows < max_rows` here, so
                // the budget is not yet exhausted and only truncation remains.
                let remaining = max_rows.saturating_sub(total_rows);
                if batch.len() > remaining {
                    batch.truncate(remaining);
                    if let Some(cell) = &load_config.row_cap_bounded_source_cell {
                        cell.record_truncated();
                    }
                }
            }
            total_rows += batch.len();
            compose_config.check_cancellation()?;
            let _compose = timing.map(|timing| timing.span("compose_freeze"));
            let mut conversations = {
                let _rows = timing.map(|timing| timing.span("compose_rows"));
                composer.compose(
                    batch,
                    tokenizer,
                    &mut builder,
                    &mut programs,
                    &mut session_ids,
                    usize::MAX,
                )?
            };
            {
                let _contexts = timing.map(|timing| timing.span("apply_common_contexts"));
                apply_common_contexts(&mut conversations, compose_config, tokenizer, &mut builder)?;
            }
            all_conversations.extend(conversations);
            builder.new_layer()?;
            programs.new_layer(builder.write_layer())?;
        }
        composer.finish(all_conversations.len())?;
        let dataset = freeze_composed_dataset(
            registration,
            load_config,
            compose_config,
            all_conversations,
            builder,
            programs,
            timing,
        )?;
        Ok((dataset, registration.name.clone()))
    }

    /// Compose rows, apply common contexts, and assemble a [`Dataset`].
    fn build_from_rows(
        rows: Vec<RawRow>,
        registration: &DatasetFormatRegistration,
        compose_config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        load_config: &LoadConfig,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<Dataset> {
        let mut store = resident_segment_builder()?;
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        compose_config.check_cancellation()?;
        let mut conversations = {
            let _compose = timing.map(|timing| timing.span("compose_rows"));
            registration.composer.compose_timed(
                rows,
                compose_config,
                tokenizer,
                &mut store,
                &mut programs,
                &mut session_ids,
                timing,
            )?
        };
        {
            let _contexts = timing.map(|timing| timing.span("apply_common_contexts"));
            apply_common_contexts(&mut conversations, compose_config, tokenizer, &mut store)?;
        }
        freeze_composed_dataset(
            registration,
            load_config,
            compose_config,
            conversations,
            store,
            programs,
            timing,
        )
    }
}

/// Freeze a composed corpus into a [`Dataset`].
///
/// Resolves the context mode, freezes the layered segments and the program
/// arena with their timing records, and assembles the dataset with the format's
/// origin, sampling strategy and empty-window policy. Every build path shares
/// it — single-pass, explicit-window and conversation-capped streaming — so the
/// three cannot drift in what they emit.
fn freeze_composed_dataset(
    registration: &DatasetFormatRegistration,
    load_config: &LoadConfig,
    compose_config: &ComposeConfig,
    conversations: Vec<Conversation>,
    builder: LayeredSegmentBuilder,
    programs: aiperf_core::segment_store::program::ProgramBuilder,
    timing: Option<&DatasetLoadTimingRecorder>,
) -> Result<Dataset> {
    let context_mode =
        compose_config.resolve_context_mode(registration.loader.default_context_mode());
    let segments = {
        let start = timing.map(|timing| timing.mark());
        let frozen = builder.freeze()?;
        let entries = frozen.len() as u64;
        if let (Some(timing), Some(start)) = (timing, start) {
            timing.record_with_arena("content_freeze", start, || ArenaCounts {
                entries,
                program_nodes: programs.arena().len() as u64,
            });
        }
        Arc::new(frozen)
    };
    let programs = {
        let start = timing.map(|timing| timing.mark());
        let arena = programs.finish();
        if let (Some(timing), Some(start)) = (timing, start) {
            timing.record_with_arena("program_finish", start, || ArenaCounts {
                entries: segments.len() as u64,
                program_nodes: arena.len() as u64,
            });
        }
        arena
    };
    let dataset = {
        let _assemble = timing.map(|timing| timing.span("dataset_assemble"));
        Dataset::new_with_origin_timed(
            conversations,
            segments,
            programs,
            load_config
                .sampling_strategy
                .as_deref()
                .unwrap_or_else(|| registration.loader.preferred_sampling_strategy()),
            context_mode,
            origin_for_format(registration),
            timing,
        )?
    };
    Ok(dataset
        .with_source_label(trace_source_label(&load_config.source))
        .with_window_filtered_raise(oracle_raises_everything_filtered(&registration.name)))
}

/// Formats that report an everything-filtered offset window at load time.
/// Mooncake, Bailian and H CUA Perf follow `BaseTraceDatasetLoader`;
/// burst_gpt, sagemaker_data_capture and baseten report empty execution
/// downstream instead (ai-dynamo/aiperf @ 0787354a).
fn oracle_raises_everything_filtered(format: &str) -> bool {
    matches!(format, "mooncake_trace" | "bailian_trace" | "h_cua_perf")
}

fn origin_for_format(registration: &DatasetFormatRegistration) -> DatasetOrigin {
    let is_synthetic_id =
        RegistryId::new(&registration.name).is_ok_and(|id| id.as_str() == "synthetic");
    // The registry key is public and mutable. It identifies the format only
    // when paired with the built-in loader and composer that produce empty
    // synthetic media; a custom plugin cannot claim this admission by name.
    if is_synthetic_id
        && registration.loader.as_ref().type_id() == TypeId::of::<SyntheticDatasetLoader>()
        && registration.composer.as_ref().type_id() == TypeId::of::<SyntheticComposer>()
    {
        DatasetOrigin::Synthetic
    } else {
        DatasetOrigin::General
    }
}

#[cfg(test)]
mod tests {
    use crate::dataset::loader::{RowOrigin, rows_from_bytes, rows_from_bytes_lf};
    use crate::dataset::model::{ContentGroup, Conversation, Turn};
    use aiperf_core::rng::RngRoot;
    use aiperf_core::segment_store::segment::MediaKind;
    use aiperf_test_support::isolation::ran_in_child;
    use aiperf_test_support::tracing_capture::capture_logs_at_level;
    use async_trait::async_trait;
    use serde_json::json;

    use super::*;
    use crate::dataset::loaders::SingleTurnComposer;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    async fn assert_edge_oracle_composition(group: &str) {
        use base64::Engine as _;
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../../contracts/dataset/v1/edge_goldens.json"
        ))
        .unwrap();
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let tokenizer =
            TiktokenTokenizer::new(aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase);
        for case in fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|case| case["group"] == group)
        {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join(case["filename"].as_str().unwrap());
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(case["bytes_base64"].as_str().unwrap())
                .unwrap();
            std::fs::write(&path, bytes).unwrap();
            let load = LoadConfig::new(DatasetSource::Path(path));
            let result = registry
                .build_dataset_with_format(
                    // The fixture's explicit format must drive selection, as
                    // the CLI's --custom-dataset-type does; None would let an
                    // explicit raw_payload case pass on detection ambiguity
                    // without exercising raw ingestion.
                    case["explicit"].as_str(),
                    &load,
                    &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
                    &tokenizer,
                )
                .await;
            if case["accepted"] == false {
                assert!(
                    result.is_err(),
                    "{group} {} unexpectedly accepted",
                    case["name"]
                );
                continue;
            }
            let (dataset, format) =
                result.unwrap_or_else(|error| panic!("{group} {}: {error}", case["name"]));
            assert_eq!(format, case["composed_format"].as_str().unwrap(), "{case}");
            assert_eq!(
                dataset.conversations().len() as u64,
                case["conversations"].as_u64().unwrap(),
                "{case}"
            );
            assert_eq!(
                dataset
                    .conversations()
                    .iter()
                    .map(|conversation| conversation.turns.len() as u64)
                    .sum::<u64>(),
                case["turns"].as_u64().unwrap(),
                "{case}"
            );
        }
    }

    #[tokio::test]
    async fn edge_lone_cr_framing_matches_oracle() {
        assert_edge_oracle_composition("lone-cr-framing").await;
    }

    #[tokio::test]
    async fn edge_unicode_padding_matches_oracle() {
        assert_edge_oracle_composition("unicode-padding").await;
    }

    #[tokio::test]
    async fn edge_json_extension_matches_oracle() {
        assert_edge_oracle_composition("json-extension").await;
    }

    #[tokio::test]
    async fn edge_burst_header_matches_oracle() {
        assert_edge_oracle_composition("burst-header").await;
    }

    #[tokio::test]
    async fn edge_csv_jsonl_matches_oracle() {
        assert_edge_oracle_composition("csv-jsonl").await;
    }

    #[tokio::test]
    async fn edge_numeric_string_timestamps_match_oracle() {
        assert_edge_oracle_composition("numeric-string-timestamps").await;
    }

    #[tokio::test]
    async fn edge_numeric_string_timestamp_window_uses_the_coerced_value() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([
            {"session_id":"drop", "timestamp":"100", "input_length":8, "output_length":1},
            {"session_id":"keep", "timestamp":"200", "input_length":8, "output_length":1}
        ])));
        load.start_offset_ms = Some(150.0);
        let dataset = registry
            .build_dataset(
                Some("mooncake_trace"),
                &load,
                &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
                &TiktokenTokenizer::new(aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase),
            )
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 1);
        assert_eq!(dataset.conversations()[0].session_id.as_str(), "keep");
    }

    #[tokio::test]
    async fn edge_numeric_string_nonfinite_timing_remains_rejected() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        for format in ["single_turn", "mooncake_trace"] {
            for timestamp in ["nan", "inf", "1e999"] {
                let row = if format == "single_turn" {
                    json!({"text":"hello", "timestamp":timestamp})
                } else {
                    json!({"input_length":8, "timestamp":timestamp})
                };
                let load = LoadConfig::new(DatasetSource::Inline(json!([row])));
                let result = registry
                    .build_dataset(
                        Some(format),
                        &load,
                        &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
                        &TiktokenTokenizer::builtin(),
                    )
                    .await;
                assert!(result.is_err(), "{format} accepted nonfinite {timestamp}");
            }
        }
    }

    #[tokio::test]
    async fn edge_content_first_probe_preserves_whole_json_and_binary_controls() {
        let directory = tempfile::tempdir().unwrap();
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let inputs = json!({"data":[{"session_id":"saved", "payloads":[{"messages":[], "model":"authored"}]}]});
        let path = directory.path().join("inputs.json");
        std::fs::write(&path, serde_json::to_string_pretty(&inputs).unwrap()).unwrap();
        let (dataset, format) = registry
            .build_dataset_with_format(
                None,
                &LoadConfig::new(DatasetSource::Path(path)),
                &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(format, "inputs_json");
        assert_eq!(dataset.conversations().len(), 1);
        assert_eq!(dataset.conversations()[0].session_id.as_str(), "saved");

        let row = json!({"text":"hello"});
        for (name, value) in [
            ("object.json", row.clone()),
            ("array.json", json!([row.clone()])),
        ] {
            let path = directory.path().join(name);
            std::fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
            let probe = registry.probe(&DatasetSource::Path(path)).unwrap();
            assert_eq!(probe.value, Some(row.clone()));
            assert_eq!(registry.detect(&probe, name).unwrap().name, "single_turn");
        }
        for suffix in ["parquet", "arrow", "ipc"] {
            let path = directory.path().join(format!("binary.{suffix}"));
            std::fs::write(&path, [0, 255, 1, 128]).unwrap();
            let probe = registry.probe(&DatasetSource::Path(path.clone())).unwrap();
            assert!(probe.value.is_none());
            assert_eq!(probe.path, Some(path));
        }
    }

    /// Format auto-detection names the source in its errors. That label is a
    /// display value, so a remote source must not carry its userinfo or
    /// credential query parameters into the rendered message.
    #[tokio::test]
    async fn auto_detection_error_redacts_url_credentials() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        for window_size in [None, Some(3)] {
            let mut load = LoadConfig::new(DatasetSource::Url(
                "https://user:password@example.invalid/data?api_key=secret".to_owned(),
            ));
            load.window_size = window_size;
            let error = registry
                .build_dataset(
                    None,
                    &load,
                    &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .expect_err("no loader recognizes an unlabeled remote source");
            let rendered = error.to_string();
            assert!(rendered.contains("example.invalid"), "{rendered}");
            for secret in ["user", "password", "secret"] {
                assert!(
                    !rendered.contains(secret),
                    "credential {secret:?} leaked into {rendered}"
                );
            }
        }
    }

    #[test]
    fn jsonl_reader_preserves_exact_trimmed_wire_and_line_numbers() {
        let rows = rows_from_bytes(b"\n { \"b\": 2, \"a\": 1 } \n", None).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].wire.as_deref(),
            Some(&b"{ \"b\": 2, \"a\": 1 }"[..])
        );
        assert_eq!(rows[0].origin, RowOrigin::Inline { index: 1 });
    }

    #[test]
    fn h_cua_perf_and_core_everything_filtered_raise_set_matches_the_oracles_inheriting_loaders() {
        // A registry-id rename or a new trace format must not silently widen
        // the raise set: only the loaders whose oracle counterparts inherit
        // `BaseTraceDatasetLoader.load_dataset` enable the view-seam raise.
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let raising: Vec<&str> = registry
            .names()
            .filter(|name| oracle_raises_everything_filtered(name))
            .collect();
        assert_eq!(raising, ["bailian_trace", "mooncake_trace"]);
        // h_cua_perf is registered by its higher-level owning module
        // (`crate::dataset::public_formats`), but its
        // Mooncake delegation inherits the same oracle offset-window raise.
        assert!(oracle_raises_everything_filtered("h_cua_perf"));
    }

    #[test]
    fn builtin_format_order_is_stable_for_detection_and_inventory() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        assert_eq!(
            registry.names().collect::<Vec<_>>(),
            [
                "synthetic_rankings",
                "synthetic",
                "sagemaker_data_capture",
                "bailian_trace",
                "burst_gpt_trace",
                "mooncake_trace",
                "random_pool",
                "inputs_json",
                "raw_payload",
                "multi_turn",
                "single_turn",
            ]
        );
    }

    #[test]
    fn registry_rejects_unknown_explicit_format() {
        let registry = LoaderRegistry::new();
        assert!(matches!(
            registry.get("missing"),
            Err(DatasetError::LoaderNotFound(_))
        ));
    }

    #[test]
    fn unknown_explicit_format_names_valid_formats_and_suggests_the_closest() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        assert_eq!(
            registry
                .get("mooncake_trac")
                .map(|_| ())
                .expect_err("unknown format must fail")
                .to_string(),
            "no dataset loader recognizes format \"mooncake_trac\"; valid formats: \
             bailian_trace, burst_gpt_trace, inputs_json, mooncake_trace, multi_turn, \
             random_pool, raw_payload, sagemaker_data_capture, single_turn, synthetic, \
             synthetic_rankings; did you mean \"mooncake_trace\"?"
        );
        // A name with no plausible candidate lists the formats without a
        // suggestion.
        assert_eq!(
            registry
                .get("bogus")
                .map(|_| ())
                .expect_err("unknown format must fail")
                .to_string(),
            "no dataset loader recognizes format \"bogus\"; valid formats: \
             bailian_trace, burst_gpt_trace, inputs_json, mooncake_trace, multi_turn, \
             random_pool, raw_payload, sagemaker_data_capture, single_turn, synthetic, \
             synthetic_rankings"
        );
    }

    #[test]
    fn unrecognizable_probe_names_the_escape_hatch_and_valid_formats() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let probe = DatasetProbe {
            value: Some(json!({"definitely_not_a_dataset": true})),
            path: None,
        };
        assert_eq!(
            registry
                .detect(&probe, "the input file")
                .map(|_| ())
                .expect_err("unrecognizable probe must fail")
                .to_string(),
            "no dataset loader recognizes the input file; specify the dataset format \
             explicitly (--custom-dataset-type or the Config `format:` field); valid formats: \
             bailian_trace, burst_gpt_trace, inputs_json, mooncake_trace, multi_turn, \
             random_pool, raw_payload, sagemaker_data_capture, single_turn, synthetic, \
             synthetic_rankings"
        );
    }

    #[test]
    fn dag_jsonl_is_not_a_generic_dataset_registration() {
        // `dag_jsonl` is a graph source, never a linear
        // loader. It must stay absent from this registry so a scheduled run can
        // never accidentally parse it as a linear dataset.
        let registry = LoaderRegistry::with_core_formats().unwrap();
        assert!(registry.get("dag_jsonl").is_err());
    }

    #[tokio::test]
    async fn built_dataset_reports_the_registration_selected_for_this_load() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let compose = ComposeConfig::new("model", RngRoot::new(Some(1)));
        let explicit = LoadConfig::new(DatasetSource::Inline(json!([{"text":"hello"}])));
        let (dataset, format) = registry
            .build_dataset_with_format(Some("SINGLE-TURN"), &explicit, &compose, &tokenizer)
            .await
            .unwrap();
        assert_eq!(format, "single_turn");
        assert_eq!(dataset.conversations().len(), 1);

        let detected = LoadConfig::new(DatasetSource::Inline(json!([
            {"session_id":"loaded", "turns":[{"text":"hello"}]}
        ])));
        let (dataset, format) = registry
            .build_dataset_with_format(None, &detected, &compose, &tokenizer)
            .await
            .unwrap();
        assert_eq!(format, "multi_turn");
        assert_eq!(dataset.conversations().len(), 1);
    }

    #[tokio::test]
    async fn generic_row_cap_and_sampling_override_apply_before_freeze() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let mut load = LoadConfig::new(DatasetSource::Inline(serde_json::json!([
            {"text":"first"},
            {"text":"second"}
        ])));
        load.max_rows = Some(1);
        load.sampling_strategy = Some("random".into());

        let dataset = registry
            .build_dataset(
                Some("single_turn"),
                &load,
                &ComposeConfig::new("model", RngRoot::new(Some(1))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();

        assert_eq!(dataset.conversations().len(), 1);
        assert_eq!(dataset.metadata().sampling_strategy, "random");
    }

    #[tokio::test]
    async fn session_planned_loaders_skip_the_row_cap() {
        // A row cap could cut a session mid-trajectory, so a session-planned
        // format never gets one — even on a hand-written run that pairs the
        // format with a non-catalog name.
        struct SessionPlannedMock;

        #[async_trait]
        impl DatasetLoader for SessionPlannedMock {
            fn name(&self) -> &str {
                "session_planned_mock"
            }

            fn can_load(&self, _probe: &DatasetProbe) -> bool {
                false
            }

            async fn load(&self, _config: &LoadConfig) -> Result<Vec<RawRow>> {
                Ok((0..3)
                    .map(|index| RawRow {
                        source_scope: None,
                        value: json!({"text": format!("row {index}")}),
                        wire: None,
                        session_id: None,
                        group_key: None,
                        typed: None,
                        origin: RowOrigin::Inline { index },
                    })
                    .collect())
            }

            fn session_planned(&self) -> bool {
                true
            }
        }

        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                std::sync::Arc::new(SessionPlannedMock),
                std::sync::Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([])));
        load.max_rows = Some(1);
        let dataset = registry
            .build_dataset(
                Some("session_planned_mock"),
                &load,
                &ComposeConfig::new("model", RngRoot::new(Some(1))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(
            dataset.conversations().len(),
            3,
            "the row cap must not cut a session-planned selection"
        );
    }

    #[test]
    fn directory_detection_distinguishes_raw_payloads_from_random_pools() {
        let registry = LoaderRegistry::with_core_formats().unwrap();

        let raw_directory = tempfile::tempdir().unwrap();
        std::fs::write(
            raw_directory.path().join("requests.jsonl"),
            br#"{"messages":[{"role":"user","content":"hello"}]}"#,
        )
        .unwrap();
        let raw_probe = registry
            .probe(&DatasetSource::Path(raw_directory.path().to_path_buf()))
            .unwrap();
        assert_eq!(
            registry.detect(&raw_probe, "raw directory").unwrap().name,
            "raw_payload"
        );

        let pool_directory = tempfile::tempdir().unwrap();
        std::fs::write(
            pool_directory.path().join("prompts.jsonl"),
            br#"{"text":"hello"}"#,
        )
        .unwrap();
        let pool_probe = registry
            .probe(&DatasetSource::Path(pool_directory.path().to_path_buf()))
            .unwrap();
        assert_eq!(
            registry
                .detect(&pool_probe, "random-pool directory")
                .unwrap()
                .name,
            "random_pool"
        );
    }

    /// Mock loader that streams rows via `load_window` with an internal cursor,
    /// returning at most `window_size` rows per call and exhausting after the
    /// final batch.
    ///
    /// Resetting the cursor starts a new build on the same registry. The registry
    /// must reset the per-instance cursor before each build, including after a
    /// previous caller stopped in the middle of a windowed walk.
    struct StreamingMockLoader {
        rows: Vec<serde_json::Value>,
        cursor: std::sync::Mutex<usize>,
        window_reads: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl DatasetLoader for StreamingMockLoader {
        fn name(&self) -> &str {
            "streaming_mock"
        }

        fn reset_window(&self) {
            *self.cursor.lock().unwrap() = 0;
        }

        fn can_load(&self, _probe: &DatasetProbe) -> bool {
            true
        }

        async fn load(&self, _config: &LoadConfig) -> Result<Vec<RawRow>> {
            Ok(self
                .rows
                .iter()
                .enumerate()
                .map(|(i, v)| RawRow {
                    source_scope: None,
                    value: v.clone(),
                    wire: None,
                    session_id: None,
                    group_key: None,
                    typed: None,
                    origin: RowOrigin::Inline { index: i },
                })
                .collect())
        }

        async fn load_window(
            &self,
            _config: &LoadConfig,
            window_size: usize,
        ) -> Result<Vec<RawRow>> {
            self.window_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut cursor = self.cursor.lock().unwrap();
            let start = *cursor;
            let end = (start + window_size).min(self.rows.len());
            let batch: Vec<RawRow> = self.rows[start..end]
                .iter()
                .enumerate()
                .map(|(i, v)| RawRow {
                    source_scope: None,
                    value: v.clone(),
                    wire: None,
                    session_id: None,
                    group_key: None,
                    typed: None,
                    origin: RowOrigin::Inline { index: start + i },
                })
                .collect();
            *cursor = end;
            drop(cursor);
            Ok(batch)
        }

        /// The registry may keep reading past the first window to satisfy a
        /// conversation cap, not only an explicit `window_size`.
        fn supports_windowed_load(&self, _config: &LoadConfig) -> bool {
            true
        }

        fn preferred_sampling_strategy(&self) -> &str {
            "sequential"
        }
    }

    struct NonWindowedMockLoader(StreamingMockLoader);

    #[async_trait]
    impl DatasetLoader for NonWindowedMockLoader {
        fn name(&self) -> &str {
            self.0.name()
        }

        fn can_load(&self, probe: &DatasetProbe) -> bool {
            self.0.can_load(probe)
        }

        fn reset_window(&self) {
            self.0.reset_window();
        }

        async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
            self.0.load(config).await
        }

        async fn load_window(
            &self,
            config: &LoadConfig,
            window_size: usize,
        ) -> Result<Vec<RawRow>> {
            self.0.load_window(config, window_size).await
        }

        fn supports_windowed_load(&self, _config: &LoadConfig) -> bool {
            false
        }

        fn preferred_sampling_strategy(&self) -> &str {
            self.0.preferred_sampling_strategy()
        }
    }

    /// A registry whose only format is [`StreamingMockLoader`] over `rows`.
    fn streaming_mock_registry(
        rows: &[serde_json::Value],
    ) -> (LoaderRegistry, Arc<StreamingMockLoader>) {
        let loader = Arc::new(StreamingMockLoader {
            rows: rows.to_vec(),
            cursor: std::sync::Mutex::new(0),
            window_reads: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader.clone(),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        (registry, loader)
    }

    /// A composer that drops a row whose `text` is empty and composes one
    /// single-turn conversation for every other row.
    ///
    /// This is the shape every public composer has: a row the format cannot
    /// turn into a conversation is skipped, not errored.
    struct SkipEmptyTextComposer;

    #[async_trait]
    impl Composer for SkipEmptyTextComposer {
        fn start_windowed<'a>(
            &self,
            config: &'a ComposeConfig,
        ) -> Result<Box<dyn crate::dataset::loaders::compose::WindowComposer + 'a>> {
            Ok(Box::new(SkipEmptyTextRun(config.finalizer()?)))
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
            crate::dataset::loaders::compose::WindowComposer::compose(
                &mut SkipEmptyTextRun(config.finalizer()?),
                rows,
                tokenizer,
                segments,
                programs,
                session_ids,
                usize::MAX,
            )
        }
    }

    struct SkipEmptyTextRun<'a>(crate::dataset::loaders::compose::TurnFinalizer<'a>);

    impl crate::dataset::loaders::compose::WindowComposer for SkipEmptyTextRun<'_> {
        fn compose(
            &mut self,
            rows: Vec<RawRow>,
            tokenizer: &dyn TextTokenizer,
            segments: &mut LayeredSegmentBuilder,
            _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
            session_ids: &mut SessionIdGenerator,
            max_conversations: usize,
        ) -> Result<Vec<Conversation>> {
            let mut conversations = Vec::new();
            for row in rows {
                if conversations.len() >= max_conversations {
                    break;
                }
                let text = row.value.get("text").and_then(Value::as_str).unwrap_or("");
                if text.is_empty() {
                    continue;
                }
                let tokens = u32::try_from(tokenizer.count(text)?)
                    .map_err(|_| DatasetError::Validation("token count exceeds u32".into()))?;
                let handle = segments.intern_text_str("user", text, tokens)?;
                let mut turn = Turn {
                    input_tokens: Some(u64::from(tokens)),
                    content: smallvec::smallvec![ContentGroup {
                        kind: MediaKind::Text,
                        name: "".into(),
                        handles: smallvec::smallvec![handle],
                        uuids: smallvec::smallvec![],
                        intentional_empty: false,
                    }],
                    ..Turn::default()
                };
                self.0.finalize_turn(&mut turn)?;
                let mut conversation = Conversation::new(session_ids.next_id());
                conversation.turns.push(turn);
                conversations.push(conversation);
            }
            Ok(conversations)
        }
    }

    /// A loader that returns every row from `load` and cannot advance a
    /// window — the single-pass control for the conversation-cap tests.
    struct NonStreamingSkipMock {
        rows: Vec<serde_json::Value>,
    }

    #[async_trait]
    impl DatasetLoader for NonStreamingSkipMock {
        fn name(&self) -> &str {
            "non_streaming_skip_mock"
        }

        fn can_load(&self, _probe: &DatasetProbe) -> bool {
            true
        }

        async fn load(&self, _config: &LoadConfig) -> Result<Vec<RawRow>> {
            Ok(self
                .rows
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
                .collect())
        }

        fn preferred_sampling_strategy(&self) -> &str {
            "sequential"
        }
    }

    /// A corpus of `rows` rows where every third row is skipped by
    /// [`SkipEmptyTextComposer`].
    fn skip_every_third(rows: usize) -> Vec<serde_json::Value> {
        (0..rows)
            .map(|index| {
                if index % 3 == 0 {
                    json!({"text": ""})
                } else {
                    json!({"text": format!("prompt-{index}")})
                }
            })
            .collect()
    }

    /// A conversation cap must be met by reading past the rows the composer
    /// drops, exactly as the oracle does: `_max_conversations` bounds the
    /// **conversations** a loader emits, and each `convert_to_conversations`
    /// breaks on `len(conversations) >= max_conversations`, so a skipped row
    /// does not shrink the corpus — the next row refills the slot.
    ///
    /// The single-pass path truncates *rows* to the cap first, so every
    /// skipped row inside the prefix is lost. This test pins both halves: the
    /// streaming path delivers the requested count, and the single-pass
    /// control still under-delivers (which is why the streaming path exists).
    #[tokio::test]
    async fn conversation_cap_is_met_by_reading_past_skipped_rows() {
        // 600 rows, 200 of them skipped: a cap of 300 needs more than the
        // first window's surviving rows, so the loop must read a second one.
        let rows = skip_every_third(600);
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.max_rows = Some(300);
        let compose = ComposeConfig::new("model", RngRoot::new(Some(42)));

        let mut streaming = LoaderRegistry::new();
        streaming
            .register(DatasetFormatRegistration::new(
                Arc::new(StreamingMockLoader {
                    rows: rows.clone(),
                    cursor: std::sync::Mutex::new(0),
                    window_reads: std::sync::atomic::AtomicUsize::new(0),
                }),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let dataset = streaming
            .build_dataset(
                Some("streaming_mock"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(
            dataset.conversations().len(),
            300,
            "a streaming loader must read past rows the composer drops until the \
             conversation cap is met"
        );

        // Control: the same corpus and cap through a loader that cannot
        // stream. The row cap truncates the prefix, so the skipped rows inside
        // it are gone and the corpus comes out short.
        let mut single_pass = LoaderRegistry::new();
        single_pass
            .register(DatasetFormatRegistration::new(
                Arc::new(NonStreamingSkipMock { rows }),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let dataset = single_pass
            .build_dataset(
                Some("non_streaming_skip_mock"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(
            dataset.conversations().len(),
            200,
            "the single-pass control truncates rows before composition, so 100 of \
             the first 300 rows are skipped and only 200 conversations remain"
        );
    }

    /// A streaming loader asked for more conversations than the source can
    /// produce stops at the source's end instead of looping forever.
    #[tokio::test]
    async fn conversation_cap_beyond_the_source_stops_at_exhaustion() {
        let rows = skip_every_third(30);
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.max_rows = Some(1_000);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(StreamingMockLoader {
                    rows,
                    cursor: std::sync::Mutex::new(0),
                    window_reads: std::sync::atomic::AtomicUsize::new(0),
                }),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("streaming_mock"),
                &load,
                &ComposeConfig::new("model", RngRoot::new(Some(42))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(
            dataset.conversations().len(),
            20,
            "a cap beyond the source must stop at the composed corpus, not hang"
        );
    }

    #[tokio::test]
    async fn streaming_composition_keeps_one_finalizer_and_trims_before_interning() {
        let rows: Vec<Value> = (0..600)
            .map(|index| json!({"text": format!("prompt-{index}")}))
            .collect();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.max_rows = Some(300);
        let mut config = ComposeConfig::new("a", RngRoot::new(Some(42)));
        config.models = vec!["a".into(), "b".into(), "c".into()];
        config.output_length_distribution =
            Some(aiperf_core::rng::SamplingDistribution::normal(100.0, 15.0).unwrap());
        let mut streaming = LoaderRegistry::new();
        streaming
            .register(DatasetFormatRegistration::new(
                Arc::new(StreamingMockLoader {
                    rows: rows.clone(),
                    cursor: std::sync::Mutex::new(0),
                    window_reads: std::sync::atomic::AtomicUsize::new(0),
                }),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let mut single = LoaderRegistry::new();
        single
            .register(DatasetFormatRegistration::new(
                Arc::new(NonStreamingSkipMock { rows }),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let expected = single
            .build_dataset(Some("non_streaming_skip_mock"), &load, &config, &tokenizer)
            .await
            .unwrap();
        let actual = streaming
            .build_dataset(Some("streaming_mock"), &load, &config, &tokenizer)
            .await
            .unwrap();
        assert_eq!(actual.segments().len(), 300);
        for (actual_conversation, expected_conversation) in
            actual.conversations().iter().zip(expected.conversations())
        {
            assert_eq!(
                actual_conversation.turns[0].model,
                expected_conversation.turns[0].model
            );
            assert_eq!(
                actual_conversation.turns[0].max_tokens,
                expected_conversation.turns[0].max_tokens
            );
            assert_eq!(
                conversation_fingerprint(&actual, actual_conversation),
                conversation_fingerprint(&expected, expected_conversation)
            );
        }
    }

    #[tokio::test]
    async fn explicit_window_composition_preserves_finalizer_state() {
        let rows: Vec<Value> = (0..3)
            .map(|index| json!({"text": format!("prompt-{index}")}))
            .collect();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.window_size = Some(1);
        let mut config = ComposeConfig::new("m1", RngRoot::new(Some(42)));
        config.models = vec!["m1".into(), "m2".into()];
        config.output_length_distribution =
            Some(aiperf_core::rng::SamplingDistribution::normal(100.0, 15.0).unwrap());
        let tokenizer = TiktokenTokenizer::builtin();

        let (windowed, _) = streaming_mock_registry(&rows);
        let actual = windowed
            .build_dataset(Some("streaming_mock"), &load, &config, &tokenizer)
            .await
            .unwrap();
        let mut single_pass = LoaderRegistry::new();
        single_pass
            .register(DatasetFormatRegistration::new(
                Arc::new(NonStreamingSkipMock { rows }),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let expected = single_pass
            .build_dataset(Some("non_streaming_skip_mock"), &load, &config, &tokenizer)
            .await
            .unwrap();

        let turn_policy = |dataset: &crate::dataset::Dataset| {
            dataset
                .conversations()
                .iter()
                .map(|conversation| {
                    assert_eq!(conversation.turns.len(), 1);
                    (
                        conversation.turns[0].model.clone(),
                        conversation.turns[0].max_tokens,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(turn_policy(&actual), turn_policy(&expected));
    }

    /// Resolve one conversation's complete composed content: session id, and
    /// per turn the token count plus the exact bytes every text group points
    /// at.
    ///
    /// Reading through the store is the point: a windowed build that interned
    /// a turn into a layer the single-pass build did not, or that left a
    /// handle pointing at the wrong layer, produces different bytes here even
    /// when the conversation and turn counts match.
    fn conversation_fingerprint(
        dataset: &crate::dataset::Dataset,
        conversation: &crate::dataset::model::Conversation,
    ) -> String {
        let store = dataset.segments();
        let mut rendered = format!("session={:?}", conversation.session_id);
        for turn in &conversation.turns {
            rendered.push_str(&format!("|tokens={:?}", turn.input_tokens));
            for group in &turn.content {
                rendered.push_str(&format!("|kind={:?}", group.kind));
                for handle in &group.handles {
                    let view =
                        aiperf_core::segment_store::program::ByteView::new(store.as_ref(), *handle)
                            .unwrap_or_else(|error| {
                                panic!("handle {handle:?} is unreadable: {error}")
                            });
                    let bytes = store
                        .bytes(view)
                        .unwrap_or_else(|error| panic!("handle {handle:?} bytes: {error}"));
                    rendered.push_str(&format!("|{:?}", String::from_utf8_lossy(bytes)));
                }
            }
        }
        rendered
    }

    /// Build `format` over `source` at one `window_size` and return the full
    /// content fingerprint of every conversation.
    async fn build_fingerprints(
        rows: &[serde_json::Value],
        window_size: Option<usize>,
    ) -> Vec<String> {
        build_fingerprints_capped(rows, window_size, None).await
    }

    /// [`build_fingerprints`] with an authored row cap.
    ///
    /// A cap with no explicit window is the **single-pass** control only for a
    /// loader that cannot advance a window. A window-capable loader given a cap
    /// and no window takes the conversation-cap streaming path
    /// ([`LoaderRegistry::build_dataset_streaming_conversations`]) instead,
    /// which is a different contract (it requires a build-scoped
    /// `WindowComposer` and reads past rows the composer drops) pinned by the
    /// conversation-cap tests. Drive the control through
    /// [`NonStreamingSkipMock`] so this measures the path the comparison names.
    async fn build_fingerprints_capped(
        rows: &[serde_json::Value],
        window_size: Option<usize>,
        max_rows: Option<usize>,
    ) -> Vec<String> {
        let compose_config = ComposeConfig::new("model", RngRoot::new(Some(42)));
        let tokenizer = TiktokenTokenizer::builtin();
        let source = DatasetSource::Inline(json!([""])); // value unused by mock
        let mut load = LoadConfig::new(source);
        load.window_size = window_size;
        load.max_rows = max_rows;
        let dataset = match window_size {
            Some(window_size) => {
                let (registry, loader) = streaming_mock_registry(rows);
                let dataset = registry
                    .build_dataset(Some("streaming_mock"), &load, &compose_config, &tokenizer)
                    .await
                    .unwrap();
                let expected_reads = match max_rows {
                    Some(cap) if cap <= rows.len() => cap.div_ceil(window_size),
                    _ => rows.len().div_ceil(window_size) + 1,
                };
                assert_eq!(
                    loader
                        .window_reads
                        .load(std::sync::atomic::Ordering::SeqCst),
                    expected_reads,
                    "window dispatch/read count at window {window_size:?} and cap {max_rows:?}"
                );
                dataset
            }
            None => {
                let mut registry = LoaderRegistry::new();
                registry
                    .register(DatasetFormatRegistration::new(
                        Arc::new(NonStreamingSkipMock {
                            rows: rows.to_vec(),
                        }),
                        Arc::new(SingleTurnComposer),
                    ))
                    .unwrap();
                registry
                    .build_dataset(
                        Some("non_streaming_skip_mock"),
                        &load,
                        &compose_config,
                        &tokenizer,
                    )
                    .await
                    .unwrap()
            }
        };
        dataset
            .conversations()
            .iter()
            .map(|conversation| conversation_fingerprint(&dataset, conversation))
            .collect()
    }

    #[tokio::test]
    async fn windowed_registry_resets_a_pending_cursor_before_every_build() {
        let rows: Vec<serde_json::Value> = (0..7)
            .map(|index| json!({"text": format!("prompt-{index}")}))
            .collect();
        let expected = build_fingerprints(&rows, None).await;
        let loader = Arc::new(StreamingMockLoader {
            rows,
            cursor: std::sync::Mutex::new(0),
            window_reads: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader.clone(),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
        let tokenizer = TiktokenTokenizer::builtin();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.window_size = Some(2);
        for _ in 0..2 {
            // Leave a real loader cursor partway through the source, just as a
            // capped prior build does. Do not call reset_window in the test.
            *loader.cursor.lock().unwrap() = 0;
            assert_eq!(loader.load_window(&load, 2).await.unwrap().len(), 2);
            let dataset = registry
                .build_dataset(Some("streaming_mock"), &load, &compose, &tokenizer)
                .await
                .unwrap();
            let actual: Vec<_> = dataset
                .conversations()
                .iter()
                .map(|conversation| conversation_fingerprint(&dataset, conversation))
                .collect();
            assert_eq!(
                actual, expected,
                "every build must restart at the first row"
            );
        }
    }

    #[tokio::test]
    async fn single_pass_trim_records_actual_truncation() {
        let rows: Vec<serde_json::Value> = (0..7)
            .map(|index| json!({"text": format!("prompt-{index}")}))
            .collect();
        let loader = Arc::new(NonWindowedMockLoader(StreamingMockLoader {
            rows,
            cursor: std::sync::Mutex::new(0),
            window_reads: std::sync::atomic::AtomicUsize::new(0),
        }));
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader,
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
        let tokenizer = TiktokenTokenizer::builtin();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.max_rows = Some(3);
        let cell = crate::dataset::loader::RowCapBoundedSourceCell::default();
        load.row_cap_bounded_source_cell = Some(cell.clone());

        registry
            .build_dataset(Some("streaming_mock"), &load, &compose, &tokenizer)
            .await
            .unwrap();

        assert_eq!(
            cell.truncation_outcome(),
            Some(crate::dataset::loader::RowCapOutcome::Truncated),
            "the registry's single-pass trim must record the rows it discarded"
        );
    }

    /// A build must not inherit a truncation verdict from the previous one.
    ///
    /// The cell is shared between the load and compose sides and outlives a
    /// single build, so a fallback that recorded truncation would otherwise
    /// make the next build on the same config report `RowCapTruncated` even
    /// when its own walk drained the whole source.
    #[tokio::test]
    async fn windowed_registry_clears_a_recorded_truncation_before_every_build() {
        let rows: Vec<serde_json::Value> = (0..7)
            .map(|index| json!({"text": format!("prompt-{index}")}))
            .collect();
        let loader = Arc::new(StreamingMockLoader {
            rows,
            cursor: std::sync::Mutex::new(0),
            window_reads: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader.clone(),
                Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
        let tokenizer = TiktokenTokenizer::builtin();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.window_size = Some(2);
        let cell = crate::dataset::loader::RowCapBoundedSourceCell::default();
        load.row_cap_bounded_source_cell = Some(cell.clone());

        // Poison the cell the way a Viewer-failure fallback would.
        cell.record_truncated();
        assert_eq!(
            cell.truncation_outcome(),
            Some(crate::dataset::loader::RowCapOutcome::Truncated),
            "the cell must start poisoned"
        );

        registry
            .build_dataset(Some("streaming_mock"), &load, &compose, &tokenizer)
            .await
            .unwrap();

        assert_eq!(
            cell.truncation_outcome(),
            None,
            "a build must clear the previous build's truncation verdict, or the \
             next shortfall diagnostic reports a cap that this walk never applied"
        );
    }

    /// The incremental (windowed) build must equal the from-scratch build at
    /// every boundary, not merely in conversation and turn counts.
    ///
    /// Window sizes are swept across the corpus length so a defect that only
    /// shows when a window ends exactly on a row boundary — the shape of a
    /// chunk cache that marks one index dirty while writing across the next —
    /// cannot hide behind a lucky divisor.
    #[tokio::test]
    async fn windowed_build_matches_single_pass_at_every_boundary() {
        let rows: Vec<serde_json::Value> = (0..7)
            .map(|index| json!({"text": format!("prompt-{index}")}))
            .collect();
        let from_scratch = build_fingerprints(&rows, None).await;
        assert_eq!(
            from_scratch.len(),
            rows.len(),
            "the single-pass build must compose one conversation per row"
        );
        for window_size in [1, 2, 3, 4, 5, 6, 7, 8, 64] {
            let windowed = build_fingerprints(&rows, Some(window_size)).await;
            assert_eq!(
                windowed, from_scratch,
                "window_size {window_size} diverged from the single-pass build"
            );
        }
    }

    /// A row cap must bound a windowed build exactly as it bounds the
    /// single-pass build: keep the rows the budget still allows, stop after.
    ///
    /// The window that *crosses* the cap is the case that regressed: stopping
    /// before composing it dropped the whole window, so a cap smaller than the
    /// window composed nothing and a cap that is not a window multiple
    /// under-delivered by up to `window_size - 1` rows. Both are checked
    /// against the single-pass result at the same cap, which is the contract.
    #[tokio::test]
    async fn windowed_build_honours_the_row_cap_exactly() {
        let rows: Vec<serde_json::Value> = (0..7)
            .map(|index| json!({"text": format!("prompt-{index}")}))
            .collect();
        // Caps below, equal to, and above the corpus length, each paired with a
        // window that does not divide it — the shape that lost rows.
        for max_rows in [1_usize, 3, 5, 7, 9] {
            let expected = build_fingerprints_capped(&rows, None, Some(max_rows)).await;
            assert_eq!(
                expected.len(),
                max_rows.min(rows.len()),
                "the single-pass build must compose min(cap, rows) conversations"
            );
            for window_size in [2, 3, 4, 64] {
                let windowed =
                    build_fingerprints_capped(&rows, Some(window_size), Some(max_rows)).await;
                assert_eq!(
                    windowed, expected,
                    "window_size {window_size} with max_rows {max_rows} diverged from the \
                     single-pass build"
                );
            }
        }
    }

    /// Window/cap pairs each use a source long enough for the cap to stop
    /// the build: a window above the cap (`100/5`) and non-divisible cap
    /// windows (`10/25`, `3/5`). Each must match the single-pass row count.
    #[tokio::test]
    async fn windowed_build_honours_the_literal_cap_pairs() {
        // (source rows, window_size, max_rows, expected conversations)
        for (source_rows, window_size, max_rows, expected) in [
            (8_usize, 100_usize, 5_usize, 5_usize),
            (30, 10, 25, 25),
            (8, 3, 5, 5),
        ] {
            let rows: Vec<serde_json::Value> = (0..source_rows)
                .map(|index| json!({"text": format!("prompt-{index}")}))
                .collect();
            let single_pass = build_fingerprints_capped(&rows, None, Some(max_rows)).await;
            assert_eq!(
                single_pass.len(),
                expected,
                "the single-pass build is the contract for {source_rows} rows at cap {max_rows}"
            );
            let windowed =
                build_fingerprints_capped(&rows, Some(window_size), Some(max_rows)).await;
            assert_eq!(
                windowed.len(),
                expected,
                "{source_rows} source rows at window {window_size} with cap {max_rows} must \
                 compose {expected} conversations"
            );
            assert_eq!(
                windowed, single_pass,
                "window {window_size} with cap {max_rows} diverged from the single-pass build"
            );
        }
    }

    /// Reaching the row cap returns without another source read.
    ///
    /// For `window_size = 10` and `max_rows = 25`, three successful ten-row
    /// batches supply the required rows. The mock errors on the fourth read;
    /// the read count proves that read is not issued.
    #[tokio::test]
    async fn reaching_the_row_cap_does_not_issue_another_read() {
        struct CapReachingMock {
            reads: std::sync::atomic::AtomicUsize,
        }

        #[async_trait]
        impl DatasetLoader for CapReachingMock {
            fn name(&self) -> &str {
                "cap_reaching_mock"
            }

            fn can_load(&self, _probe: &DatasetProbe) -> bool {
                false
            }

            async fn load(&self, _config: &LoadConfig) -> Result<Vec<RawRow>> {
                Err(DatasetError::Validation(
                    "a cap-reached build must not fall back to a whole-source read".into(),
                ))
            }

            async fn load_window(
                &self,
                _config: &LoadConfig,
                window_size: usize,
            ) -> Result<Vec<RawRow>> {
                let call = self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                if call > 3 {
                    return Err(DatasetError::Validation(format!(
                        "read {call} was issued after the row cap was already satisfied"
                    )));
                }
                let start = (call - 1) * window_size;
                Ok((0..window_size)
                    .map(|offset| RawRow {
                        source_scope: None,
                        value: json!({"text": format!("prompt-{}", start + offset)}),
                        wire: None,
                        session_id: None,
                        group_key: None,
                        typed: None,
                        origin: RowOrigin::Inline {
                            index: start + offset,
                        },
                    })
                    .collect())
            }

            fn supports_windowed_load(&self, _config: &LoadConfig) -> bool {
                true
            }

            fn preferred_sampling_strategy(&self) -> &str {
                "sequential"
            }
        }

        let loader = std::sync::Arc::new(CapReachingMock {
            reads: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader.clone(),
                std::sync::Arc::new(SkipEmptyTextComposer),
            ))
            .unwrap();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.window_size = Some(10);
        load.max_rows = Some(25);
        let dataset = registry
            .build_dataset(
                Some("cap_reaching_mock"),
                &load,
                &ComposeConfig::new("model", RngRoot::new(Some(42))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect("a build whose row cap was already satisfied must not fail on a later read");
        assert_eq!(
            dataset.conversations().len(),
            25,
            "three ten-row windows under a 25-row cap must compose exactly 25 conversations"
        );
        assert_eq!(
            loader.reads.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "the loop must stop on the exhausted budget before issuing a fourth read"
        );
    }

    /// A loader without `load_window` cannot advance a cursor. The registry
    /// builds it in one pass: three source rows yield three conversations,
    /// read exactly once even with `window_size = 3` and `max_rows = 5`.
    #[test]
    fn non_streaming_loader_is_not_windowed_and_never_duplicates_rows() {
        // The log assertion reads `tracing`'s process-wide callsite interest
        // cache. Sibling tests in this binary drive the same `debug!` callsite
        // through `build_dataset`, and a first registration racing this
        // capture's setup can still commit a stale `never` (see
        // `capture_logs_at`). Only a fresh single-test process removes that
        // scheduling-dependent window.
        if ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(non_streaming_loader_is_not_windowed_and_never_duplicates_rows)
            ),
            &[],
        ) {
            return;
        }
        struct NonStreamingMock {
            rows: usize,
            loads: std::sync::atomic::AtomicUsize,
        }

        #[async_trait]
        impl DatasetLoader for NonStreamingMock {
            fn name(&self) -> &str {
                "non_streaming_mock"
            }

            fn can_load(&self, _probe: &DatasetProbe) -> bool {
                false
            }

            async fn load(&self, _config: &LoadConfig) -> Result<Vec<RawRow>> {
                self.loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok((0..self.rows)
                    .map(|index| RawRow {
                        source_scope: None,
                        value: json!({"text": format!("prompt-{index}")}),
                        wire: None,
                        session_id: None,
                        group_key: None,
                        typed: None,
                        origin: RowOrigin::Inline { index },
                    })
                    .collect())
            }

            fn preferred_sampling_strategy(&self) -> &str {
                "sequential"
            }
        }

        let loader = std::sync::Arc::new(NonStreamingMock {
            rows: 3,
            loads: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader.clone(),
                std::sync::Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.window_size = Some(3);
        load.max_rows = Some(5);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        // The single-pass diagnostic is a `debug!` event. The helper keeps a
        // silent dispatcher alive and rebuilds the interest cache, so a
        // callsite cached as `never` before the capture is re-evaluated
        // against the `DEBUG` subscriber.
        let (result, logs) = capture_logs_at_level(tracing::Level::DEBUG, || {
            runtime.block_on(registry.build_dataset(
                Some("non_streaming_mock"),
                &load,
                &ComposeConfig::new("model", RngRoot::new(Some(42))),
                &TiktokenTokenizer::builtin(),
            ))
        });
        let dataset = result.unwrap();
        assert!(logs.contains("using a single-pass read"), "{logs}");
        assert!(logs.contains("non_streaming_mock"), "{logs}");
        assert!(logs.contains("window_size=3"), "{logs}");
        assert_eq!(
            dataset.conversations().len(),
            3,
            "three source rows under a five-row cap must compose exactly three conversations, \
             not the cap and not a duplicated five"
        );
        assert_eq!(
            loader.loads.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a loader that cannot advance a window must be read exactly once"
        );
    }

    /// A session-planned loader never gets a row cap, so a repeating
    /// `load_window` left the windowed loop with no exit at all: it re-read and
    /// re-composed the whole selection until memory ran out. It must be built
    /// in one pass instead.
    ///
    /// The mock fails the read on the fourth call, so a looping build fails the
    /// test quickly instead of exhausting memory.
    #[tokio::test]
    async fn session_planned_non_streaming_loader_terminates_without_a_cap() {
        struct SessionPlannedRepeatingMock {
            loads: std::sync::atomic::AtomicUsize,
        }

        #[async_trait]
        impl DatasetLoader for SessionPlannedRepeatingMock {
            fn name(&self) -> &str {
                "session_planned_repeating_mock"
            }

            fn can_load(&self, _probe: &DatasetProbe) -> bool {
                false
            }

            async fn load(&self, _config: &LoadConfig) -> Result<Vec<RawRow>> {
                let call = self.loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                if call > 3 {
                    return Err(DatasetError::Validation(
                        "session-planned loader was read repeatedly instead of once".into(),
                    ));
                }
                Ok((0..5)
                    .map(|index| RawRow {
                        source_scope: None,
                        value: json!({"text": format!("prompt-{index}")}),
                        wire: None,
                        session_id: None,
                        group_key: None,
                        typed: None,
                        origin: RowOrigin::Inline { index },
                    })
                    .collect())
            }

            fn session_planned(&self) -> bool {
                true
            }

            fn preferred_sampling_strategy(&self) -> &str {
                "sequential"
            }
        }

        let loader = std::sync::Arc::new(SessionPlannedRepeatingMock {
            loads: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                loader.clone(),
                std::sync::Arc::new(SingleTurnComposer),
            ))
            .unwrap();
        let mut load = LoadConfig::new(DatasetSource::Inline(json!([""])));
        load.window_size = Some(2);
        load.max_rows = Some(2);
        let dataset = registry
            .build_dataset(
                Some("session_planned_repeating_mock"),
                &load,
                &ComposeConfig::new("model", RngRoot::new(Some(42))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(
            dataset.conversations().len(),
            5,
            "the row cap must not cut a session-planned selection"
        );
        assert_eq!(
            loader.loads.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a session-planned loader that cannot advance a window must be read exactly once"
        );
    }

    #[test]
    fn cr_only_line_endings_match_oracle_universal_newlines() {
        // Python universal-newlines text mode parses CR-only JSONL
        // into the same records as CRLF/LF. Binary-mode raw_payload ingestion
        // requires LF framing; text-mode acceptance and
        // raw-payload rejection are checked separately.
        for bytes in [
            &b"{\"text\":\"a\"}\r{\"text\":\"b\"}\r"[..],
            &b"{\"text\":\"a\"}\r\n{\"text\":\"b\"}\r\n"[..],
            &b"{\"text\":\"a\"}\n{\"text\":\"b\"}\n"[..],
            &b"{\"text\":\"a\"}\r{\"text\":\"b\"}"[..], // no trailing terminator
        ] {
            let rows = rows_from_bytes(bytes, None).unwrap();
            assert_eq!(rows.len(), 2, "{bytes:?}");
        }
        // Reported line numbers enumerate universal-newline records exactly
        // like Python's text-mode iteration, so a malformed second record is
        // line 2 under every framing.
        let path = std::path::Path::new("rows.jsonl");
        for bytes in [
            &b"{\"text\":\"a\"}\rBAD\r"[..],
            &b"{\"text\":\"a\"}\r\nBAD\r\n"[..],
            &b"{\"text\":\"a\"}\nBAD\n"[..],
        ] {
            let error = rows_from_bytes(bytes, Some(path)).unwrap_err();
            assert!(
                matches!(&error, DatasetError::Validation(message) if message.contains("rows.jsonl:2")),
                "{bytes:?}: {error}"
            );
        }
        // The binary-mode oracle path keeps LF-only framing: a lone-CR file is
        // one malformed record and rejects on both engines.
        let error = rows_from_bytes_lf(b"{\"text\":\"a\"}\r{\"text\":\"b\"}\r", None).unwrap_err();
        assert!(
            matches!(&error, DatasetError::Validation(message) if message.contains("invalid JSON")),
            "LF-only framing must reject lone-CR input, got: {error}"
        );
    }

    /// The registry copies each format's own `declares_hf_media()` into the
    /// `LoadConfig` the loader receives, so `auto` sees a format that defaults
    /// its media column even when the authored options omit it. The route
    /// tests set `hf_format_declares_media` by hand; this is the only coverage
    /// of the registry assignment.
    #[tokio::test]
    async fn registry_sets_hf_format_declares_media_from_the_loader() {
        struct MediaDeclaringMock {
            seen: std::sync::Arc<std::sync::Mutex<Option<bool>>>,
            declares: bool,
        }

        #[async_trait]
        impl DatasetLoader for MediaDeclaringMock {
            fn name(&self) -> &str {
                "media_declaring_mock"
            }

            fn can_load(&self, _probe: &DatasetProbe) -> bool {
                true
            }

            async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
                *self
                    .seen
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                    Some(config.hf_format_declares_media);
                Ok(vec![RawRow {
                    source_scope: None,
                    value: json!({"text": "row"}),
                    wire: None,
                    session_id: None,
                    group_key: None,
                    typed: None,
                    origin: RowOrigin::Inline { index: 0 },
                }])
            }

            fn declares_hf_media(&self) -> bool {
                self.declares
            }

            fn supports_windowed_load(&self, config: &LoadConfig) -> bool {
                assert_eq!(config.hf_format_declares_media, self.declares);
                false
            }
        }

        for declares in [true, false] {
            let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
            let mut registry = LoaderRegistry::new();
            registry
                .register(DatasetFormatRegistration::new(
                    std::sync::Arc::new(MediaDeclaringMock {
                        seen: std::sync::Arc::clone(&seen),
                        declares,
                    }),
                    std::sync::Arc::new(SingleTurnComposer),
                ))
                .unwrap();
            for window_size in [None, Some(3)] {
                let mut load = LoadConfig::new(DatasetSource::Inline(json!([])));
                load.window_size = window_size;
                registry
                    .build_dataset(
                        Some("media_declaring_mock"),
                        &load,
                        &ComposeConfig::new("model", RngRoot::new(Some(1))),
                        &TiktokenTokenizer::builtin(),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    *seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner()),
                    Some(declares),
                    "the registry must forward declares_hf_media()={declares}"
                );
            }
        }
    }
}
