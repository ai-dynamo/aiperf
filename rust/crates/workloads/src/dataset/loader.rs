// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset loader contracts: sources, load configuration, raw rows, probes,
//! and the shared JSONL/probe helpers every format crate reads through.

use std::any::Any;
use std::borrow::Cow;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::fetch::{DatasetFetcher, HttpDatasetFetcher};
use crate::dataset::model::{ConversationContextMode, SessionId};
use aiperf_core::env::hf_route::HfRoute;
use aiperf_core::registry::registry_option::Capability;
use aiperf_core::registry::registry_option::CapabilityRequirement;
use aiperf_core::registry::registry_option::ConstraintSubject;
use aiperf_core::registry::registry_option::OptionConstraint;
use aiperf_core::registry::registry_option::RegistryCategory;
use aiperf_core::registry::registry_option::RegistryConstraintSet;
use aiperf_core::registry::registry_option::RegistryProjectionError;
use serde_json::value::RawValue;

pub mod file;
pub mod parquet;
pub mod single_turn;

#[cfg(test)]
pub(crate) fn assert_authored_fields_match_serde<T: serde::de::DeserializeOwned>(
    allowed: &[&str],
    shape_fields: &[&'static str],
) {
    struct FieldNames<'a>(&'a mut Vec<&'static str>);

    impl<'de> serde::Deserializer<'de> for FieldNames<'_> {
        type Error = serde::de::value::Error;

        fn deserialize_any<V: serde::de::Visitor<'de>>(
            self,
            _visitor: V,
        ) -> std::result::Result<V::Value, Self::Error> {
            Err(serde::de::Error::custom("expected struct fields"))
        }

        fn deserialize_struct<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            fields: &'static [&'static str],
            _visitor: V,
        ) -> std::result::Result<V::Value, Self::Error> {
            self.0.extend_from_slice(fields);
            Err(serde::de::Error::custom("recorded struct fields"))
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map enum identifier ignored_any
        }
    }

    let mut fields = Vec::new();
    assert!(T::deserialize(FieldNames(&mut fields)).is_err());
    fields.extend_from_slice(shape_fields);
    fields.sort_unstable();
    let mut allowed = allowed.to_vec();
    allowed.sort_unstable();
    assert_eq!(fields, allowed);
}

/// A local path, in-memory JSON value, or exact in-memory byte source.
#[derive(Debug, Clone)]
pub enum DatasetSource {
    /// File or format-defined directory.
    Path(PathBuf),
    /// Parsed inline configuration records.
    Inline(Value),
    /// Exact JSON/JSONL bytes supplied by an embedding application.
    Bytes(Bytes),
    /// Exact authored inline object, compacted onto one line. Unlike an
    /// array-derived JSONL row, this retains object topology for formats with
    /// object-defined grouping (for example random-pool named collections).
    InlineObject(Bytes),
    /// Generic remote JSON, JSONL, CSV, or Parquet URL.
    Url(String),
    /// Hugging Face Dataset Viewer rows source.
    HuggingFace {
        /// Repository identifier such as `openai/gsm8k`.
        dataset: String,
        /// Dataset configuration/subset.
        config: String,
        /// Dataset split.
        split: String,
        /// Optional row cap; absent downloads the full reported split.
        max_rows: Option<usize>,
        /// Optional Git revision. A configured revision is resolved to its
        /// immutable commit and loaded from repository artifacts, never the
        /// Dataset Viewer snapshot of `main`.
        revision: Option<String>,
    },
}

impl DatasetSource {
    /// Human-readable source label.
    ///
    /// A [`Self::Url`] is returned verbatim, so this is not safe for a
    /// user-facing diagnostic: use [`Self::redacted_label`] there. The raw
    /// form remains the identity/label for non-diagnostic callers.
    pub fn label(&self) -> String {
        match self {
            Self::Path(path) => path.display().to_string(),
            Self::Inline(_) | Self::InlineObject(_) => "inline dataset records".into(),
            Self::Bytes(_) => "in-memory dataset bytes".into(),
            Self::Url(url) => url.clone(),
            Self::HuggingFace {
                dataset,
                config,
                split,
                ..
            } => format!("Hugging Face {dataset}/{config}/{split}"),
        }
    }

    /// [`Self::label`] with credentials in a remote URL redacted.
    ///
    /// [`Self::label`] returns a [`Self::Url`] verbatim, so a source such as
    /// `https://user:password@host/data?token=secret` would carry its
    /// credentials into any user-facing diagnostic built from the label.
    /// Redaction reuses [`aiperf_core::model::exchange::redact::redact_url`] — the
    /// single shared redactor, which [`trace_source_label`] also reaches
    /// through this method — so the two cannot drift apart. Every other
    /// variant is already credential-free and is returned unchanged.
    pub fn redacted_label(&self) -> String {
        match self {
            Self::Url(url) => aiperf_core::model::exchange::redact::redact_url(url),
            _ => self.label(),
        }
    }
}

/// Inclusive millisecond timestamp window a trace loader applies to every row
/// before sessions are grouped (oracle `BaseTraceDatasetLoader.
/// _filter_and_cap_trace`), so a multi-turn session keeps exactly its
/// in-window rows.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TraceWindow {
    /// Inclusive start timestamp in milliseconds.
    pub start_ms: Option<f64>,
    /// Inclusive end timestamp in milliseconds.
    pub end_ms: Option<f64>,
}

/// Resolve the ambient Hub authority once, when a default acquisition policy
/// is constructed.
///
/// Viewer, whole-body, and streamed-shard stages read the endpoint from the
/// load's [`AcquisitionPolicy`] rather than consulting process-global
/// environment at their point of use.
pub(crate) fn hugging_face_endpoint() -> String {
    aiperf_core::env::read_raw("HF_ENDPOINT")
        .ok()
        .flatten()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_owned())
}

/// What a capped read established about the source past its cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowCapOutcome {
    /// The cap discarded at least one source row.
    Truncated,
    /// The capped read reached the end of the source.
    Exhausted,
    /// The requested rows were read, but the row past the cap could not be,
    /// so whether the cap discarded anything is unproven.
    Unknown,
}

/// Shared runtime fact about a capped read: whether it discarded rows, reached
/// the exact end of the source, or could not tell.
///
/// A streaming load normally drains past `max_rows` to refill the rows its
/// composer drops, so the composer sees the whole split and a shortfall there
/// is source exhaustion. A recovery route that returns one bounded batch
/// instead — the Hugging Face Viewer artifact fallback — cannot refill. Its
/// one-row probe records [`RowCapOutcome::Truncated`] only when it actually
/// read a row past the cap, and [`RowCapOutcome::Exhausted`] when the source
/// ended at or below it, so the composition does not recommend raising a cap
/// that could not add any rows. A probe that failed after the requested rows
/// were read records [`RowCapOutcome::Unknown`], so the composition claims
/// neither cause. An unrecorded outcome leaves the static build-path decision
/// unchanged
/// ([`crate::dataset::loaders::compose::ComposeConfig::row_cap_bounded_source`]).
///
/// The registry clears the cell before every build, so reusing a configuration
/// cannot inherit a previous build's fallback outcome.
#[derive(Debug, Clone, Default)]
pub(crate) struct RowCapBoundedSourceCell(Arc<std::sync::atomic::AtomicU8>);

impl RowCapBoundedSourceCell {
    /// Record that the cap actually discarded a row from the source.
    pub(crate) fn record_truncated(&self) {
        self.0.store(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record that the capped read reached the exact end of the source.
    pub(crate) fn record_exhausted(&self) {
        self.0.store(2, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record that the requested rows were read but the probe past the cap
    /// failed, so neither truncation nor exhaustion is proven.
    pub(crate) fn record_unknown(&self) {
        self.0.store(3, std::sync::atomic::Ordering::Relaxed);
    }

    /// The recorded outcome, or `None` when the loader has not recorded one.
    pub(crate) fn truncation_outcome(&self) -> Option<RowCapOutcome> {
        match self.0.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            1 => Some(RowCapOutcome::Truncated),
            2 => Some(RowCapOutcome::Exhausted),
            _ => Some(RowCapOutcome::Unknown),
        }
    }

    /// Reset for a fresh build. An outcome recorded by a previous build must
    /// not colour this one's shortfall diagnostic.
    pub(crate) fn clear(&self) {
        self.0.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether `other` is the same allocation, so a record made through one
    /// handle is what the other reads.
    ///
    /// Test-only: a build's contract is that the loader and the composition
    /// share one cell, and only a test needs to ask whether they actually do
    /// rather than infer it from the diagnostic the sharing produces.
    #[cfg(test)]
    pub(crate) fn shares_allocation_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Format-neutral loader settings plus an extension map for loader-specific knobs.
#[derive(Clone)]
pub struct LoadConfig {
    /// Dataset source.
    pub source: DatasetSource,
    /// Trace start timestamp, inclusive, in milliseconds.
    pub start_offset_ms: Option<f64>,
    /// Trace end timestamp, inclusive, in milliseconds.
    pub end_offset_ms: Option<f64>,
    /// Maximum retained input length.
    pub max_input_tokens: Option<u64>,
    /// Maximum output length, applied as a cap.
    pub max_output_tokens: Option<u32>,
    /// Maximum number of parsed rows retained before composition.
    pub max_rows: Option<usize>,
    /// Author-explicit entry count, at the format's own granularity.
    ///
    /// `Some` only when the user named the entry count directly
    /// (`--num-dataset-entries` or an authored `entries`), never when the
    /// `entries` scalar was backfilled from `--num-conversations` /
    /// `--request-count` (the oracle's `_entries_explicit` sentinel).
    /// Session-planned loaders (the
    /// `h_cua_perf` public dataset) take their first-N selection from this
    /// field; row-oriented loaders read [`Self::max_rows`] instead, so this
    /// is inert everywhere else.
    pub explicit_entries: Option<usize>,
    /// Window size for streaming ingestion: each batch of at most this many rows
    /// is loaded via [`DatasetLoader::load_window`], composed, and then
    /// [`LayeredSegmentBuilder::new_layer`] freezes the layer. When `None` (default)
    /// the full dataset is loaded in one pass via [`DatasetLoader::load`].
    ///
    /// Only a loader that declares [`DatasetLoader::supports_windowed_load`]
    /// streams: a loader that cannot advance a window is built in one pass, so
    /// this setting is inert for it rather than a source of duplicated rows.
    pub window_size: Option<usize>,
    /// User-selected conversation sampler, overriding the format preference.
    pub sampling_strategy: Option<String>,
    /// Format-specific validated options.
    pub options: Map<String, Value>,
    /// Endpoint-level extra request-field names visible to format loaders.
    ///
    /// Python loaders read these through `run.cfg.endpoint.extra`. Baseten uses
    /// them to reject fields its composer would replace after format detection;
    /// other loaders leave the set unread. Only names cross this boundary:
    /// values may be large or carry credentials and are never cloned or logged.
    pub endpoint_extra: HashSet<String>,
    /// Injected remote fetch/cache implementation.
    pub fetcher: Arc<dyn DatasetFetcher>,
    /// Optional bearer token for gated sources. It is never included in cache keys
    /// or diagnostics.
    pub bearer_token: Option<String>,
    /// Root randomness used by loaders that must sample before composition.
    pub rng_root: aiperf_core::rng::RngRoot,
    /// Whether the embedding composition requires exact token IDs.
    ///
    /// Exact-payload loaders use this to keep the full decoded `Value` row for
    /// the token-native path instead of the cheaper typed view, so that path
    /// pays one parse rather than a typed decode plus a re-parse. Loaders that
    /// do not consume a decoded row ignore it.
    pub requires_raw_token_ids: bool,
    /// Acquisition route for a Hugging Face source.
    ///
    /// Resolved from `AIPERF_DATASET_HF_ROUTE` at config validation and carried
    /// here so the acquisition code never reads process-global state. The
    /// default ([`HfRoute::Viewer`]) preserves the pre-selector behaviour for
    /// every source that does not set it.
    pub hf_route: HfRoute,
    /// Whether the selected format's rows can carry media even when the
    /// authored options omit the media column.
    ///
    /// The registry sets this from [`DatasetLoader::declares_hf_media`], so a
    /// format that defaults its media column (for example `hf_asr`'s
    /// `audio_column`) is still classified as a media corpus by the `auto`
    /// acquisition route.
    pub hf_format_declares_media: bool,
    /// Whether acquisition may reach the network or must be served from
    /// verified caches alone.
    ///
    /// Set by the host that owns the policy (the embedding seam's
    /// `HostEnvironment::offline`) and carried here so the acquisition code
    /// never infers it from process-global state. The default
    /// ([`AcquisitionPolicy::Network`]) preserves the online behaviour.
    ///
    /// The policy is also the single owner of the load's Hugging Face
    /// authority ([`AcquisitionPolicy::hf_endpoint`]): every Viewer,
    /// whole-body, and streamed-shard stage reads it from here, so copying the
    /// policy onto a nested load carries the endpoint with it.
    pub acquisition: AcquisitionPolicy,
    /// Runtime channel for a recovery route that returns one row-cap-bounded
    /// batch instead of an ordinary capped read or a streaming cursor.
    ///
    /// The public builder attaches this to every capped build, including a
    /// whole load whose Viewer request can fall back to artifacts. It shares
    /// one [`RowCapBoundedSourceCell`] with the composition so the shortfall
    /// diagnostic can tell a cap truncation from source exhaustion. `None` for
    /// an uncapped load or a caller-built configuration without that shared
    /// cell. See [`RowCapBoundedSourceCell`].
    pub(crate) row_cap_bounded_source_cell: Option<RowCapBoundedSourceCell>,
}

/// Whether a dataset load may reach the network.
#[derive(Clone, PartialEq, Eq)]
pub enum AcquisitionPolicy {
    /// Acquire through the source's own online route, using caches where the
    /// route allows.
    Network {
        /// Hugging Face authority captured by the host for this acquisition.
        /// Every load and remote-materialization constraint uses this value
        /// instead of re-reading the process environment.
        hf_endpoint: String,
        /// Host-selected remote-file cache root. `None` leaves selection to
        /// the resolver's documented ambient default.
        remote_cache_dir: Option<PathBuf>,
        /// Whether a download lane may attach the ambient `.netrc` Basic-auth
        /// credential under its own native policy. `true` keeps each lane's
        /// native decision; `false` (hosted acquisition) never consults
        /// `.netrc`, whatever the lane or `AIPERF_HTTP_TRUST_ENV` would select.
        ambient_netrc: bool,
    },
    /// Serve every acquisition from verified caches only; a source that
    /// cannot be proven cached fails closed and nothing is fetched.
    CacheOnly {
        /// Hugging Face authority captured by the host for this acquisition.
        /// The offline precheck and the actual load key their metadata with
        /// this same value, even when ambient `HF_ENDPOINT` differs or is unset.
        hf_endpoint: String,
        /// The Hugging Face hub cache root a Hugging Face source resolves
        /// against. `None` means the host has no resolvable hub cache, so a
        /// Hugging Face source fails closed rather than falling back to an
        /// ambient cache root.
        hf_hub_cache: Option<PathBuf>,
        /// Host-selected remote-file cache root used consistently by the
        /// offline precheck and actual remote-file materialization.
        remote_cache_dir: Option<PathBuf>,
    },
}

impl std::fmt::Debug for AcquisitionPolicy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hf_endpoint = aiperf_core::model::exchange::redact::redact_url(self.hf_endpoint());
        match self {
            Self::Network {
                hf_endpoint: _,
                remote_cache_dir,
                ambient_netrc,
            } => formatter
                .debug_struct("Network")
                .field("hf_endpoint", &hf_endpoint)
                .field("remote_cache_dir", remote_cache_dir)
                .field("ambient_netrc", ambient_netrc)
                .finish(),
            Self::CacheOnly {
                hf_endpoint: _,
                hf_hub_cache,
                remote_cache_dir,
            } => formatter
                .debug_struct("CacheOnly")
                .field("hf_endpoint", &hf_endpoint)
                .field("hf_hub_cache", hf_hub_cache)
                .field("remote_cache_dir", remote_cache_dir)
                .finish(),
        }
    }
}

impl Default for AcquisitionPolicy {
    fn default() -> Self {
        Self::Network {
            hf_endpoint: hugging_face_endpoint(),
            remote_cache_dir: None,
            ambient_netrc: true,
        }
    }
}

impl AcquisitionPolicy {
    /// Whether this policy forbids every network acquisition.
    pub fn is_cache_only(&self) -> bool {
        matches!(self, Self::CacheOnly { .. })
    }

    /// Whether a download lane may attach the ambient `.netrc` credential
    /// under its native policy. A cache-only policy sends nothing, so it
    /// never permits one.
    pub fn permits_ambient_netrc(&self) -> bool {
        match self {
            Self::Network { ambient_netrc, .. } => *ambient_netrc,
            Self::CacheOnly { .. } => false,
        }
    }

    /// The Hugging Face authority the host captured for this acquisition.
    pub fn hf_endpoint(&self) -> &str {
        match self {
            Self::Network { hf_endpoint, .. } | Self::CacheOnly { hf_endpoint, .. } => hf_endpoint,
        }
    }

    /// The host-selected remote-file cache root, when the host supplied one.
    pub fn remote_cache_dir(&self) -> Option<&std::path::Path> {
        match self {
            Self::Network {
                remote_cache_dir, ..
            }
            | Self::CacheOnly {
                remote_cache_dir, ..
            } => remote_cache_dir.as_deref(),
        }
    }
}

/// The concrete Hugging Face acquisition route a load will take.
///
/// [`LoadConfig::resolve_hf_acquisition_route`] turns the operator-selectable
/// [`HfRoute`] plus the source's configured revision into this value, so the
/// acquisition code never re-derives the policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfAcquisitionRoute<'a> {
    /// Read the Dataset Viewer `/rows` API.
    Viewer,
    /// Read the repository artifacts at `revision` (a configured pin, or
    /// `main` when `auto` selected the route for an unpinned text-only source).
    Artifact {
        /// The revision to resolve to an immutable commit.
        revision: &'a str,
    },
}

/// The media-column option and the value a format supplies when the authored
/// options omit it.
///
/// `None` means the format has no defaulted media column. This is the one
/// owner of that mapping: the acquisition route's media classification and the
/// distributed controller's media-materialization check both read it, so the
/// two cannot disagree. The format ids sit in the format-agnostic core because
/// the controller has no loader registry; each owning format crate's
/// `declares_hf_media` test pins the mapping's key to its loader, and the
/// `media_column_tests` module here pins the values. A key drift therefore fails
/// in the loader's test rather than silently changing the `auto` route, and a
/// value drift fails here rather than silently changing the controller's
/// `media_key`.
pub fn default_media_column(format: &str) -> Option<(&'static str, &'static str)> {
    match format {
        "mmvu" => Some(("video_column", "video")),
        "hf_asr" => Some(("audio_column", "audio")),
        _ => None,
    }
}

/// Whether a format's options name a media column, or the format itself
/// declares that it carries media.
///
/// The artifact route reads stored column values, so a media column arrives as
/// inline bytes and is framed as a base64 `data:` URL instead of the Viewer's
/// asset URL reference. `auto` uses this to keep media corpora on the Viewer.
/// `hf_format_declares_media` covers a format that defaults its media column
/// and therefore omits it from `options`.
fn has_media_columns(config: &LoadConfig) -> bool {
    config.hf_format_declares_media
        || ["image_column", "video_column", "audio_column"]
            .iter()
            .any(|column| config.options.contains_key(*column))
}

/// Resolve a HuggingFace access token the way the oracle does.
///
/// The precedence is owned by `aiperf_core::hf_credentials` so the dataset loader,
/// the tokenizer downloader, and the streaming credential authority cannot
/// drift apart.
fn resolve_hf_token() -> Option<String> {
    aiperf_core::hf_credentials::resolve_hf_token()
}

/// Thousands-separated integer rendering, matching CPython's `{:,}`.
pub fn comma_grouped(value: u64) -> String {
    comma_group_str(&value.to_string())
}

pub fn comma_group_str(digits: &str) -> String {
    let mut grouped = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(ch);
    }
    grouped
}

/// CPython `{:,.1f}`: one decimal, thousands-separated integer part.
pub fn comma_grouped_f1(value: f64) -> String {
    let rendered = format!("{value:.1}");
    match rendered.split_once('.') {
        Some((int_part, frac_part)) => format!("{}.{frac_part}", comma_group_str(int_part)),
        None => rendered,
    }
}

/// Oracle row-type literal enforcement (`type: Literal[...]` on the pinned
/// models): a row
/// carrying a `type` field must name this format; an absent field is accepted.
/// This is the explicit-format path's check — auto-detection's `can_load`
/// already gates on the literal, but explicit `--custom-dataset-type` bypasses
/// it, so the loaders reject mismatched rows here.
pub fn refuse_mismatched_row_type(
    value: &Value,
    origin: &impl std::fmt::Display,
    expected: &str,
) -> Result<()> {
    if let Some(kind) = value.get("type") {
        let ok = kind.as_str() == Some(expected);
        if !ok {
            return Err(DatasetError::Validation(format!(
                "{origin}: row type {kind} is incompatible with the {expected} loader"
            )));
        }
    }
    Ok(())
}

/// CPython `str()` of the oracle's `int | None` fixed-schedule offsets
/// (`2000`, or `None` when the bound is unset); the native millisecond window
/// stores them as `f64` populated from the integer CLI flags.
pub fn offset_arg_display(offset: Option<f64>) -> String {
    match offset {
        None => "None".to_owned(),
        Some(value) if value.is_finite() && value.fract() == 0.0 => format!("{}", value as i64),
        Some(value) => value.to_string(),
    }
}

/// The `{source}` in [`everything_filtered_message`]: the oracle prints its
/// loader filename, the path the trace loader was given; inline records
/// render as `<inline records>`.
pub fn trace_source_label(source: &DatasetSource) -> String {
    match source {
        // A remote source can embed credentials in the authority or query;
        // the label lands in user-facing diagnostics, so redact it (the
        // oracle only ever prints a local filename here). The remote and
        // local arms are exactly [`DatasetSource::redacted_label`], which
        // owns the redaction.
        DatasetSource::Path(_) | DatasetSource::Url(_) => source.redacted_label(),
        _ => "<inline records>".to_owned(),
    }
}

/// The oracle's `BaseTraceDatasetLoader._everything_filtered_message`:
/// why the offset window left no trace entry, naming each filter that fired.
/// Raised rather than passed on: an empty dataset would otherwise fail later
/// with an unrelated error, and a benchmark of zero requests measures nothing.
/// Callers raise it only when the result is empty AND the offset window
/// skipped at least one entry — a max_isl-only or genuinely empty source keeps
/// its existing behavior, exactly as the oracle gates on `_skipped_traces`.
pub fn everything_filtered_message(
    source_label: &str,
    skipped_offsets: u64,
    skipped_max_isl: u64,
    start_offset_ms: Option<f64>,
    end_offset_ms: Option<f64>,
    max_isl_cap: Option<u64>,
) -> String {
    let mut reasons = Vec::new();
    if skipped_offsets > 0 {
        reasons.push(format!(
            "{} outside the fixed-schedule offset window (start {} ms, end {} ms); check \
         --fixed-schedule-start-offset and --fixed-schedule-end-offset against the \
         trace's timestamps",
            comma_grouped(skipped_offsets),
            offset_arg_display(start_offset_ms),
            offset_arg_display(end_offset_ms),
        ));
    }
    // Skip counts above zero imply the cap was configured: the counting sites
    // only increment under `is_some_and(|cap| length > cap)`.
    if skipped_max_isl > 0
        && let Some(cap) = max_isl_cap
    {
        reasons.push(format!(
            "{} over max_isl of {cap}",
            comma_grouped(skipped_max_isl)
        ));
    }
    format!(
        "No trace entries remain in {source_label} after filtering: {}.",
        reasons.join("; ")
    )
}

impl LoadConfig {
    /// Filter trace rows to `window` before grouping.
    #[must_use]
    pub fn with_trace_window(mut self, window: TraceWindow) -> Self {
        self.start_offset_ms = window.start_ms;
        self.end_offset_ms = window.end_ms;
        self
    }

    /// Construct default settings for one source.
    pub fn new(source: DatasetSource) -> Self {
        Self {
            source,
            start_offset_ms: None,
            end_offset_ms: None,
            max_input_tokens: None,
            max_output_tokens: None,
            max_rows: None,
            explicit_entries: None,
            window_size: None,
            sampling_strategy: None,
            options: Map::new(),
            endpoint_extra: HashSet::new(),
            fetcher: Arc::new(HttpDatasetFetcher::default()),
            bearer_token: resolve_hf_token(),
            rng_root: aiperf_core::rng::RngRoot::new(None),
            requires_raw_token_ids: false,
            hf_route: HfRoute::Viewer,
            hf_format_declares_media: false,
            acquisition: AcquisitionPolicy::default(),
            row_cap_bounded_source_cell: None,
        }
    }

    /// Apply the host's complete acquisition context to this load.
    ///
    /// The policy (which owns the Hub endpoint identity) and the credential
    /// behavior of the fetcher travel together so no downstream stage
    /// recaptures a different ambient Hub authority.
    pub fn apply_acquisition(&mut self, acquisition: &AcquisitionPolicy) {
        if !acquisition.permits_ambient_netrc() {
            self.fetcher = Arc::new(HttpDatasetFetcher::default().with_trust_env(false));
        }
        self.acquisition = acquisition.clone();
    }

    /// Resolve the concrete acquisition route for a Hugging Face source.
    ///
    /// `revision` is the source's configured pin, if any. The result is
    /// [`HfAcquisitionRoute::Viewer`] or [`HfAcquisitionRoute::Artifact`]; the
    /// three operator-selectable [`HfRoute`] values resolve as:
    ///
    /// - `viewer` (default): the Viewer, except that a configured revision
    ///   still reads the pinned artifacts — the pre-selector behaviour.
    /// - `artifact`: the pinned artifacts. An unpinned source fails closed
    ///   rather than silently falling back to the Viewer, because the operator
    ///   asked for a route this source cannot take.
    /// - `auto`: the artifacts only when the format has no media column and the
    ///   source names explicit coordinates. The artifact route inlines media as
    ///   base64 `data:` URLs, so `auto`'s own selection never picks it for a
    ///   corpus carrying an image, video, or audio column. It also needs a
    ///   concrete `config`/`split`, which the Viewer resolves from `/info`; an
    ///   unresolved unpinned source therefore stays on the Viewer. That
    ///   coordinate check is the only fallback `auto` performs: once it selects
    ///   the artifacts, an acquisition failure is surfaced rather than retried
    ///   on the Viewer. A configured revision still reads the artifacts even on
    ///   a media corpus or an unresolved source: the pin selected that route,
    ///   not `auto`.
    ///
    /// Under [`AcquisitionPolicy::CacheOnly`] every selector reads the pinned
    /// artifacts, and an unpinned source fails closed: the Viewer has no
    /// verified cache and `main` has no immutable identity.
    ///
    /// The unpinned `auto` artifact read uses `main`, so it is not reproducible
    /// across fetches. Two reachable sources fail on that read where the Viewer
    /// succeeds, and `auto` surfaces the failure instead of falling back:
    ///
    /// 1. A repository whose default branch is not `main`: the revision
    ///    metadata request for `main` fails.
    /// 2. A repository with no supported Parquet/JSON/JSONL/CSV file for the
    ///    requested config and split: the artifact route reports that, while the
    ///    Viewer can still serve the dataset.
    ///
    /// Pin a revision to make the route explicit and reproducible.
    ///
    /// # Loader exemption
    ///
    /// A loader that has no Dataset Viewer path at all — `h_cua_perf` downloads
    /// its manifest and trace artifacts directly — bypasses this resolution. It
    /// still calls [`Self::require_pinned_hf_revision`], so `artifact` fails
    /// closed for an unpinned source, but `viewer` and `auto` read those
    /// artifacts at `main`, exactly as before the selector existed.
    pub fn resolve_hf_acquisition_route<'a>(
        &self,
        dataset: &str,
        subset: &str,
        split: &str,
        revision: Option<&'a str>,
    ) -> Result<HfAcquisitionRoute<'a>> {
        let pinned = revision.map(|revision| HfAcquisitionRoute::Artifact { revision });
        // Cache-only acquisition has no Viewer cache and no immutable identity
        // for an unpinned source, so it reads only the pinned artifacts.
        if self.acquisition.is_cache_only() {
            return pinned.ok_or_else(|| {
                DatasetError::Validation(format!(
                    "offline mode: Hugging Face dataset {dataset:?} (config {subset:?}, split \
                     {split:?}) has no pinned revision; cache-only acquisition cannot use the \
                     Dataset Viewer. Pin a revision or pass a local file"
                ))
            });
        }
        match self.hf_route {
            HfRoute::Viewer => Ok(pinned.unwrap_or(HfAcquisitionRoute::Viewer)),
            HfRoute::Artifact => {
                self.require_pinned_hf_revision(dataset, subset, split, revision)?;
                pinned.ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "Hugging Face dataset {dataset:?} (config {subset:?}, split {split:?}) \
                         has no pinned revision for the artifact route"
                    ))
                })
            }
            HfRoute::Auto => {
                // The artifact route needs explicit coordinates; the Viewer
                // resolves them from `/info`. Staying on the Viewer here is the
                // only fallback `auto` performs.
                let coordinates_resolved = !subset.is_empty() && !split.is_empty();
                if !coordinates_resolved || has_media_columns(self) {
                    Ok(pinned.unwrap_or(HfAcquisitionRoute::Viewer))
                } else {
                    Ok(HfAcquisitionRoute::Artifact {
                        revision: revision.unwrap_or("main"),
                    })
                }
            }
        }
    }

    /// Refuse `AIPERF_DATASET_HF_ROUTE=artifact` on a source with no pinned
    /// revision.
    ///
    /// [`Self::resolve_hf_acquisition_route`] applies this for the tabular
    /// acquisition path. A loader that always reads repository artifacts and
    /// therefore bypasses that resolution (see the loader exemption on
    /// [`Self::resolve_hf_acquisition_route`]) calls this directly, so the
    /// selector's fail-closed contract still holds for its source.
    pub fn require_pinned_hf_revision(
        &self,
        dataset: &str,
        subset: &str,
        split: &str,
        revision: Option<&str>,
    ) -> Result<()> {
        if self.hf_route == HfRoute::Artifact && revision.is_none() {
            return Err(DatasetError::Validation(format!(
                "AIPERF_DATASET_HF_ROUTE=artifact requires a pinned revision, but Hugging \
                 Face dataset {dataset:?} (config {subset:?}, split {split:?}) has none. Set \
                 the dataset's `revision` (CLI `--hf-revision`) to a commit or tag, or set \
                 AIPERF_DATASET_HF_ROUTE=viewer (the default) to use this source's default \
                 acquisition path."
            )));
        }
        Ok(())
    }

    /// Refuse a direct URL acquisition under [`AcquisitionPolicy::CacheOnly`].
    ///
    /// A [`DatasetSource::Url`] body has no verified cache identity — no pinned
    /// revision or digest proves a stored copy is the authored bytes — so a
    /// cache-only load cannot serve it and must not fetch it. Every loader that
    /// fetches a URL source itself calls this before touching the fetcher, so
    /// the load fails closed even when no offline precheck ran. The diagnostic
    /// names the redacted source label, never the authored URL.
    pub fn refuse_cache_only_url(&self) -> Result<()> {
        if self.acquisition.is_cache_only() && matches!(self.source, DatasetSource::Url(_)) {
            return Err(DatasetError::Validation(format!(
                "offline mode: URL dataset {:?} cannot be acquired under the cache-only \
                 acquisition policy; fetch it and pass a local file instead",
                self.source.redacted_label()
            )));
        }
        Ok(())
    }

    /// Set the root randomness used by loaders that sample before composition.
    ///
    /// Registry composition injects its [`ComposeConfig`] root automatically;
    /// direct [`DatasetLoader::load`] callers use this method to select the same
    /// deterministic stream explicitly.
    pub fn with_rng_root(mut self, rng_root: aiperf_core::rng::RngRoot) -> Self {
        self.rng_root = rng_root;
        self
    }

    /// Validate format-neutral loader settings before source acquisition.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("start_offset_ms", self.start_offset_ms),
            ("end_offset_ms", self.end_offset_ms),
        ] {
            if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err(DatasetError::Validation(format!(
                    "{name} must be finite and non-negative"
                )));
            }
        }
        if self
            .start_offset_ms
            .zip(self.end_offset_ms)
            .is_some_and(|(start, end)| start > end)
        {
            return Err(DatasetError::Validation(
                "start_offset_ms must be <= end_offset_ms".into(),
            ));
        }
        if self.max_input_tokens == Some(0) || self.max_output_tokens == Some(0) {
            return Err(DatasetError::Validation(
                "max_input_tokens and max_output_tokens must be positive when configured".into(),
            ));
        }
        if self.max_rows == Some(0) {
            return Err(DatasetError::Validation(
                "max_rows must be positive when configured".into(),
            ));
        }
        if self.window_size == Some(0) {
            return Err(DatasetError::Validation(
                "window_size must be positive when configured".into(),
            ));
        }
        if self
            .sampling_strategy
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err(DatasetError::Validation(
                "sampling_strategy cannot be empty".into(),
            ));
        }
        Ok(())
    }
}

impl std::fmt::Debug for LoadConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let row_cap_bounded_source = self
            .row_cap_bounded_source_cell
            .as_ref()
            .map(RowCapBoundedSourceCell::truncation_outcome);
        f.debug_struct("LoadConfig")
            .field("source", &self.source)
            .field("start_offset_ms", &self.start_offset_ms)
            .field("end_offset_ms", &self.end_offset_ms)
            .field("max_input_tokens", &self.max_input_tokens)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("max_rows", &self.max_rows)
            .field("explicit_entries", &self.explicit_entries)
            .field("window_size", &self.window_size)
            .field("sampling_strategy", &self.sampling_strategy)
            .field("options", &self.options)
            // Only the key count is exposed; no extra values cross this boundary.
            .field("endpoint_extra", &self.endpoint_extra.len())
            .field("fetcher", &"dyn DatasetFetcher")
            .field(
                "bearer_token",
                &self.bearer_token.as_ref().map(|_| "<redacted>"),
            )
            .field("requires_raw_token_ids", &self.requires_raw_token_ids)
            .field("hf_route", &self.hf_route)
            .field("hf_format_declares_media", &self.hf_format_declares_media)
            .field("acquisition", &self.acquisition)
            .field("row_cap_bounded_source_cell", &row_cap_bounded_source)
            .finish()
    }
}

/// Source coordinate retained on every parsed row.
///
/// The source path is a shared handle rather than an owned [`PathBuf`]: one
/// file-backed load builds the handle once and clones it per row, so a
/// constant path costs a refcount bump per row instead of a fresh allocation.
/// Equality and [`std::fmt::Display`] still see a plain path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowOrigin {
    /// One-based JSONL or CSV line.
    FileLine {
        /// Source path, shared by every row a reader frames from that file.
        ///
        /// A per-row `PathBuf` costs one allocation, one copy of the path, and
        /// one free for every record; a corpus with millions of rows pays that
        /// per record even though the path is identical. The `Arc` makes the
        /// per-row cost one refcount bump, and value equality is unchanged
        /// because `Arc<T>` compares its contents.
        path: Arc<Path>,
        /// One-based line number.
        line: usize,
    },
    /// Zero-based inline record index.
    Inline {
        /// Record index.
        index: usize,
    },
    /// JSON pointer within a whole-file object.
    JsonPointer {
        /// Source path when file-backed, shared by every row of that file.
        path: Option<Arc<Path>>,
        /// RFC 6901-style pointer.
        pointer: String,
    },
    /// One zero-based row of a local Parquet file.
    ParquetRow {
        /// Source path, shared by every row read from that file.
        path: Arc<Path>,
        /// Zero-based row index within that file.
        row: usize,
    },
}

impl std::fmt::Display for RowOrigin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FileLine { path, line } => write!(f, "{}:{line}", path.display()),
            Self::Inline { index } => write!(f, "inline record {index}"),
            Self::JsonPointer { path, pointer } => match path {
                Some(path) => write!(f, "{}:{pointer}", path.display()),
                // A remote coordinate already names its source (`hf://…`,
                // `http(s)://…`); prefixing it `inline JSON:` would misdescribe
                // a fetched row as an in-memory pointer.
                None if names_remote_source(pointer) => write!(f, "{pointer}"),
                None => write!(f, "inline JSON:{pointer}"),
            },
            Self::ParquetRow { path, row } => {
                write!(f, "{}: parquet row {row}", path.display())
            }
        }
    }
}

/// Whether a `JsonPointer` string already names a remote source.
///
/// A remote row's pointer is built as `{label}#/{index}`, where the label is an
/// `hf://` reference or a redacted `http(s)://` URL. Those name the source
/// themselves, so they render without the `inline JSON:` prefix. A local or
/// in-memory pointer is a bare JSON pointer and keeps it.
fn names_remote_source(pointer: &str) -> bool {
    ["hf://", "http://", "https://"]
        .iter()
        .any(|scheme| pointer.starts_with(scheme))
}

/// One parsed format row, retaining exact wire bytes where replay requires them.
#[derive(Debug, Clone)]
pub struct RawRow {
    /// Decoded value used for validation and canonical field access.
    ///
    /// Producers that hand a typed channel to their paired composer set this to
    /// [`Value::Null`]: the row's content lives in [`Self::typed`] instead. A
    /// consumer reading `value` for such a row sees `Null`, not the payload —
    /// read the typed channel. The pairing is a loader/composer convention the
    /// compiler does not enforce, so a new consumer must establish it.
    ///
    /// Such a producer retains [`Self::wire`] only when its paired composer
    /// replays the authored bytes; a typed-channel loader whose composer reads
    /// only the typed payload may leave it `None` (sharegpt does). A generic
    /// consumer must not assume `wire` is present on a typed-channel row.
    pub value: Value,
    /// Exact authored object bytes for raw replay or raw-message interning.
    ///
    /// A whole-file reader may leave this empty when the format's loader and
    /// composer never read it, which releases the shared source buffer once
    /// every row is decoded (see [`WireRetention`]). A consumer that replays
    /// authored bytes must require it instead of assuming it is present.
    /// `None` therefore means "not retained", not "the row had no authored
    /// bytes".
    pub wire: Option<Bytes>,
    /// Authored session identifier, when the format exposes one outside `value`.
    pub session_id: Option<SessionId>,
    /// Loader-private grouping key for rows that form one conversation.
    pub group_key: Option<String>,
    /// Format-private pre-parsed row handed from a loader to its paired
    /// composer, sparing the composer a second parse of `wire`/`value`.
    /// `None` for producers without a typed channel; composers must keep
    /// their generic parse as the fallback.
    pub typed: Option<TypedRowPayload>,
    /// Whole-source scope a file-streaming loader derived from the bytes it
    /// already read: the first 16 hex digits of the source file's SHA-256.
    /// Paired composers use it instead of reopening the source; `None` makes
    /// them fall back to reading the file.
    pub source_scope: Option<Arc<str>>,
    /// Source coordinate.
    pub origin: RowOrigin,
}

/// A loader's pre-parsed, validated row for its paired composer.
///
/// Variants are per-format: a composer consumes its paired loader's variant.
/// `None` selects the generic parse fallback; another format's typed row is not
/// a valid input to the loader/composer pairing.
#[derive(Debug, Clone)]
pub enum TypedRowPayload {
    /// One validated `mooncake_trace` row.
    Mooncake(Box<MooncakeRow>),
    /// One validated exact-payload (`raw_payload` / `inputs_json`) row.
    RawPayload(Box<RawPayloadRow>),
    /// One sharegpt row's `conversations` column in owned form.
    Sharegpt(Box<SharegptRow>),
    /// One SPEED-Bench row's fixed columns.
    SpeedBench(Box<SpeedBenchRow>),
    /// One spec_bench row's `turns` column.
    SpecBench(Box<SpecBenchRow>),
    /// One `mt_bench` row's `prompt` column.
    MtBench(Box<MtBenchRow>),
    /// One validated `bailian_trace` row.
    Bailian(Box<BailianRow>),
    /// One validated `burst_gpt_trace` CSV row.
    Burst(Box<BurstRow>),
    /// One `hf_instruction_response` row's prompt column in owned form.
    HfInstruction(Box<HfInstructionRow>),
    /// One `sagemaker_data_capture` record's load-side scalars.
    SageMaker(Box<SageMakerRow>),
    /// One validated `single_turn` row.
    SingleTurn(Box<single_turn::SingleTurnRow>),
    /// One validated `baseten_trace` row.
    Baseten(Box<BasetenRow>),
}

/// One `sagemaker_data_capture` record's load-side scalars.
///
/// The loader reads these three values out of a capture's request header and
/// output envelope; the composer reads them back. They ride the typed channel
/// so a conforming record never also materializes a three-key `Value` map for
/// the composer to look up again. A row without this payload (a foreign or
/// hand-built row) keeps the generic `value` read.
#[derive(Debug, Clone, Copy, Default)]
pub struct SageMakerRow {
    /// Absolute inference timestamp (ms), normalized to the corpus minimum.
    pub timestamp_ms: f64,
    /// Recorded prompt-token count, when the capture's output reported one.
    pub input_length: Option<u64>,
    /// Requested output length, when the captured request declared one.
    pub output_length: Option<u64>,
}

/// One `baseten_trace` row, mutated in place as replay timing is derived.
///
/// The loader already holds this shape — the columnar read decodes straight
/// into it — so it rides [`RawRow::typed`] to the paired composer instead of
/// being re-encoded as a `serde_json::Value` object and decoded back. That
/// intermediate object cost one `Map` plus a `String` key per member per row
/// and carried no information the row did not already have.
#[derive(Debug, Clone)]
pub struct BasetenRow {
    /// Authored prompt text.
    pub prompt: String,
    /// Authored input token count.
    pub input_tokens: u64,
    /// Authored output token count.
    pub output_tokens: u64,
    /// Authored per-request hash identities.
    pub total_hashes: Vec<i64>,
    /// Session id the capture recorded, when it recorded one.
    pub provided_session_id: Option<String>,
    /// Session id derived from the capture's request chain.
    pub poor_man_session_id: Option<String>,
    /// End-to-end latency the capture recorded.
    pub duration_e2e_ms: Option<f64>,
    /// Time-to-first-token the capture recorded.
    pub duration_ttft_ms: Option<f64>,
    /// Cached-token reference the capture recorded.
    pub cached_tokens_reference: Option<u64>,
    /// Cache block size the capture recorded.
    pub block_size: Option<usize>,
    /// Normalized (min-subtracted, speedup-scaled) timestamp in ms. Cleared
    /// to `None` for closed-loop continuation turns once back-pressure
    /// converts the gap into `delay`.
    pub timestamp: Option<f64>,
    /// Inter-turn delay derived from back-pressure. Always `None` when the
    /// loader hands the row over; composition fills it in.
    pub delay: Option<f64>,
    /// Recorded output length, floored to at least 1 (canceled requests
    /// record `output_tokens=0`, but a request needs `max_tokens >= 1`).
    pub output_length: u32,
}

/// A format's per-row typed decoder, applied by a source-agnostic reader.
///
/// The generic readers (`load_public_rows` and its URL, Hugging Face `/rows`,
/// and revision-file branches) build a `serde_json::Value` tree per row. A
/// format whose composer reads the typed channel hands one of these to the
/// Hugging Face crate's `load_public_rows_typed` instead, and the reader calls
/// it with the row's position in the read and the row's authored bytes — one
/// JSONL line, or one served row object's exact text.
///
/// `None` means "this row is not the typed shape": the reader keeps the
/// generic `Value` row for it, so every row the decoder declines still gets
/// the diagnostic the generic path always produced. The decoder therefore
/// never has to reproduce an error, only the accepted shape.
///
/// The index is the emitted row's position, not a line number: a format that
/// reports something about "the first row" can key on `0` without the reader
/// having to expose its framing, and a reader that restarts (the Hugging Face
/// `/rows` attempt falling back to a revision download) restarts the index
/// too.
///
/// `Arc` rather than a borrow so a reader that moves rows onto a blocking
/// worker can carry the decoder with it; the download-only step carries no
/// decoder.
pub type TypedRowDecoder =
    std::sync::Arc<dyn Fn(usize, &[u8]) -> Option<TypedRowPayload> + Send + Sync>;

/// One SPEED-Bench message's authored `role` and `content`.
///
/// Both are zero-copy slices of the corpus buffer the loader read, so a message
/// costs no string allocation and no copy. The loader decodes them through a
/// borrowed `&str` first, which is what guarantees they are valid UTF-8.
#[derive(Debug, Clone)]
pub struct SpeedBenchMessage {
    /// Authored `role` text.
    pub role: Bytes,
    /// Authored `content` text.
    pub content: Bytes,
}

/// One SPEED-Bench row decoded without a `serde_json::Value` tree.
///
/// SPEED-Bench rows have a fixed three-column shape, so a row never needs a
/// dynamic map. The loader decodes each authored JSONL line straight into this
/// shape and leaves [`RawRow::value`] `Null`; the paired composer reads the
/// typed channel. A row that does not match the shape exactly is left on the
/// generic `Value` path so the composer reports the diagnostic it always did.
#[derive(Debug, Clone, Default)]
pub struct SpeedBenchRow {
    /// Authored `question_id` text.
    pub question_id: Bytes,
    /// Authored `category` text.
    pub category: Bytes,
    /// Authored `messages` array, in order.
    pub messages: Vec<SpeedBenchMessage>,
}

/// One spec_bench row's `turns` column.
///
/// Each turn is a zero-copy slice of the corpus buffer, decoded through a
/// borrowed `&str` so it is known-valid UTF-8. Rows whose `turns` member is not
/// an array of strings stay on the generic `Value` path, which is where the
/// oracle's non-string element rendering lives.
#[derive(Debug, Clone, Default)]
pub struct SpecBenchRow {
    /// Authored turn texts, in order. Empty when the row has no `turns` array.
    pub turns: Vec<Bytes>,
}

/// One `mt_bench` row's `prompt` column.
///
/// The prompt-list composer reads only this column, so a local JSONL corpus
/// decodes straight into it instead of into a `serde_json::Value` tree the
/// composer would read the column out of and then drop. Each turn is a
/// zero-copy slice of the corpus buffer, decoded through a borrowed `&str` so it
/// is known-valid UTF-8. A row this shape cannot represent — no `prompt`, an
/// empty `prompt`, a non-string element, or a string that cannot be borrowed
/// unescaped — stays on the generic `Value` path, which is where the composer's
/// missing-column diagnostic and the oracle's non-string element rendering live.
#[derive(Debug, Clone, Default)]
pub struct MtBenchRow {
    /// Authored prompt turns, in order. Never empty on the typed channel.
    pub prompts: Vec<Bytes>,
}

/// Bailian JSONL row. Numeric fields take the oracle's pydantic-2 lax
/// coercion: strings, booleans, and integral floats parse exactly
/// as `BailianTrace` accepts them (under `AIPerfBaseModel`'s default lax
/// mode) — `chat_id='1'`, `timestamp='1.5'`, `input_length='16.0'`,
/// `output_length=true`, `hash_ids=['1']`.
///
/// The streaming loader decodes each authored line straight into this shape
/// and hands it to the paired composer, so neither pass materializes the
/// per-row `serde_json::Value` tree or retains a copy of the line bytes.
///
/// The decode is written out rather than derived so every member the row does
/// not read is still validated under the rules the discarded `Value` decode
/// applied. A derived decode drops unknown members through
/// `serde::de::IgnoredAny`, which skips numbers and nesting lexically and so
/// accepts a row the `Value` reader rejected as out of range or too deep.
#[derive(Debug, Clone)]
pub struct BailianRow {
    /// Session identifier of the row's chat.
    pub chat_id: i64,
    /// Parent chat identifier; `-1` (the default) roots a conversation.
    pub parent_chat_id: i64,
    /// Absolute timestamp in seconds.
    pub timestamp: f64,
    /// Full request size with history included.
    pub input_length: u64,
    /// Requested output length.
    pub output_length: u32,
    /// Turn ordinal within the conversation.
    pub turn: i64,
    /// Hash-addressed prefix blocks that realize the row's history.
    pub hash_ids: Vec<i64>,
    /// Literal prompt text, when the row authors one.
    pub text_input: Option<String>,
    /// Per-row extra request body.
    pub extra: Option<Value>,
    /// Inter-turn delay in milliseconds.
    pub delay: Option<f64>,
}

/// One map value decoded through a `crate::dataset::pydantic_lax` field coercion.
macro_rules! lax_field {
    ($name:ident, $ty:ty, $coerce:path) => {
        struct $name($ty);

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(
                deserializer: D,
            ) -> std::result::Result<Self, D::Error> {
                $coerce(deserializer).map(Self)
            }
        }
    };
}

lax_field!(LaxI64, i64, crate::dataset::pydantic_lax::lax_i64);
lax_field!(LaxU64, u64, crate::dataset::pydantic_lax::lax_u64);
lax_field!(LaxU32, u32, crate::dataset::pydantic_lax::lax_u32);
lax_field!(LaxF64, f64, crate::dataset::pydantic_lax::lax_f64);
lax_field!(
    LaxVecI64,
    Vec<i64>,
    crate::dataset::pydantic_lax::lax_vec_i64
);
lax_field!(
    LaxOptionF64,
    Option<f64>,
    crate::dataset::pydantic_lax::lax_option_f64
);

/// A JSON object key that borrows unless it carries an escape sequence.
///
/// The blanket `Deserialize` impl for `Cow` always allocates, so a hand-written
/// row visitor would copy every key; this is the visitor the derive's field
/// identifier uses. A plain `&'de str` key is not an alternative: it rejects
/// every escaped key, and JSON permits escapes in member names.
///
/// Shared by the loaders and format crates that scan a record's members
/// without materializing a `Value` tree, so an escaped key costs one owned
/// string instead of silently deferring the whole record.
pub struct BorrowedKey<'de>(Cow<'de, str>);

impl<'de> BorrowedKey<'de> {
    /// The key text.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether the key borrowed its input instead of allocating.
    #[cfg(any(test, feature = "test-util"))]
    pub fn is_borrowed(&self) -> bool {
        matches!(self.0, Cow::Borrowed(_))
    }
}

impl<'de> Deserialize<'de> for BorrowedKey<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct KeyVisitor;

        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = Cow<'de, str>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string")
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                value: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Borrowed(value))
            }

            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Owned(value.to_owned()))
            }

            fn visit_string<E: serde::de::Error>(
                self,
                value: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Owned(value))
            }
        }

        deserializer.deserialize_str(KeyVisitor).map(BorrowedKey)
    }
}

impl<'de> Deserialize<'de> for BailianRow {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct RowVisitor;

        impl<'de> Visitor<'de> for RowVisitor {
            type Value = BailianRow;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a Bailian trace row")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut chat_id: Option<i64> = None;
                let mut parent_chat_id: Option<i64> = None;
                let mut timestamp: Option<f64> = None;
                let mut input_length: Option<u64> = None;
                let mut output_length: Option<u32> = None;
                let mut turn: Option<i64> = None;
                let mut hash_ids: Option<Vec<i64>> = None;
                let mut text_input: Option<Option<String>> = None;
                let mut extra: Option<Option<Value>> = None;
                let mut delay: Option<Option<f64>> = None;

                while let Some(key) = map.next_key::<BorrowedKey<'de>>()? {
                    match key.as_str() {
                        "chat_id" => {
                            if chat_id.is_some() {
                                return Err(de::Error::duplicate_field("chat_id"));
                            }
                            chat_id = Some(map.next_value::<LaxI64>()?.0);
                        }
                        "parent_chat_id" => {
                            if parent_chat_id.is_some() {
                                return Err(de::Error::duplicate_field("parent_chat_id"));
                            }
                            parent_chat_id = Some(map.next_value::<LaxI64>()?.0);
                        }
                        "timestamp" => {
                            if timestamp.is_some() {
                                return Err(de::Error::duplicate_field("timestamp"));
                            }
                            timestamp = Some(map.next_value::<LaxF64>()?.0);
                        }
                        "input_length" => {
                            if input_length.is_some() {
                                return Err(de::Error::duplicate_field("input_length"));
                            }
                            input_length = Some(map.next_value::<LaxU64>()?.0);
                        }
                        "output_length" => {
                            if output_length.is_some() {
                                return Err(de::Error::duplicate_field("output_length"));
                            }
                            output_length = Some(map.next_value::<LaxU32>()?.0);
                        }
                        "turn" => {
                            if turn.is_some() {
                                return Err(de::Error::duplicate_field("turn"));
                            }
                            turn = Some(map.next_value::<LaxI64>()?.0);
                        }
                        "hash_ids" => {
                            if hash_ids.is_some() {
                                return Err(de::Error::duplicate_field("hash_ids"));
                            }
                            hash_ids = Some(map.next_value::<LaxVecI64>()?.0);
                        }
                        "text_input" => {
                            if text_input.is_some() {
                                return Err(de::Error::duplicate_field("text_input"));
                            }
                            text_input = Some(map.next_value()?);
                        }
                        "extra" => {
                            if extra.is_some() {
                                return Err(de::Error::duplicate_field("extra"));
                            }
                            extra = Some(map.next_value()?);
                        }
                        "delay" => {
                            if delay.is_some() {
                                return Err(de::Error::duplicate_field("delay"));
                            }
                            delay = Some(map.next_value::<LaxOptionF64>()?.0);
                        }
                        // A member the row does not read is still validated
                        // exactly as the `Value` reader validated it.
                        _ => {
                            map.next_value::<ValidatedSkip>()?;
                        }
                    }
                }

                Ok(BailianRow {
                    chat_id: chat_id.ok_or_else(|| de::Error::missing_field("chat_id"))?,
                    parent_chat_id: parent_chat_id.unwrap_or_else(root_parent),
                    timestamp: timestamp.ok_or_else(|| de::Error::missing_field("timestamp"))?,
                    input_length: input_length
                        .ok_or_else(|| de::Error::missing_field("input_length"))?,
                    output_length: output_length
                        .ok_or_else(|| de::Error::missing_field("output_length"))?,
                    turn: turn.unwrap_or_else(default_turn),
                    hash_ids: hash_ids.unwrap_or_default(),
                    text_input: text_input.unwrap_or_default(),
                    extra: extra.unwrap_or_default(),
                    delay: delay.unwrap_or_default(),
                })
            }
        }

        deserializer.deserialize_struct(
            "BailianRow",
            &[
                "chat_id",
                "parent_chat_id",
                "timestamp",
                "input_length",
                "output_length",
                "turn",
                "hash_ids",
                "text_input",
                "extra",
                "delay",
            ],
            RowVisitor,
        )
    }
}

const fn root_parent() -> i64 {
    -1
}

const fn default_turn() -> i64 {
    1
}

/// One validated `burst_gpt_trace` CSV row.
///
/// The BurstGPT reader parses the three columns it needs directly out of the
/// CSV record and hands this shape to the paired composer, so neither pass
/// builds a per-row `serde_json::Value` tree and re-parses it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct BurstRow {
    /// Absolute timestamp in seconds.
    pub timestamp: f64,
    /// Requested input length in tokens.
    pub input_length: u64,
    /// Requested output length in tokens.
    pub output_length: u32,
}

impl BailianRow {
    /// Decode one owned row value.
    pub fn parse(value: Value, origin: &impl std::fmt::Display) -> Result<Self> {
        let row: Self = serde_json::from_value(value).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid Bailian row: {error}"))
        })?;
        row.finish(origin)
    }

    /// Decode one authored JSON line without building a `Value` tree.
    ///
    /// A line the reader's whole-row `Value` decode would have rejected keeps
    /// its `invalid JSON` wording — a syntax error, a number out of range, or a
    /// value past the nesting limit — while a valid line that fails the typed
    /// decode reports `invalid Bailian row`. The fallback decode runs only on
    /// the error path, so it costs nothing on a conforming corpus.
    pub fn parse_slice(line: &[u8], origin: &impl std::fmt::Display) -> Result<Self> {
        let row: Self = match serde_json::from_slice(line) {
            Ok(row) => row,
            Err(error) => {
                return Err(match serde_json::from_slice::<Value>(line) {
                    Err(syntax_error) => {
                        DatasetError::Validation(format!("{origin}: invalid JSON: {syntax_error}"))
                    }
                    Ok(_) => {
                        DatasetError::Validation(format!("{origin}: invalid Bailian row: {error}"))
                    }
                });
            }
        };
        row.finish(origin)
    }

    /// [`Self::parse`] over a borrowed row value.
    pub fn parse_ref(value: &Value, origin: &impl std::fmt::Display) -> Result<Self> {
        let row: Self = Self::deserialize(value).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid Bailian row: {error}"))
        })?;
        row.finish(origin)
    }

    /// Finite-value checks shared by the owned and borrowed parses. A zero
    /// output length remains decodable here: the oracle filters first and
    /// optional synthesis can raise it to one before the composer mirrors the
    /// oracle's `Turn(ge=1)` refusal for a retained zero.
    pub fn finish(self, origin: &impl std::fmt::Display) -> Result<Self> {
        if self.delay.is_some_and(|delay| !delay.is_finite()) {
            return Err(DatasetError::Validation(format!(
                "{origin}: invalid Bailian row: delay must be finite"
            )));
        }
        if !self.timestamp.is_finite() {
            return Err(DatasetError::Validation(format!(
                "{origin}: invalid Bailian row: timestamp must be finite"
            )));
        }
        Ok(self)
    }
}

/// One `hf_instruction_response` row's prompt column in owned form.
///
/// The paired composer reads exactly one column — the configured prompt — and
/// never touches the reference-completion column beside it. The loader decodes
/// that one member straight out of the authored line, so a row never
/// materializes (or retains) the per-row `serde_json::Value` tree for a corpus
/// where the unread column is about half the bytes.
#[derive(Debug, Clone, Default)]
pub struct HfInstructionRow {
    /// The prompt column's text, converted exactly as the borrowed `Value`
    /// path converts it: a string verbatim, `null` as empty, and any other
    /// scalar or container as its JSON text.
    ///
    /// `None` when the column was absent or `null`; the composer skips such a
    /// row, exactly as the borrowed path does.
    pub prompt: Option<String>,
    /// Whether the row object carried the prompt column at all.
    ///
    /// The composer reports a missing prompt column on the first row as a
    /// validation error, so it must distinguish "absent" from "present but
    /// empty" — the latter is a skipped row, not an error.
    pub has_prompt_column: bool,
    /// Whether the authored row was a JSON object at all.
    ///
    /// The composer rejects a non-object row with the borrowed path's object
    /// error at every position, not only the first, so the row must carry its
    /// shape rather than leaving the composer to infer it from an empty prompt.
    pub is_object: bool,
    /// The row object's member names, retained only for the first row — the
    /// only row whose "available columns" text is ever reported — and only
    /// when the prompt column is absent. `None` for a row that was not a JSON
    /// object, and for later rows, whose names are not collected.
    pub columns: Option<Box<[String]>>,
}

/// The role a sharegpt message authors in its `from` field.
///
/// The pairing rules only ever compare a role against `human` and `gpt`, so the
/// exact text of any other role is not retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharegptRole {
    /// A `human` turn: the prompt half of an adjacent pair.
    Human,
    /// A `gpt` turn: the completion half of an adjacent pair.
    Gpt,
    /// Any other authored role, or an absent/non-string `from`.
    Other,
}

/// One sharegpt message object's pairing-relevant fields.
///
/// `content` is `None` when `value` was absent or not a string — exactly the
/// condition under which the borrowed `Value` path yields no text for it.
#[derive(Debug, Clone)]
pub struct SharegptMessage {
    /// Authored role.
    pub role: SharegptRole,
    /// Authored `value` text, when it was a string.
    pub content: Option<String>,
}

/// One sharegpt row's `conversations` column in owned form.
///
/// The loader decodes each authored JSONL line straight into this shape, so a
/// row never materializes the per-row `serde_json::Value` tree the composer
/// would read one column out of and then drop.
#[derive(Debug, Clone, Default)]
pub struct SharegptRow {
    /// Non-object conversation entries are filtered out here, matching the
    /// borrowed path's `filter_map(Value::as_object)`.
    pub messages: Vec<SharegptMessage>,
}

/// Source of assistant responses for a Mooncake `messages` row.
///
/// Mirrors the upstream Python `AssistantResponseMode` contract: an omitted
/// `assistant_responses` key defaults to `Recorded`, and authored strings
/// match case-insensitively.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssistantResponseMode {
    /// Replay each row's complete authored history verbatim.
    Recorded,
    /// Thread live inference replies between a session's delta rows.
    Live,
}

/// Source-only scheduler metadata; deliberately has no serialization implementation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceSchedulingHints {
    /// Signed scheduler priority.
    pub priority: Option<i32>,
    /// Strict scheduler priority.
    pub strict_priority: Option<u32>,
    /// Scheduler policy class.
    pub policy_class: Option<String>,
}

/// Deferred hosted-only validation failure, containing no authored values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceSchedulingHintError {
    /// A field has an invalid type or range.
    Invalid(&'static str),
    /// A field occurs more than once.
    Duplicate(&'static str),
}

impl std::fmt::Display for TraceSchedulingHintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(field) => write!(f, "invalid hosted scheduling hint {field}"),
            Self::Duplicate(field) => write!(f, "duplicate hosted scheduling hint {field}"),
        }
    }
}

impl std::error::Error for TraceSchedulingHintError {}

/// One validated `mooncake_trace` row in owned form.
///
/// The loader types each record once — from its JSONL bytes when it streams a
/// file, or straight from the decoded `Value` an `Inline` source supplies — and
/// retains this owned shape, so the composer never re-parses wire bytes. A
/// streaming load keeps no whole-file buffer, per-row `Value` tree, or retained
/// line copy; an inline load consumes the tree its caller already decoded.
/// Content fields keep their exact authored bytes as raw JSON.
#[derive(Debug, Clone)]
pub struct MooncakeRow {
    /// Source coordinate.
    pub origin: RowOrigin,
    /// Authored session identifier, when present.
    pub session_id: Option<String>,
    /// Absolute timestamp (ms), lax-coerced.
    pub timestamp: Option<f64>,
    /// Relative delay (ms), lax-coerced.
    pub delay: Option<f64>,
    /// Synthesized-prompt input length.
    pub input_length: Option<u64>,
    /// Requested output length.
    pub output_length: Option<u32>,
    /// Hash-addressed prefix blocks.
    pub hash_ids: Vec<i64>,
    /// Literal prompt text.
    pub text_input: Option<String>,
    /// Verbatim messages array (raw JSON).
    pub messages: Option<Box<RawValue>>,
    /// Verbatim tools array (raw JSON).
    pub tools: Option<Box<RawValue>>,
    /// Verbatim request payload (raw JSON).
    pub payload: Option<Box<RawValue>>,
    /// Per-row extra request body (raw JSON object).
    pub extra: Option<Box<RawValue>>,
    /// Hosted-only hints; live composition ignores even a deferred failure.
    pub scheduling_hints: std::result::Result<TraceSchedulingHints, TraceSchedulingHintError>,
    /// Assistant-response mode, `Some` only when the row authored the key
    /// (an omitted key defaults to `Recorded` at use sites; explicit `null`
    /// was already rejected by validation).
    pub response_mode: Option<AssistantResponseMode>,
}

impl AssistantResponseMode {
    /// Parse an authored `assistant_responses` value; absent means `Recorded`.
    pub fn parse(value: Option<&Value>, origin: &impl std::fmt::Display) -> Result<Self> {
        match value {
            None => Ok(Self::Recorded),
            Some(Value::String(text)) if text.eq_ignore_ascii_case("recorded") => {
                Ok(Self::Recorded)
            }
            Some(Value::String(text)) if text.eq_ignore_ascii_case("live") => Ok(Self::Live),
            Some(other) => Err(DatasetError::Validation(format!(
                "{origin}: mooncake assistant_responses must be the string 'recorded' or 'live' (case-insensitive); got {other}"
            ))),
        }
    }
}

/// Scalars the exact-payload composers read from one authored row.
///
/// `raw_payload` and `inputs_json` replay the authored object verbatim, so
/// composition only reads object-ness, `model`, the output-length fields,
/// `stream`, and `messages`/`token_ids` presence. Decoding exactly those
/// avoids materializing a `serde_json::Value` tree per row while keeping the
/// same acceptance rules: unknown fields are validated through
/// [`ValidatedSkip`], so a payload the `Value` reader rejected is rejected
/// here with the same error.
///
/// The exact authored bytes stay on [`RawRow::wire`]; this typed view never
/// changes what is retained or replayed.
#[derive(Debug, Clone, Default)]
pub struct RawPayloadRow {
    /// Whether the authored payload is a JSON object.
    pub is_object: bool,
    /// `model` when authored as a string.
    pub model: Option<String>,
    /// `max_tokens` when authored as an unsigned integer.
    pub max_tokens: Option<u64>,
    /// `max_completion_tokens` when authored as an unsigned integer.
    pub max_completion_tokens: Option<u64>,
    /// `max_output_tokens` when authored as an unsigned integer.
    pub max_output_tokens: Option<u64>,
    /// `sampling_params.max_tokens` when `sampling_params` is an object.
    pub sampling_params_max_tokens: Option<u64>,
    /// `stream` when authored as a boolean.
    pub stream: Option<bool>,
    /// Whether `messages` is an array.
    pub has_messages_array: bool,
    /// Whether the `token_ids` key is present, whatever its value.
    pub has_token_ids: bool,
}

impl RawPayloadRow {
    /// The authored output length, resolved exactly as the `Value` path does:
    /// the first top-level field that is an unsigned integer wins, and
    /// `sampling_params.max_tokens` is consulted only when none is.
    pub fn resolved_max_tokens(&self) -> Option<u32> {
        self.max_tokens
            .or(self.max_completion_tokens)
            .or(self.max_output_tokens)
            .or(self.sampling_params_max_tokens)
            .and_then(|value| u32::try_from(value).ok())
    }

    /// Derive the same view from a decoded `Value` for rows without a typed
    /// channel (inline sources and foreign producers).
    pub fn from_value(value: &Value) -> Self {
        let Some(object) = value.as_object() else {
            return Self::default();
        };
        let unsigned = |key: &str| object.get(key).and_then(Value::as_u64);
        Self {
            is_object: true,
            model: object
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_owned),
            max_tokens: unsigned("max_tokens"),
            max_completion_tokens: unsigned("max_completion_tokens"),
            max_output_tokens: unsigned("max_output_tokens"),
            sampling_params_max_tokens: object
                .get("sampling_params")
                .and_then(Value::as_object)
                .and_then(|sampling| sampling.get("max_tokens"))
                .and_then(Value::as_u64),
            stream: object.get("stream").and_then(Value::as_bool),
            has_messages_array: object.get("messages").is_some_and(Value::is_array),
            has_token_ids: object.contains_key("token_ids"),
        }
    }
}

/// Parser-observed reachability for the typed raw-payload decoder.
///
/// The generated differential harness in `crate::dataset::loaders` composes the
/// visitor-sensitive features the hand-written battery pins one at a time. A
/// coverage claim over the generator's own feature flags proves only what the
/// recipe intended: a transformation applied afterwards (truncation, a dangling
/// separator) can remove a feature after its flag was set, and an earlier parse
/// error stops the decoder before it reaches a later feature.
///
/// This recorder is called from the decoder's real visitors, so a bit in the
/// mask [`decode_observed`] returns is an interaction class the decoder
/// actually reached while reading those exact bytes. It is conservative: a
/// class the visitors do not inspect is never reported. In particular a nested
/// map only checks its first key for the sentinel and consumes every later key
/// through `ValidatedSkip`, so a sentinel key in a non-first position is never
/// reported; and duplicate keys are only tracked in the top-level map and in
/// `sampling_params`.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod decode_reach {
    use std::cell::Cell;

    use super::RawPayloadRow;

    /// A visited map had the raw-value sentinel as its first key, so the
    /// decoder delegated it to `Value`.
    pub const SENTINEL_FIRST: u32 = 1 << 0;
    /// The sentinel key was visited at a position other than first, where both
    /// readers treat it as an ordinary key.
    pub const SENTINEL_NON_FIRST: u32 = 1 << 1;
    /// A sentinel-keyed map was reached below the top level.
    pub const SENTINEL_NESTED: u32 = 1 << 2;
    /// A recognized key was visited more than once in one visited map.
    pub const DUPLICATE_RECOGNIZED: u32 = 1 << 3;
    /// An unrecognized key was visited more than once in one visited map.
    pub const DUPLICATE_UNRECOGNIZED: u32 = 1 << 4;
    /// The final document is not valid JSON, so the decoder failed on it. The
    /// harness derives this from the transformed bytes; the visitors cannot
    /// see it.
    pub const MALFORMED_TAIL: u32 = 1 << 5;
    /// The top-level document is not an object.
    pub const NON_OBJECT_TOP: u32 = 1 << 6;
    /// The decoder descended at least [`DEEP_NESTING_DEPTH`] levels.
    pub const DEEP_NESTING: u32 = 1 << 7;
    /// A number visitor received a value none of the corpus's ordinary
    /// literals produces.
    pub const NUMBER_EDGE: u32 = 1 << 8;

    /// Nesting depth at which [`DEEP_NESTING`] is reported.
    pub const DEEP_NESTING_DEPTH: u32 = 64;

    /// Keys this decoder reads a scalar from.
    const RECOGNIZED_KEYS: [&str; 8] = [
        "messages",
        "model",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "stream",
        "token_ids",
        "sampling_params",
    ];

    /// The corpus's ordinary integer literals; anything else is an edge value.
    const ORDINARY_UNSIGNED: [u64; 5] = [0, 1, 2, 7, 42];
    /// The corpus's ordinary signed literals.
    const ORDINARY_SIGNED: [i64; 5] = [-1, 0, 1, 2, 7];
    /// The corpus's ordinary float literals.
    const ORDINARY_FLOAT: [f64; 3] = [0.0, 0.5, 1.0];

    thread_local! {
        static OBSERVED: Cell<u32> = const { Cell::new(0) };
        static DEPTH: Cell<u32> = const { Cell::new(0) };
        static MAX_DEPTH: Cell<u32> = const { Cell::new(0) };
    }

    /// Record classes the decoder reached.
    pub(super) fn observe(bits: u32) {
        OBSERVED.with(|mask| mask.set(mask.get() | bits));
    }

    /// Depth guard for one nested value.
    pub(super) struct NestedValue {
        _private: (),
    }

    impl Drop for NestedValue {
        fn drop(&mut self) {
            DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }

    /// Enter one nested value level for the lifetime of the returned guard.
    pub(super) fn enter_nested() -> NestedValue {
        let depth = DEPTH.with(|depth| {
            let next = depth.get() + 1;
            depth.set(next);
            next
        });
        MAX_DEPTH.with(|max| max.set(max.get().max(depth)));
        NestedValue { _private: () }
    }

    /// Note a number the decoder actually read.
    pub(super) fn note_u64(value: u64) {
        if !ORDINARY_UNSIGNED.contains(&value) {
            observe(NUMBER_EDGE);
        }
    }

    /// Note a number the decoder actually read.
    pub(super) fn note_i64(value: i64) {
        if !ORDINARY_SIGNED.contains(&value) {
            observe(NUMBER_EDGE);
        }
    }

    /// Note a number the decoder actually read.
    pub(super) fn note_f64(value: f64) {
        if !ORDINARY_FLOAT.contains(&value) {
            observe(NUMBER_EDGE);
        }
    }

    /// Note one key the top-level visitor read, in order.
    pub(super) fn note_top_level_key(seen: &mut Vec<String>, key: &str) {
        if seen.iter().any(|prior| prior.as_str() == key) {
            observe(if RECOGNIZED_KEYS.contains(&key) {
                DUPLICATE_RECOGNIZED
            } else {
                DUPLICATE_UNRECOGNIZED
            });
        } else {
            seen.push(key.to_owned());
        }
        if key == super::RAW_VALUE_KEY {
            observe(SENTINEL_NON_FIRST);
        }
    }

    /// Note one key the `sampling_params` visitor read, in order.
    pub(super) fn note_sampling_params_key(seen_max_tokens: &mut bool, key: &str) {
        if key == "max_tokens" {
            if *seen_max_tokens {
                observe(DUPLICATE_RECOGNIZED);
            }
            *seen_max_tokens = true;
        } else if key == super::RAW_VALUE_KEY {
            observe(SENTINEL_NON_FIRST | SENTINEL_NESTED);
        }
    }

    /// Decode `payload` exactly as the loaders do and report the interaction
    /// classes the decoder reached in it.
    ///
    /// The per-thread recorder is reset first, so a harness can attribute one
    /// mask to one payload.
    pub fn decode_observed(
        payload: &str,
    ) -> (std::result::Result<RawPayloadRow, serde_json::Error>, u32) {
        OBSERVED.with(|mask| mask.set(0));
        DEPTH.with(|depth| depth.set(0));
        MAX_DEPTH.with(|depth| depth.set(0));
        let result = serde_json::from_str::<RawPayloadRow>(payload);
        let mut observed = OBSERVED.with(Cell::get);
        if MAX_DEPTH.with(Cell::get) >= DEEP_NESTING_DEPTH {
            observed |= DEEP_NESTING;
        }
        (result, observed)
    }
}

/// Regression coverage for the recorder's per-payload reset.
#[cfg(test)]
mod decode_reach_tests {
    use super::decode_reach::{SENTINEL_FIRST, decode_observed};

    /// The recorder is per-thread state that outlives a single payload, so
    /// [`decode_observed`] must clear it before decoding. Without the reset a
    /// later payload's mask would carry an earlier payload's classes, and every
    /// coverage assertion reading a mask would count work this payload never
    /// did.
    #[test]
    fn decode_observed_resets_between_payloads() {
        // A sentinel-first map, so this decode must record at least one class.
        let (_, first) = decode_observed(r#"{"$serde_json::private::RawValue":"{}"}"#);
        assert_ne!(
            first & SENTINEL_FIRST,
            0,
            "the sentinel-first payload must record its class, or the reset is never exercised"
        );

        // An empty object reaches no class at all, so its mask is exactly zero
        // unless an earlier payload's bits survived.
        let (_, second) = decode_observed("{}");
        assert_eq!(
            second, 0,
            "a payload's mask must not carry classes recorded for an earlier payload"
        );
    }
}

impl<'de> serde::Deserialize<'de> for RawPayloadRow {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(RawPayloadVisitor)
    }
}

/// Visitor that keeps only the scalars [`RawPayloadRow`] exposes.
///
/// A non-object payload is a valid JSON document that the caller rejects with
/// the same validation message as the `Value` path, so it is consumed and
/// validated here rather than reported as a type error.
struct RawPayloadVisitor;

impl<'de> serde::de::Visitor<'de> for RawPayloadVisitor {
    type Value = RawPayloadRow;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON payload object")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut row = RawPayloadRow {
            is_object: true,
            ..RawPayloadRow::default()
        };
        #[cfg(any(test, feature = "test-util"))]
        let mut seen_keys: Vec<String> = Vec::new();
        let mut is_first = true;
        while let Some(key) = map.next_key::<String>()? {
            if is_first && key == RAW_VALUE_KEY {
                #[cfg(any(test, feature = "test-util"))]
                decode_reach::observe(decode_reach::SENTINEL_FIRST);
                return raw_value_map(map).map(|value| RawPayloadRow::from_value(&value));
            }
            is_first = false;
            #[cfg(any(test, feature = "test-util"))]
            decode_reach::note_top_level_key(&mut seen_keys, &key);
            match key.as_str() {
                "model" => row.model = map.next_value::<LaxScalar>()?.into_string(),
                "max_tokens" => row.max_tokens = map.next_value::<LaxScalar>()?.into_u64(),
                "max_completion_tokens" => {
                    row.max_completion_tokens = map.next_value::<LaxScalar>()?.into_u64();
                }
                "max_output_tokens" => {
                    row.max_output_tokens = map.next_value::<LaxScalar>()?.into_u64();
                }
                "stream" => row.stream = map.next_value::<LaxScalar>()?.into_bool(),
                "messages" => {
                    row.has_messages_array = map.next_value::<LaxScalar>()?.is_array();
                }
                "token_ids" => {
                    map.next_value::<ValidatedSkip>()?;
                    row.has_token_ids = true;
                }
                "sampling_params" => {
                    row.sampling_params_max_tokens =
                        map.next_value::<SamplingParamsScalars>()?.max_tokens;
                }
                _ => {
                    map.next_value::<ValidatedSkip>()?;
                }
            }
        }
        Ok(row)
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::observe(decode_reach::NON_OBJECT_TOP);
        Ok(RawPayloadRow::default())
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::observe(decode_reach::NON_OBJECT_TOP);
        Ok(RawPayloadRow::default())
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::observe(decode_reach::NON_OBJECT_TOP);
        Ok(RawPayloadRow::default())
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::observe(decode_reach::NON_OBJECT_TOP);
        Ok(RawPayloadRow::default())
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::observe(decode_reach::NON_OBJECT_TOP);
        Ok(RawPayloadRow::default())
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::observe(decode_reach::NON_OBJECT_TOP);
        Ok(RawPayloadRow::default())
    }

    fn visit_string<E: serde::de::Error>(self, _: String) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::observe(decode_reach::NON_OBJECT_TOP);
        Ok(RawPayloadRow::default())
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::observe(decode_reach::NON_OBJECT_TOP);
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(RawPayloadRow::default())
    }
}

/// Minimal classification of one JSON value: fully validated, not retained.
enum LaxScalar {
    Bool(bool),
    U64(u64),
    Str(String),
    Array,
    /// Any other validated value: null, a signed or float number, or an object.
    Other,
}

impl LaxScalar {
    fn into_string(self) -> Option<String> {
        match self {
            Self::Str(value) => Some(value),
            _ => None,
        }
    }

    fn into_u64(self) -> Option<u64> {
        match self {
            Self::U64(value) => Some(value),
            _ => None,
        }
    }

    fn into_bool(self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(value),
            _ => None,
        }
    }

    fn is_array(&self) -> bool {
        matches!(self, Self::Array)
    }
}

impl<'de> serde::Deserialize<'de> for LaxScalar {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(LaxScalarVisitor)
    }
}

struct LaxScalarVisitor;

impl<'de> serde::de::Visitor<'de> for LaxScalarVisitor {
    type Value = LaxScalar;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(LaxScalar::Other)
    }

    fn visit_bool<E: serde::de::Error>(self, value: bool) -> std::result::Result<Self::Value, E> {
        Ok(LaxScalar::Bool(value))
    }

    #[cfg_attr(not(any(test, feature = "test-util")), allow(unused_variables))]
    fn visit_i64<E: serde::de::Error>(self, value: i64) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::note_i64(value);
        Ok(LaxScalar::Other)
    }

    fn visit_u64<E: serde::de::Error>(self, value: u64) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::note_u64(value);
        Ok(LaxScalar::U64(value))
    }

    #[cfg_attr(not(any(test, feature = "test-util")), allow(unused_variables))]
    fn visit_f64<E: serde::de::Error>(self, value: f64) -> std::result::Result<Self::Value, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::note_f64(value);
        Ok(LaxScalar::Other)
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> std::result::Result<Self::Value, E> {
        Ok(LaxScalar::Str(value.to_owned()))
    }

    fn visit_string<E: serde::de::Error>(
        self,
        value: String,
    ) -> std::result::Result<Self::Value, E> {
        Ok(LaxScalar::Str(value))
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        #[cfg(any(test, feature = "test-util"))]
        let _nested = decode_reach::enter_nested();
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(LaxScalar::Array)
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        #[cfg(any(test, feature = "test-util"))]
        let _nested = decode_reach::enter_nested();
        if let Some(key) = map.next_key::<SkipKey<'de>>()? {
            if key.is_raw_value() {
                #[cfg(any(test, feature = "test-util"))]
                decode_reach::observe(decode_reach::SENTINEL_FIRST | decode_reach::SENTINEL_NESTED);
                let value = raw_value_map(map)?;
                return Ok(match value {
                    Value::Bool(value) => LaxScalar::Bool(value),
                    Value::Number(value) => value.as_u64().map_or(LaxScalar::Other, LaxScalar::U64),
                    Value::String(value) => LaxScalar::Str(value),
                    Value::Array(_) => LaxScalar::Array,
                    _ => LaxScalar::Other,
                });
            }
            map.next_value::<ValidatedSkip>()?;
        }
        while map.next_key::<ValidatedSkip>()?.is_some() {
            map.next_value::<ValidatedSkip>()?;
        }
        Ok(LaxScalar::Other)
    }
}

/// `sampling_params` reduced to the one scalar the composer reads.
struct SamplingParamsScalars {
    max_tokens: Option<u64>,
}

impl<'de> serde::Deserialize<'de> for SamplingParamsScalars {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(SamplingParamsVisitor)
    }
}

struct SamplingParamsVisitor;

impl<'de> serde::de::Visitor<'de> for SamplingParamsVisitor {
    type Value = SamplingParamsScalars;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        #[cfg(any(test, feature = "test-util"))]
        let _nested = decode_reach::enter_nested();
        #[cfg(any(test, feature = "test-util"))]
        let mut seen_max_tokens = false;
        let mut max_tokens = None;
        let mut is_first = true;
        while let Some(key) = map.next_key::<String>()? {
            if is_first && key == RAW_VALUE_KEY {
                #[cfg(any(test, feature = "test-util"))]
                decode_reach::observe(decode_reach::SENTINEL_FIRST | decode_reach::SENTINEL_NESTED);
                let value = raw_value_map(map)?;
                return Ok(SamplingParamsScalars {
                    max_tokens: value.get("max_tokens").and_then(Value::as_u64),
                });
            }
            is_first = false;
            #[cfg(any(test, feature = "test-util"))]
            decode_reach::note_sampling_params_key(&mut seen_max_tokens, &key);
            if key == "max_tokens" {
                max_tokens = map.next_value::<LaxScalar>()?.into_u64();
            } else {
                map.next_value::<ValidatedSkip>()?;
            }
        }
        Ok(SamplingParamsScalars { max_tokens })
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(SamplingParamsScalars { max_tokens: None })
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(SamplingParamsScalars { max_tokens: None })
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(SamplingParamsScalars { max_tokens: None })
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(SamplingParamsScalars { max_tokens: None })
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(SamplingParamsScalars { max_tokens: None })
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(SamplingParamsScalars { max_tokens: None })
    }

    fn visit_string<E: serde::de::Error>(self, _: String) -> std::result::Result<Self::Value, E> {
        Ok(SamplingParamsScalars { max_tokens: None })
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        #[cfg(any(test, feature = "test-util"))]
        let _nested = decode_reach::enter_nested();
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(SamplingParamsScalars { max_tokens: None })
    }
}

/// Discard a JSON value using `Value`-equivalent scalar and container decoding.
///
/// Unlike a lexical skip, this validates numbers, Unicode strings and keys, and
/// nesting depth without retaining children or allocating a document tree.
/// Unknown payload fields must not be rejected, but they must be validated
/// exactly as the `Value` reader validated them.
///
/// This is the shared seam for a format that skips a payload without building
/// its `Value` tree: deserialize the whole document as `ValidatedSkip` so the
/// acceptance rules the `Value` reader enforced — number range and nesting
/// depth included — still hold.
///
/// Public so a format crate's hand-written decoder can validate a member it
/// does not read under the same rules instead of restating them, or replacing
/// a `Value` decode with a borrowed walk without falling back to `IgnoredAny`,
/// which validates nothing.
pub struct ValidatedSkip;

impl<'de> serde::Deserialize<'de> for ValidatedSkip {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> serde::de::Visitor<'de> for ValidatedSkip {
    type Value = Self;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    #[cfg_attr(not(any(test, feature = "test-util")), allow(unused_variables))]
    fn visit_i64<E: serde::de::Error>(self, value: i64) -> std::result::Result<Self, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::note_i64(value);
        Ok(Self)
    }

    #[cfg_attr(not(any(test, feature = "test-util")), allow(unused_variables))]
    fn visit_u64<E: serde::de::Error>(self, value: u64) -> std::result::Result<Self, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::note_u64(value);
        Ok(Self)
    }

    #[cfg_attr(not(any(test, feature = "test-util")), allow(unused_variables))]
    fn visit_f64<E: serde::de::Error>(self, value: f64) -> std::result::Result<Self, E> {
        #[cfg(any(test, feature = "test-util"))]
        decode_reach::note_f64(value);
        Ok(Self)
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self, A::Error> {
        #[cfg(any(test, feature = "test-util"))]
        let _nested = decode_reach::enter_nested();
        while seq.next_element::<Self>()?.is_some() {}
        Ok(Self)
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self, A::Error> {
        #[cfg(any(test, feature = "test-util"))]
        let _nested = decode_reach::enter_nested();
        if let Some(key) = map.next_key::<SkipKey<'de>>()? {
            if key.is_raw_value() {
                #[cfg(any(test, feature = "test-util"))]
                decode_reach::observe(decode_reach::SENTINEL_FIRST | decode_reach::SENTINEL_NESTED);
                raw_value_map(map)?;
                return Ok(Self);
            }
            map.next_value::<Self>()?;
        }
        while map.next_key::<Self>()?.is_some() {
            map.next_value::<Self>()?;
        }
        Ok(Self)
    }
}

// With serde_json's raw_value feature, `Value` interprets this key specially
// only in first position. Delegate that exceptional map to `Value` itself so
// embedded JSON, error text/positions, and trailing-entry precedence remain
// identical.
//
// The special case lives in `ValueVisitor::visit_map`, not in `MapAccess`, so a
// typed visitor that receives this key as an ordinary member would accept input
// the `Value` reader rejected. Such a visitor must read its first key through
// [`SkipKey`] and hand the map to [`raw_value_map`].
pub const RAW_VALUE_KEY: &str = "$serde_json::private::RawValue";

/// A map key that reports whether it is [`RAW_VALUE_KEY`] and keeps its text.
///
/// Reading a map's first key through this type lets a typed visitor detect
/// `Value`'s raw-value special case before it treats the sentinel as an ordinary
/// member, and still use an ordinary first key.
pub struct SkipKey<'de> {
    key: Cow<'de, str>,
    is_raw_value: bool,
}

impl<'de> SkipKey<'de> {
    /// Whether this key is [`RAW_VALUE_KEY`].
    pub fn is_raw_value(&self) -> bool {
        self.is_raw_value
    }

    /// The key text.
    pub fn into_key(self) -> Cow<'de, str> {
        self.key
    }
}

impl<'de> serde::Deserialize<'de> for SkipKey<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> serde::de::Visitor<'de> for KeyVisitor {
            type Value = SkipKey<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string")
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                value: &'de str,
            ) -> std::result::Result<SkipKey<'de>, E> {
                Ok(SkipKey {
                    key: Cow::Borrowed(value),
                    is_raw_value: value == RAW_VALUE_KEY,
                })
            }

            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<SkipKey<'de>, E> {
                Ok(SkipKey {
                    key: Cow::Owned(value.to_owned()),
                    is_raw_value: value == RAW_VALUE_KEY,
                })
            }

            fn visit_string<E: serde::de::Error>(
                self,
                value: String,
            ) -> std::result::Result<SkipKey<'de>, E> {
                Ok(SkipKey {
                    is_raw_value: value == RAW_VALUE_KEY,
                    key: Cow::Owned(value),
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

/// A `MapAccess` that replays one already-consumed first key.
///
/// A typed visitor that reads a map's first key through [`SkipKey`] and finds it
/// ordinary cannot un-consume it. Wrapping the map in this type and handing it
/// to a delegate reproduces the untouched map.
pub struct ReplayFirstKey<'de, A> {
    map: A,
    first: Option<Cow<'de, str>>,
}

impl<'de, A> ReplayFirstKey<'de, A> {
    /// Wrap `map`, replaying `first` before its remaining members.
    pub fn new(map: A, first: Cow<'de, str>) -> Self {
        Self {
            map,
            first: Some(first),
        }
    }
}

impl<'de, A: serde::de::MapAccess<'de>> serde::de::MapAccess<'de> for ReplayFirstKey<'de, A> {
    type Error = A::Error;

    fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> std::result::Result<Option<K::Value>, Self::Error> {
        match self.first.take() {
            Some(first) => seed
                .deserialize(serde::de::value::CowStrDeserializer::new(first))
                .map(Some),
            None => self.map.next_key_seed(seed),
        }
    }

    fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.map.next_value_seed(seed)
    }
}

/// Replay the already-consumed sentinel key into `Value`'s own map visitor.
///
/// This is the only faithful reproduction of `Value`'s raw-value special case:
/// `Value`'s own decoder reparses the string payload, so embedded JSON, number
/// range, and error text stay identical.
pub fn raw_value_map<'de, A: serde::de::MapAccess<'de>>(
    map: A,
) -> std::result::Result<Value, A::Error> {
    <Value as serde::Deserialize>::deserialize(serde::de::value::MapAccessDeserializer::new(
        ReplayFirstKey::new(map, Cow::Borrowed(RAW_VALUE_KEY)),
    ))
}

/// First-record/path probe passed to format detectors.
#[derive(Debug, Clone)]
pub struct DatasetProbe {
    /// First decoded value, or whole-file value for JSON containers.
    pub value: Option<Value>,
    /// Source path, including directories.
    pub path: Option<PathBuf>,
}

/// Parser and fetcher for one dataset format.
#[async_trait]
pub trait DatasetLoader: Any + Send + Sync {
    /// Stable registration name.
    fn name(&self) -> &str;

    /// Pure option-validation capabilities declared by this format.
    fn option_capabilities(&self) -> &'static [Capability] {
        &[]
    }

    /// Whether this loader recognizes a source probe.
    fn can_load(&self, probe: &DatasetProbe) -> bool;

    /// Whether this loader recognizes a **directory** source.
    ///
    /// A plan-time directory probe carries the first child's decoded record but
    /// no path, because the bounded probe must not hand the registry a path to
    /// walk. Without this flag a file/value-only loader matches that record by
    /// row shape alone, which is what makes an annotated capture directory
    /// ambiguous between its capture loader and the single-turn file loader. The
    /// oracle passes `data=None` for a directory, which keeps its
    /// file/value-only loaders out of directory detection; this flag is the
    /// native equivalent.
    fn accepts_directory(&self) -> bool {
        false
    }

    /// Whether this format's rows can carry media even when the authored
    /// options omit the media column.
    ///
    /// The `auto` Hugging Face acquisition route uses this to keep a media
    /// corpus on the Dataset Viewer, because the repository-artifact route
    /// inlines media as base64 `data:` URLs. The default reads
    /// [`default_media_column`], the one owner of the format → defaulted-column
    /// mapping, so the acquisition route and the distributed controller's
    /// media-materialization check cannot disagree.
    fn declares_hf_media(&self) -> bool {
        default_media_column(self.name()).is_some()
    }

    /// Parse/fetch rows without interning or composing them.
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>>;

    /// Parse/fetch the next at most `window_size` rows, advancing an internal
    /// cursor.
    ///
    /// Streaming datasets (HF REST, file-streaming fallback) read one batch
    /// from the paged source. After the cursor exhausts the source, calls
    /// return an empty `Vec` — that empty batch is the only exhaustion signal
    /// the windowed ingestion loop has, so a short window is **not** the end of
    /// the source (a paged reader may cap a page below `window_size`).
    ///
    /// Only a loader that implements [`Self::supports_windowed_load`] may be
    /// called here; loaders that track a cursor use interior mutability so this
    /// works through `Arc<dyn DatasetLoader>`.
    ///
    /// The default fails closed with [`DatasetError::UnsupportedWindowedLoad`],
    /// identifying a plugin contract failure rather than invalid dataset rows.
    /// [`load`](Self::load) returns the whole source, not a cursor window.
    /// A loader that cannot advance must not be windowed: the registry builds
    /// it in one pass to avoid duplicate rows and unbounded ingestion.
    async fn load_window(&self, _config: &LoadConfig, _window_size: usize) -> Result<Vec<RawRow>> {
        Err(DatasetError::UnsupportedWindowedLoad {
            format: self.name().to_owned(),
        })
    }

    /// Whether [`Self::load_window`] advances through the source for this
    /// configuration.
    ///
    /// The windowed ingestion loop composes one window per call and stops when
    /// a call returns no rows, so it needs both halves of that contract: each
    /// call returns the *next* at-most-`window_size` rows, and an exhausted
    /// source returns an empty `Vec` on every later call. The default is
    /// `false` because a loader that only implements [`load`](Self::load)
    /// re-reads the whole source per call.
    ///
    /// The registry checks this before entering the windowed path and builds a
    /// non-supporting loader in one pass (the `window_size = None` path), which
    /// applies `max_rows` once and never re-reads. The predicate is
    /// configuration-aware because one format can stream some sources and not
    /// others: `hf` pages an unpinned Hugging Face split through the Dataset
    /// Viewer, but reads a pinned revision or a local file whole.
    ///
    /// The same advancing cursor also lets the registry satisfy a
    /// *conversation* cap the way the oracle does: keep reading rows until the
    /// composer has produced the requested conversations
    /// (`base_hf_dataset.py::_max_conversations` and each
    /// `convert_to_conversations`, which break on
    /// `len(conversations) >= max_conversations`). A loader that cannot stream
    /// is bounded by rows instead, so the composer's skipped rows are lost
    /// rather than refilled and the corpus can come out short with no
    /// diagnostic. A loader that declares this and receives an explicit
    /// `window_size` or a conversation cap must therefore pair with a
    /// build-scoped `WindowComposer` — the registry fails closed rather than
    /// restarting composition state per page.
    ///
    /// The read cap is cleared identically on every path: a loader that reports
    /// [`Self::row_cap_bounds_source_read`] false has its `max_rows` removed
    /// whether the registry builds it single-pass, windowed, or streaming, so it
    /// always reads the whole source and the composer's budget bounds the
    /// output. Only the shortfall differs between those paths — a non-streaming
    /// loader cannot refill a row its composer drops, a streaming one can. A
    /// recovery route *inside* a streaming loader that returns one bounded batch
    /// instead of advancing (an artifact fallback) behaves like the
    /// non-streaming case for the rest of that build, and must disclose the row
    /// bound it applied so a short corpus is not silent.
    fn supports_windowed_load(&self, _config: &LoadConfig) -> bool {
        false
    }

    /// Discard any windowed cursor so the next [`Self::load_window`] starts a
    /// new walk.
    ///
    /// A windowed build calls `load_window` until it returns empty, but it may
    /// stop early at its row cap, leaving a cursor mid-walk. The next build must
    /// not resume that cursor: a resumed cursor carries the previous walk's
    /// revision, so its first page would be a cache hit instead of a fresh
    /// confirmation. The registry calls this once at the start of every windowed
    /// build. The default is a no-op for loaders with no cursor.
    fn reset_window(&self) {}

    /// Preferred sampler registration name.
    fn preferred_sampling_strategy(&self) -> &str {
        "shuffle"
    }

    /// Whether a CLI run without an explicit stop condition runs every sampleable
    /// root conversation once instead of using the generic request-count default.
    fn full_pass_by_default(&self) -> bool {
        false
    }

    /// Session-planned loaders select whole sessions from a manifest before
    /// reading rows, so a trailing row cap could cut a session
    /// mid-trajectory; the registry never applies `max_rows` truncation to
    /// them. This guards every path that reaches the format —
    /// the catalog's `session_planned` flag only covers catalog-named public
    /// datasets.
    fn session_planned(&self) -> bool {
        false
    }

    /// Whether a configured `max_rows` may bound the source read itself.
    ///
    /// When true, `load` returns the source's rows in order without dropping
    /// any, so a row-oriented reader (Parquet row groups, CSV records) can stop
    /// after `max_rows` rows instead of decoding the whole corpus for the
    /// registry to truncate afterwards. The retained rows are identical either
    /// way: the cap is a prefix of the same decode.
    ///
    /// Loaders that filter rows before returning — skipping malformed,
    /// off-budget, or position-dependent rows — must leave this false. A read
    /// cap applied before their filter would drop rows the filter would have
    /// kept, so they need the whole source and the registry truncates their
    /// output instead. A multi-route loader may return true only when every
    /// filtering route ignores the supplied read cap entirely, loads and filters
    /// the complete source, and leaves truncation to the registry. Its other,
    /// non-filtering routes may still bound their reads. SPEED-Bench's pinned
    /// resolver follows this exception; its ordinary URL/Parquet route does not
    /// filter rows and can consume the cap.
    fn row_cap_bounds_source_read(&self) -> bool {
        false
    }

    /// Whether the registry may truncate the loaded rows to `max_rows` before
    /// composition.
    ///
    /// Defaults to true, which is correct when the composer keeps every row it
    /// is given: the truncation is then a prefix of the same selection.
    ///
    /// A loader whose **composer** drops rows — authored filters, category
    /// selection — must return false. A filtered-out row would otherwise
    /// consume a slot the author meant for a kept row, and a corpus whose first
    /// `max_rows` rows are all filtered out would fail with "nothing matched"
    /// even though later rows match. Such a loader applies the bound in its
    /// composer after filtering, and must also report
    /// [`row_cap_bounds_source_read`](Self::row_cap_bounds_source_read) false so
    /// the read is not capped either. Registration enforces this capability pair.
    ///
    /// A filtering composer with no post-filter bound must implement that bound
    /// before opting out: returning false alone would make its output unbounded.
    /// Known gaps remain in the public SPEED-Bench and ShareGPT composers; their
    /// current pre-compose caps can underfill filtered selections. They need a
    /// post-filter bound or earlier selection, not a flag-only change.
    fn row_cap_applies_before_compose(&self) -> bool {
        true
    }

    /// Whether the registry truncates the loaded rows to `max_rows` before
    /// composition, so the composer is handed a cap-bounded prefix of the
    /// source rather than the whole of it.
    ///
    /// One predicate owns both the truncation
    /// (`LoaderRegistry::build_dataset_with_format_timed`) and what the
    /// shortfall diagnostic may claim: only a load whose rows the cap bounded
    /// can have a shortfall a larger bound would fix. A loader that opts out of
    /// [`row_cap_applies_before_compose`](Self::row_cap_applies_before_compose)
    /// applies the bound in its composer after filtering, so its composer sees
    /// every row and a shortfall there means the source ran out of matching
    /// rows.
    fn row_cap_bounds_composed_rows(&self, max_rows: Option<usize>) -> bool {
        max_rows.is_some() && !self.session_planned() && self.row_cap_applies_before_compose()
    }

    /// Format-implied context behavior, when any.
    fn default_context_mode(&self) -> Option<ConversationContextMode> {
        None
    }

    /// Whether this format accepts local Parquet input: a `.parquet` file, or a
    /// directory whose data files are all Parquet shards.
    ///
    /// The oracle gates Parquet input per loader (`BaseFileLoader.reads_parquet`)
    /// so a format that cannot read it fails with a remedy instead of a JSON
    /// parse error.
    fn reads_parquet(&self) -> bool {
        false
    }

    /// False when a Parquet-reading format takes only a single file, never a
    /// directory of shards.
    fn reads_parquet_directories(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod windowed_contract_tests {
    use super::*;

    struct LoadOnlyPlugin;

    #[async_trait]
    impl DatasetLoader for LoadOnlyPlugin {
        fn name(&self) -> &str {
            "load_only_plugin"
        }

        fn can_load(&self, _probe: &DatasetProbe) -> bool {
            false
        }

        async fn load(&self, _config: &LoadConfig) -> Result<Vec<RawRow>> {
            panic!("the unsupported window default must not read the whole source")
        }
    }

    #[tokio::test]
    async fn unsupported_window_default_is_a_plugin_contract_error() {
        let loader = LoadOnlyPlugin;
        let config = LoadConfig::new(DatasetSource::Inline(serde_json::json!([])));
        assert!(!loader.supports_windowed_load(&config));
        let error = loader.load_window(&config, 10).await.unwrap_err();
        assert!(matches!(
            &error,
            DatasetError::UnsupportedWindowedLoad { format } if format == "load_only_plugin"
        ));
        let diagnostic = error.to_string();
        assert!(diagnostic.contains("plugin contract"), "{diagnostic}");
        assert!(!diagnostic.contains("invalid dataset"), "{diagnostic}");
    }
}

/// Return dataset-format-owned semantic option constraints.
pub fn dataset_format_option_constraints()
-> std::result::Result<RegistryConstraintSet, RegistryProjectionError> {
    RegistryConstraintSet::new(
        RegistryCategory::DatasetFormat,
        vec![OptionConstraint::requires_when_present(
            crate::planning::canonical_option("phase.user_centric"),
            ConstraintSubject::Selected(RegistryCategory::DatasetFormat),
            CapabilityRequirement::MultiTurnDataset,
            crate::planning::registry_rule("dataset_format.user_centric_multi_turn.v1"),
        )],
    )
}

/// Build a probe from a source without consuming it.
pub fn probe_source(source: &DatasetSource) -> Result<DatasetProbe> {
    match source {
        DatasetSource::Path(path) if path.is_dir() => {
            if parquet::is_parquet_input(path)? {
                return probe_parquet(path);
            }
            Ok(DatasetProbe {
                value: None,
                path: Some(path.clone()),
            })
        }
        DatasetSource::Path(path) => probe_file(path),
        DatasetSource::Inline(value) => Ok(DatasetProbe {
            value: Some(probe_value(value)),
            path: None,
        }),
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => Ok(DatasetProbe {
            value: first_json_value(bytes)?.map(|value| probe_value(&value)),
            path: None,
        }),
        DatasetSource::Url(_) | DatasetSource::HuggingFace { .. } => Ok(DatasetProbe {
            value: None,
            path: None,
        }),
    }
}

/// Probe Parquet input by its first record.
///
/// A schema-only loader (for example `baseten_trace`) claims the source from
/// the path alone, so an unreadable shard is reported as an absent value and
/// the load surfaces the real error instead of failing detection. The reported
/// path is the first shard rather than a shard directory, matching the oracle's
/// `_parquet_probe_name`, so a suffix-gated loader can claim a directory of
/// shards and then be refused by the format gate with the named remedy.
fn probe_parquet(path: &Path) -> Result<DatasetProbe> {
    let first_shard = parquet::parquet_files(path)?
        .into_iter()
        .next()
        .unwrap_or_else(|| path.to_path_buf());
    let value = parquet::first_parquet_value(path).ok().flatten();
    Ok(DatasetProbe {
        value,
        path: Some(first_shard),
    })
}

fn probe_file(path: &Path) -> Result<DatasetProbe> {
    if parquet::is_parquet_input(path)? {
        return probe_parquet(path);
    }
    if matches!(
        path.extension().and_then(|suffix| suffix.to_str()),
        Some("arrow" | "ipc")
    ) {
        return Ok(DatasetProbe {
            value: None,
            path: Some(path.to_path_buf()),
        });
    }
    probe_open_file(path, file::open_plain_file(path)?)
}

/// Probe one already-open regular file, retaining its descriptor for whole-JSON fallback.
/// Path resolution is the caller's policy; the descriptor itself must be regular.
pub fn probe_open_file(path: &Path, mut file: std::fs::File) -> Result<DatasetProbe> {
    if !file.metadata()?.is_file() {
        return Err(DatasetError::Validation(format!(
            "dataset probe requires a regular file: {}",
            path.display()
        )));
    }
    if matches!(
        path.extension().and_then(|suffix| suffix.to_str()),
        Some("parquet" | "arrow" | "ipc")
    ) {
        return Ok(DatasetProbe {
            value: None,
            path: Some(path.to_path_buf()),
        });
    }
    let input = file::read_json_probe_file(&mut file, path)?;
    let bytes = match &input {
        file::JsonProbeBytes::PlainFirstRecord(bytes)
        | file::JsonProbeBytes::ValidatedGzip(bytes) => bytes.as_slice(),
    };
    let is_json = path.extension().and_then(|suffix| suffix.to_str()) == Some("json");
    let value = match first_json_value(bytes) {
        // A .json suffix does not make line-wise JSON into a whole-file document.
        Ok(value) => value.map(|value| if is_json { probe_value(&value) } else { value }),
        // Whole-file fallback is needed only for structured/pretty JSON, not
        // a CSV header whose filename happens to end in .json.
        Err(_) if is_json && matches!(trim_jsonl_line(bytes).first(), Some(b'{' | b'[')) => {
            let document = match input {
                file::JsonProbeBytes::PlainFirstRecord(_) => {
                    std::io::Seek::rewind(&mut file)?;
                    file::read_json_file_from(file, path)?
                }
                file::JsonProbeBytes::ValidatedGzip(bytes) => bytes,
            };
            serde_json::from_slice::<Value>(&document)
                .ok()
                .map(|value| probe_value(&value))
        }
        // A non-JSON first row is a path/header probe (for example BurstGPT).
        // File reads, gzip validation and bounds still fail before this point.
        Err(_) => None,
    };
    Ok(DatasetProbe {
        value,
        path: Some(path.to_path_buf()),
    })
}

/// Decode a local `.json` source that holds one whole JSON document.
///
/// [`probe_open_file`] already accepts a whole JSON document for a `.json` path
/// — a pretty-printed array or object via its whole-file fallback, or a
/// one-line array through its first record — and hands the first element to
/// format detection. A line-oriented loader that claims that probe must read
/// the same document, or it rejects a file detection just accepted. This
/// returns `None` wherever the probe would have used a line-delimited record
/// instead:
///
/// * a non-`.json` suffix keeps the caller's line-wise framing;
/// * a first record that parses as an object is line-delimited JSONL, so a
///   `.json` corpus of JSONL rows is never materialized as one document;
/// * a first record that is neither a parseable array nor a structured opener
///   is a path/header probe (for example a CSV whose name ends in `.json`).
///
/// gzip is magic-sniffed and the decoded-byte ceiling enforced by the same
/// streaming readers the line-wise loader uses, so deciding the framing of a
/// gzip corpus never decompresses or retains the whole corpus first.
pub fn read_json_document(path: &Path) -> Result<Option<Value>> {
    if path.extension().and_then(|suffix| suffix.to_str()) != Some("json") {
        return Ok(None);
    }
    // Inspect only the first decoded record. `JsonlLines` streams plain and
    // magic-sniffed gzip input alike, so a JSONL corpus named `.json` is never
    // materialized into a corpus-sized buffer just to decide its framing — a
    // corpus that loaded in constant memory before this helper still does.
    let mut lines = file::JsonlLines::open(path)?;
    read_json_document_from(path, &mut lines)
}

/// Decide a `.json` source's framing from its first already-opened record and,
/// only when the source is a whole JSON document, read that document.
fn read_json_document_from(path: &Path, lines: &mut file::JsonlLines) -> Result<Option<Value>> {
    let mut first_record = Vec::new();
    if lines.next_line(&mut first_record)?.is_none() {
        return Ok(None);
    }
    let record = trim_jsonl_line(&first_record);
    // A parseable array is either a one-line document or a positional row the
    // line reader refuses, so it is worth the whole-file read; a parseable
    // object is ordinary JSONL. A non-parsing record must open with `{`/`[` to
    // be a pretty-printed document rather than a header line.
    let document_shaped = match first_json_value(record) {
        Ok(Some(Value::Array(_))) => true,
        Ok(_) => return Ok(None),
        Err(_) => matches!(record.first(), Some(b'{' | b'[')),
    };
    if !document_shaped {
        return Ok(None);
    }
    // Only a document-shaped source is materialized. A one-line document is
    // the first record itself; anything else is read whole under the same gzip
    // sniffing and decoded-byte ceiling as the probe.
    let mut rest = Vec::new();
    if lines.next_line(&mut rest)?.is_none() {
        return Ok(serde_json::from_slice::<Value>(record).ok());
    }
    let document = file::read_json_file(path)?;
    Ok(serde_json::from_slice::<Value>(&document).ok())
}

fn probe_value(value: &Value) -> Value {
    match value {
        Value::Array(values) => values.first().cloned().unwrap_or(Value::Null),
        other => other.clone(),
    }
}

/// First JSON value of an in-memory JSON/JSONL buffer, if any.
pub fn first_json_value(bytes: &[u8]) -> Result<Option<Value>> {
    for (line_index, line) in universal_jsonl_lines(bytes).enumerate() {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        return serde_json::from_slice(line).map(Some).map_err(|error| {
            DatasetError::Validation(format!(
                "invalid JSON at in-memory line {}: {error}",
                line_index + 1
            ))
        });
    }
    Ok(None)
}

/// Read one SPEED-Bench JSONL file into the typed channel.
///
/// Framing, blank-line handling, and the per-row error text match
/// [`rows_from_owned_bytes`]; the difference is that a row decodes straight
/// into [`SpeedBenchRow`] instead of into a `serde_json::Value` tree the
/// composer would read three columns out of and then drop. Message text is
/// retained as zero-copy slices of the one corpus buffer, so a conforming row
/// costs no string allocation and no copy.
///
/// A row the fixed shape cannot represent is decoded generically instead, so
/// the composer reports exactly the diagnostic it always did for that row.
///
/// Both SPEED-Bench ingestion routes read through this one function: a local
/// JSONL split and the pinned resolver's cache hit. The cache hit is what a
/// resolved `--public-dataset` run loads, so keeping the two on one decoder is
/// what makes the typed channel apply to the path production actually takes.
pub fn speed_bench_rows_from_path(path: &Path) -> Result<Vec<RawRow>> {
    let bytes = Bytes::from(file::read_plain_file(path)?);
    let mut rows = Vec::new();
    // One shared handle for every row: a per-row `to_path_buf` allocates a
    // `PathBuf` per line, which is the regression this path exists to avoid.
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
        rows.push(match decode_speed_bench_row(&bytes, line) {
            Some(row) => RawRow {
                source_scope: None,
                value: Value::Null,
                wire: None,
                session_id: None,
                group_key: None,
                typed: Some(TypedRowPayload::SpeedBench(Box::new(row))),
                origin,
            },
            // The typed channel is an optimization, not a validation gate: a
            // line it cannot represent stays on the generic `Value` path, so
            // the composer remains the single authority on what is acceptable.
            None => {
                let value = serde_json::from_slice(line).map_err(|error| {
                    DatasetError::Validation(format!("{origin}: invalid JSON: {error}"))
                })?;
                RawRow {
                    source_scope: None,
                    value,
                    wire: None,
                    session_id: None,
                    group_key: None,
                    typed: None,
                    origin,
                }
            }
        });
    }
    Ok(rows)
}

/// The authored columns of one SPEED-Bench row, borrowed from the line.
///
/// `Cow` rather than `&str`: a JSON string carrying escapes cannot be borrowed,
/// and rejecting those rows would silently send every prompt with a newline
/// back to the `Value` path.
#[derive(Deserialize)]
struct SpeedBenchRaw<'a> {
    #[serde(default, borrow)]
    question_id: std::borrow::Cow<'a, str>,
    #[serde(default, borrow)]
    category: std::borrow::Cow<'a, str>,
    #[serde(default)]
    messages: Vec<SpeedBenchMessageRaw<'a>>,
}

/// One authored message object's two columns.
#[derive(Deserialize)]
struct SpeedBenchMessageRaw<'a> {
    #[serde(default, borrow)]
    role: std::borrow::Cow<'a, str>,
    #[serde(default, borrow)]
    content: std::borrow::Cow<'a, str>,
}

/// Decode one authored line into the fixed SPEED-Bench shape.
///
/// Returns `None` — leaving the row on the generic `Value` path — for anything
/// [`is_speed_bench_row`] rejects, for any member whose JSON type is not the
/// one the shape requires, and for a row that repeats a member (the derived
/// decode rejects a duplicate field, and the generic path keeps its last-wins
/// value, so the fallback preserves that outcome). The predicates here are that
/// function's, applied to the typed fields instead of to a `Value` tree.
fn decode_speed_bench_row(bytes: &Bytes, line: &[u8]) -> Option<SpeedBenchRow> {
    let raw: SpeedBenchRaw<'_> = serde_json::from_slice(line).ok()?;
    if raw.question_id.chars().count() != 32 || raw.category.is_empty() {
        return None;
    }
    if raw.messages.is_empty() {
        return None;
    }
    let mut messages = Vec::with_capacity(raw.messages.len());
    for message in raw.messages {
        if is_blank_text(&message.role) || is_blank_text(&message.content) {
            return None;
        }
        messages.push(SpeedBenchMessage {
            role: borrowed_bytes(bytes, message.role),
            content: borrowed_bytes(bytes, message.content),
        });
    }
    Some(SpeedBenchRow {
        question_id: borrowed_bytes(bytes, raw.question_id),
        category: borrowed_bytes(bytes, raw.category),
        messages,
    })
}

/// Retain `text` as a slice of `bytes`, copying only when it was unescaped into
/// a fresh buffer.
fn borrowed_bytes(bytes: &Bytes, text: std::borrow::Cow<'_, str>) -> Bytes {
    match text {
        std::borrow::Cow::Borrowed(text) => bytes.slice_ref(text.as_bytes()),
        std::borrow::Cow::Owned(text) => Bytes::from(text.into_bytes()),
    }
}

/// Match the complete SPEED-Bench row shape shared by format detection and composition.
///
/// IDs count Unicode code points, not UTF-8 bytes. Placeholder text is valid
/// shape and must reach the owning composer's preparation guidance.
pub fn is_speed_bench_row(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    object
        .get("question_id")
        .and_then(Value::as_str)
        .is_some_and(|id| id.chars().count() == 32)
        && object
            .get("category")
            .and_then(Value::as_str)
            .is_some_and(|category| !category.is_empty())
        && object
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|messages| {
                !messages.is_empty()
                    && messages.iter().all(|message| {
                        ["role", "content"].iter().all(|field| {
                            message
                                .get(*field)
                                .and_then(Value::as_str)
                                // `as_str` already guarantees valid UTF-8, so
                                // going through the byte form re-validated the
                                // whole prompt a second time per row. Trim the
                                // `&str` directly.
                                .is_some_and(|text| !trim_padding(text).is_empty())
                        })
                    })
            })
}

/// Strip row padding with Python `str.strip()` semantics without copying bytes.
///
/// Python additionally admits U+001C..U+001F beyond Rust's Unicode whitespace
/// set. Invalid UTF-8 is left intact so the JSON decoder still rejects it;
/// neither BOM nor zero-width space is padding. Framing is the caller's
/// choice; this helper only strips padding.
pub fn trim_jsonl_line(bytes: &[u8]) -> &[u8] {
    // A record whose first and last bytes are ordinary ASCII cannot lose
    // anything to padding, and the JSON decoder is the authority on UTF-8
    // validity (it rejects the same bytes this helper would have left intact).
    // Validating the whole line here is therefore a second full pass over the
    // record's text for no new information, so the common case returns the
    // slice untouched.
    if let (Some(&first), Some(&last)) = (bytes.first(), bytes.last())
        && first.is_ascii()
        && last.is_ascii()
        && !is_ascii_padding(first)
        && !is_ascii_padding(last)
    {
        return bytes;
    }
    std::str::from_utf8(bytes).map_or(bytes, |text| trim_padding(text).as_bytes())
}

/// The `_format` member of a lone trace-format header record.
///
/// A header is a JSON object whose **only** top-level key is `_format`. A
/// `_format` key
/// alongside data keys, or anywhere after the first non-empty line, is
/// ordinary row data. `None` for every other record shape, so callers can use
/// this as the single recognition rule instead of re-deriving it.
pub fn trace_format_header_value(value: &Value) -> Option<&Value> {
    let object = value.as_object()?;
    if object.len() != 1 {
        return None;
    }
    object.get("_format")
}

/// Trace families whose loader consumes a leading `_format` header record as
/// metadata rather than decoding it as a data row.
///
/// Header support is per family. A family joins this
/// list when its loader gains `consume_format_header`; until then the record
/// reaches the row decoder like any other line.
const TRACE_HEADER_CONSUMING_FORMATS: &[&str] = &["mooncake_trace"];

/// Whether `line` is a trace-format header record that its family's loader
/// consumes as metadata instead of a data row.
///
/// The header is a file's first non-empty line and carries no input mode, so a
/// plan-time probe that counts or inspects records must skip it: counting it
/// reports a record the loader never yields, and a count that disagrees with
/// the run is a measurement that lies.
///
/// A malformed header is skipped like a valid one. Its load fails closed, so no
/// reported number a user acts on can depend on how it was counted, and the
/// strict header DTO belongs to the loader that enforces it.
pub fn is_consumed_trace_format_header(line: &[u8]) -> bool {
    // Cheap shape gate first: a header is a JSON object that mentions a
    // `_format` key. A record without both is never decoded, so a large ordinary
    // first row costs a byte scan rather than a `Value` tree.
    //
    // The scan cannot look for `_format` alone. JSON lets ANY character of a key
    // be escaped, so `{"_\u0066ormat": …}` decodes to exactly the `_format` key
    // the loader consumes while containing neither `_format` nor even `format`
    // as contiguous bytes (`\u0066` is the `f`). Scanning for `format` is
    // therefore NOT a superset.
    //
    // The genuine cheap superset is `_format` bytes OR any backslash: every
    // escaped spelling contains a backslash, and every unescaped spelling
    // contains `_format`. A row that merely contains a backslash or the word
    // costs one decode and is then correctly rejected by the decode below.
    if line.first() != Some(&b'{')
        || !(line.windows(7).any(|window| window == b"_format") || line.contains(&b'\\'))
    {
        return false;
    }
    let Ok(value) = serde_json::from_slice::<Value>(line) else {
        return false;
    };
    trace_format_header_value(&value)
        .and_then(|header| header.get("id"))
        .and_then(Value::as_str)
        .is_some_and(|id| TRACE_HEADER_CONSUMING_FORMATS.contains(&id))
}

/// The ASCII bytes Python's `str.strip()` treats as padding.
///
/// `char::is_whitespace` covers the same ASCII set; the U+001C..U+001F
/// separators are Python's extra admission. Non-ASCII whitespace (U+0085,
/// U+00A0, U+2000.., U+3000) is left to the `&str` fallback, which decodes it.
#[inline]
const fn is_ascii_padding(byte: u8) -> bool {
    matches!(
        byte,
        b'\t' | b'\n' | 0x0b | 0x0c | b'\r' | b' ' | 0x1c..=0x1f
    )
}

/// Trim a framed line and keep the UTF-8 validation [`trim_jsonl_line`] performs.
///
/// `Ok` is the trimmed text, a subslice of `bytes`; `Err` is the untrimmed
/// bytes of a line that is not valid UTF-8, which the JSON decoder must reject
/// itself so the error keeps serde's position and wording.
///
/// The JSONL readers decode the line through the `&str` entry point when this
/// succeeds. `serde_json::from_slice` drives `SliceRead`, which re-validates
/// UTF-8 for every string it borrows; `from_str` drives `StrRead`, which
/// delegates to the same scanner and trusts the `&str` guarantee instead. Both
/// call `parse_str_bytes(scratch, true, ..)`, so the escape scan, the
/// control-character rejection and the `\u` escape checks are identical — the
/// only difference is that the per-string UTF-8 pass this reader has already
/// paid for once per line is not paid again once per string.
pub fn trim_jsonl_line_utf8(bytes: &[u8]) -> std::result::Result<&str, &[u8]> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Ok(trim_padding(text)),
        Err(_) => Err(bytes),
    }
}

/// Padding predicate shared by the byte and already-validated `&str` forms.
///
/// Callers that already hold a `&str` use this directly: re-validating the
/// bytes would rescan the whole value for no benefit.
fn trim_padding(text: &str) -> &str {
    text.trim_matches(|ch: char| ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch))
}

/// Whether `text` carries no content once padding is stripped.
///
/// The row-shape predicates and the typed decoders that mirror them must agree
/// on exactly which strings count as blank, so both call this.
pub fn is_blank_text(text: &str) -> bool {
    trim_padding(text).is_empty()
}

/// Universal-newline framing for JSONL bytes: `\n`, `\r\n`, and a lone `\r`
/// each terminate one record, matching Python text-mode `open` — the pinned
/// oracle's custom-dataset JSONL reads. A raw `\r` byte cannot
/// appear unescaped inside a valid JSON record, so byte-level framing never
/// splits a record the JSON decoder would have accepted. Line positions
/// enumerate exactly like Python's text-mode line iteration, keeping
/// reported line numbers aligned across CR/CRLF/LF inputs.
pub fn universal_jsonl_lines(mut bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    std::iter::from_fn(move || {
        if bytes.is_empty() {
            return None;
        }
        let Some(end) = memchr::memchr2(b'\n', b'\r', bytes) else {
            let line = bytes;
            bytes = &[];
            return Some(line);
        };
        let line = &bytes[..end];
        let mut next = end + 1;
        if bytes[end] == b'\r' && bytes.get(next) == Some(&b'\n') {
            next += 1;
        }
        bytes = &bytes[next..];
        Some(line)
    })
}

/// LF-only framing for JSONL bytes.
///
/// Byte-for-byte the same records as `bytes.split(|byte| *byte == b'\n')`,
/// including the trailing empty record after a final newline and the single
/// empty record for empty input; only the scan is a vectorized search rather
/// than a per-byte predicate call.
pub fn lf_jsonl_lines(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    LfJsonlLines {
        bytes,
        offset: 0,
        done: false,
    }
}

/// Iterator state for [`lf_jsonl_lines`].
struct LfJsonlLines<'a> {
    bytes: &'a [u8],
    offset: usize,
    done: bool,
}

impl<'a> Iterator for LfJsonlLines<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        if self.done {
            return None;
        }
        match memchr::memchr(b'\n', &self.bytes[self.offset..]) {
            Some(relative) => {
                let end = self.offset + relative;
                let line = &self.bytes[self.offset..end];
                self.offset = end + 1;
                Some(line)
            }
            None => {
                self.done = true;
                Some(&self.bytes[self.offset..])
            }
        }
    }
}

pub fn gzip_jsonl_rows(source: &DatasetSource) -> Result<Vec<RawRow>> {
    match source {
        DatasetSource::Path(path) if parquet::is_parquet_input(path)? => {
            parquet::read_parquet_rows(path, None)
        }
        DatasetSource::Path(path) => {
            let bytes = Bytes::from(file::read_json_file(path)?);
            rows_from_owned_bytes(&bytes, Some(path), JsonlFraming::Universal)
        }
        other => jsonl_rows(other),
    }
}

pub fn jsonl_rows(source: &DatasetSource) -> Result<Vec<RawRow>> {
    jsonl_rows_with(source, WireRetention::Retain, None)
}

/// [`jsonl_rows`] that stops after `max_rows` retained records.
///
/// The retained rows are byte-identical to the first `max_rows` rows of the
/// uncapped reader — same framing, trimming, `wire`, origin, and error text —
/// because the framing and per-record decode are shared. Only the record loop
/// stops early, so a malformed record past the cap is never decoded; that is
/// the documented cost of the cap. `None` is exactly the uncapped reader.
///
/// The file is still read into one buffer, matching the uncapped reader's
/// gzip-free plain-bytes contract; what the cap removes is the per-record JSON
/// decode of the tail.
pub fn jsonl_rows_capped(
    source: &DatasetSource,
    retention: WireRetention,
    max_rows: Option<usize>,
) -> Result<Vec<RawRow>> {
    jsonl_rows_with(source, retention, max_rows)
}

/// [`jsonl_rows`] for a loader whose paired composer never reads
/// [`RawRow::wire`].
///
/// Rows and origins are identical; only the retained authored bytes are
/// dropped, so a whole-file source buffer is released when the reader returns
/// instead of staying resident for the whole build.
pub fn jsonl_rows_releasing(source: &DatasetSource) -> Result<Vec<RawRow>> {
    jsonl_rows_with(source, WireRetention::Release, None)
}

fn jsonl_rows_with(
    source: &DatasetSource,
    retention: WireRetention,
    max_rows: Option<usize>,
) -> Result<Vec<RawRow>> {
    let inline_wire = |value: &Value| match retention {
        WireRetention::Retain => serde_json::to_vec(value).ok().map(Bytes::from),
        WireRetention::Release => None,
    };
    match source {
        DatasetSource::Path(path) => {
            let bytes = Bytes::from(file::read_plain_file(path)?);
            rows_from_owned_bytes_with(
                &bytes,
                Some(path),
                JsonlFraming::Universal,
                retention,
                max_rows,
            )
        }
        // A byte source already owns its buffer, so each row's `wire` is a
        // zero-copy slice of it (one refcount bump) instead of the per-row
        // allocation and memcpy the borrowed `&[u8]` entry point makes.
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            rows_from_owned_bytes_with(bytes, None, JsonlFraming::Universal, retention, max_rows)
        }
        DatasetSource::Inline(Value::Array(values)) => {
            let mut rows = values
                .iter()
                .enumerate()
                .map(|(index, value)| RawRow {
                    source_scope: None,
                    value: value.clone(),
                    wire: inline_wire(value),
                    session_id: None,
                    group_key: None,
                    typed: None,
                    origin: RowOrigin::Inline { index },
                })
                .collect::<Vec<_>>();
            if let Some(cap) = max_rows {
                rows.truncate(cap);
            }
            Ok(rows)
        }

        DatasetSource::Inline(value) => Ok(vec![RawRow {
            source_scope: None,
            value: value.clone(),
            wire: inline_wire(value),
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index: 0 },
        }]),
        DatasetSource::Url(_) | DatasetSource::HuggingFace { .. } => Err(DatasetError::Validation(
            "remote sources must be consumed by a remote-capable loader".into(),
        )),
    }
}

/// LF-only counterpart of [`jsonl_rows`] for loaders whose oracle reads the
/// file in binary mode (`raw_payload`). Non-byte sources carry no
/// framing and delegate to [`jsonl_rows`].
pub fn jsonl_rows_lf(source: &DatasetSource) -> Result<Vec<RawRow>> {
    match source {
        DatasetSource::Path(path) => {
            let bytes = Bytes::from(file::read_plain_file(path)?);
            rows_from_owned_bytes(&bytes, Some(path), JsonlFraming::LfOnly)
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            rows_from_owned_bytes(bytes, None, JsonlFraming::LfOnly)
        }
        other => jsonl_rows(other),
    }
}

pub fn rows_from_bytes(bytes: &[u8], path: Option<&Path>) -> Result<Vec<RawRow>> {
    rows_from_bytes_framed(
        bytes,
        path,
        JsonlFraming::Universal,
        WireRetention::Retain,
        None,
    )
}

/// Typed LF-only counterpart of [`jsonl_rows_lf`] for the exact-payload
/// formats.
///
/// Each row decodes into [`RawPayloadRow`] instead of a `Value` tree, so
/// [`RawRow::value`] stays `Null` and the paired composer reads the typed
/// channel. The retained `wire` bytes are identical to [`jsonl_rows_lf`], so
/// replay is unaffected. [`DatasetSource::Inline`] keeps the `Value` path
/// because it already holds a decoded document.
pub fn jsonl_rows_lf_typed(source: &DatasetSource) -> Result<Vec<RawRow>> {
    match source {
        DatasetSource::Path(path) => {
            let bytes = Bytes::from(file::read_plain_file(path)?);
            collect_typed_rows(lf_jsonl_lines(bytes.as_ref()), Some(path), |line| {
                Some(bytes.slice_ref(line))
            })
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            collect_typed_rows(lf_jsonl_lines(bytes.as_ref()), None, |line| {
                Some(Bytes::copy_from_slice(line))
            })
        }
        other => jsonl_rows(other),
    }
}

/// Parse one framed record per line into the typed exact-payload channel.
///
/// Mirrors [`collect_rows`] framing and error text exactly; only the decode
/// target differs.
fn collect_typed_rows<'a>(
    lines: impl Iterator<Item = &'a [u8]>,
    path: Option<&Path>,
    wire: impl Fn(&[u8]) -> Option<Bytes>,
) -> Result<Vec<RawRow>> {
    // One shared handle for the whole load: each row clones the `Arc`, so a
    // file-backed load allocates the path once rather than once per row.
    let mut rows = Vec::new();
    // One shared path for the whole file: building it inside the loop would
    // allocate a fresh `Arc` per row, which is the cost this avoids.
    let shared_path: Option<Arc<Path>> = path.map(Arc::from);
    for (line_index, line) in lines.enumerate() {
        let (text, line) = match trim_jsonl_line_utf8(line) {
            Ok(text) => (Some(text), text.as_bytes()),
            Err(line) => (None, line),
        };
        if line.is_empty() {
            continue;
        }
        let origin = match &shared_path {
            Some(path) => RowOrigin::FileLine {
                path: Arc::clone(path),
                line: line_index + 1,
            },
            None => RowOrigin::Inline { index: line_index },
        };
        let typed: RawPayloadRow = match text {
            Some(text) => serde_json::from_str(text),
            None => serde_json::from_slice(line),
        }
        .map_err(|error| DatasetError::Validation(format!("{origin}: invalid JSON: {error}")))?;
        rows.push(RawRow {
            source_scope: None,
            value: Value::Null,
            wire: wire(line),
            session_id: None,
            group_key: None,
            typed: Some(TypedRowPayload::RawPayload(Box::new(typed))),
            origin,
        });
    }
    Ok(rows)
}

/// LF-only framing for loaders whose oracle reads the file in binary mode
/// (`raw_payload`): a lone `\r` stays inside the line, so a CR-only
/// file is one malformed record and rejects exactly as the oracle's
/// binary-mode `orjson` read does.
pub fn rows_from_bytes_lf(bytes: &[u8], path: Option<&Path>) -> Result<Vec<RawRow>> {
    rows_from_bytes_framed(
        bytes,
        path,
        JsonlFraming::LfOnly,
        WireRetention::Retain,
        None,
    )
}

/// Line framing for JSONL byte sources, chosen to match the pinned oracle's
/// read mode for the owning loader.
#[derive(Clone, Copy)]
pub enum JsonlFraming {
    /// `\n`, `\r\n`, and lone `\r` boundaries (Python universal newlines).
    Universal,
    /// `\n` boundaries only (Python binary-mode file iteration).
    LfOnly,
}

fn rows_from_bytes_framed(
    bytes: &[u8],
    path: Option<&Path>,
    framing: JsonlFraming,
    retention: WireRetention,
    max_rows: Option<usize>,
) -> Result<Vec<RawRow>> {
    let wire = |line: &[u8]| match retention {
        WireRetention::Retain => Some(Bytes::copy_from_slice(line)),
        WireRetention::Release => None,
    };
    match framing {
        JsonlFraming::Universal => {
            collect_rows(universal_jsonl_lines(bytes), path, wire, max_rows, None)
        }
        JsonlFraming::LfOnly => collect_rows(lf_jsonl_lines(bytes), path, wire, max_rows, None),
    }
}

/// Whether a whole-file row reader keeps each record's authored bytes on
/// [`RawRow::wire`].
///
/// [`Self::Retain`] stores a zero-copy slice of the source buffer, so the whole
/// corpus stays resident while any returned row holds its slice. That is
/// required by every consumer that replays authored bytes: raw-payload
/// interning, raw-message replay, and diagnostics that quote the source line.
///
/// [`Self::Release`] leaves `wire` empty, so the reader's source buffer drops
/// as soon as the reader returns instead of living for the whole build. Only a
/// format whose loader and paired composer never read `wire` may release it;
/// the decoded row content is owned either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireRetention {
    /// Keep each row's authored bytes (a slice of the source buffer).
    Retain,
    /// Leave `RawRow::wire` empty and let the source buffer drop.
    Release,
}

/// Framed rows over a buffer this loader owns.
///
/// Each row's retained `wire` is a zero-copy slice of `bytes`, so one buffer
/// serves the whole corpus instead of one allocation per record. The bytes are
/// identical to the per-row copy [`rows_from_bytes`] makes; only the ownership
/// changes, and the corpus buffer stays alive while any row holds a slice of it
/// (the same total bytes the per-row copies would occupy).
///
/// Callers that already hold the source as a [`Bytes`] should use this instead
/// of [`rows_from_bytes`]: the per-row `wire` then costs one refcount bump
/// rather than one allocation plus a memcpy of the line.
///
/// A caller that never reads [`RawRow::wire`] should call
/// [`rows_from_owned_bytes_with_decoder`]`(bytes, path, framing,
/// WireRetention::Release, None, None)` instead: it keeps the same rows but
/// lets the corpus buffer drop when this function returns.
pub fn rows_from_owned_bytes(
    bytes: &Bytes,
    path: Option<&Path>,
    framing: JsonlFraming,
) -> Result<Vec<RawRow>> {
    rows_from_owned_bytes_with(bytes, path, framing, WireRetention::Retain, None)
}

/// [`rows_from_owned_bytes`] for a loader whose composer never reads
/// [`RawRow::wire`].
///
/// The decoded rows are identical; only the retained authored bytes are
/// dropped, so the source buffer is not kept alive past this call. A format
/// whose composer, replay path, or diagnostics read `wire` must use
/// [`rows_from_owned_bytes`] instead.
#[cfg(any(test, feature = "test-util"))]
pub fn rows_from_owned_bytes_releasing(
    bytes: &Bytes,
    path: Option<&Path>,
    framing: JsonlFraming,
) -> Result<Vec<RawRow>> {
    rows_from_owned_bytes_with(bytes, path, framing, WireRetention::Release, None)
}

fn rows_from_owned_bytes_with(
    bytes: &Bytes,
    path: Option<&Path>,
    framing: JsonlFraming,
    retention: WireRetention,
    max_rows: Option<usize>,
) -> Result<Vec<RawRow>> {
    rows_from_owned_bytes_with_decoder(bytes, path, framing, retention, max_rows, None)
}

/// [`rows_from_owned_bytes_with`] with a format's per-row typed decoder.
///
/// The decoder sees each trimmed authored line before the generic reader
/// parses it, so a row it accepts never builds a `serde_json::Value` tree. A
/// row it declines keeps the generic parse and therefore the generic
/// diagnostic.
pub fn rows_from_owned_bytes_with_decoder(
    bytes: &Bytes,
    path: Option<&Path>,
    framing: JsonlFraming,
    retention: WireRetention,
    max_rows: Option<usize>,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    let wire = |line: &[u8]| match retention {
        WireRetention::Retain => Some(bytes.slice_ref(line)),
        WireRetention::Release => None,
    };
    match framing {
        JsonlFraming::Universal => {
            collect_rows(universal_jsonl_lines(bytes), path, wire, max_rows, decoder)
        }
        JsonlFraming::LfOnly => collect_rows(lf_jsonl_lines(bytes), path, wire, max_rows, decoder),
    }
}

/// Parse one framed record per line, retaining `wire(line)` as the row's exact
/// authored bytes.
///
/// Lazy framing: lines are scanned and parsed one at a time, so a malformed
/// early record rejects without indexing the remaining input.
fn collect_rows<'a>(
    lines: impl Iterator<Item = &'a [u8]>,
    path: Option<&Path>,
    wire: impl Fn(&[u8]) -> Option<Bytes>,
    max_rows: Option<usize>,
    decoder: Option<&TypedRowDecoder>,
) -> Result<Vec<RawRow>> {
    // One shared handle for the whole load: each row clones the `Arc`, so a
    // file-backed load allocates the path once rather than once per row.
    let mut rows = Vec::new();
    // One shared path for the whole file: building it inside the loop would
    // allocate a fresh `Arc` per row, which is the cost this avoids.
    let shared_path: Option<Arc<Path>> = path.map(Arc::from);
    for (line_index, line) in lines.enumerate() {
        if max_rows.is_some_and(|cap| rows.len() >= cap) {
            break;
        }
        let (text, line) = match trim_jsonl_line_utf8(line) {
            Ok(text) => (Some(text), text.as_bytes()),
            Err(line) => (None, line),
        };
        if line.is_empty() {
            continue;
        }
        let origin = match &shared_path {
            Some(path) => RowOrigin::FileLine {
                path: Arc::clone(path),
                line: line_index + 1,
            },
            None => RowOrigin::Inline { index: line_index },
        };
        let typed = decoder.and_then(|decoder| decoder(rows.len(), line));
        let value = match typed {
            Some(_) => Value::Null,
            None => match text {
                Some(text) => serde_json::from_str(text),
                None => serde_json::from_slice(line),
            }
            .map_err(|error| {
                DatasetError::Validation(format!("{origin}: invalid JSON: {error}"))
            })?,
        };
        rows.push(RawRow {
            source_scope: None,
            value,
            wire: wire(line),
            session_id: None,
            group_key: None,
            typed,
            origin,
        });
    }
    Ok(rows)
}

/// One source document as its exact authored bytes, without a decoded [`Value`]
/// tree.
///
/// A raw-document consumer — the recorded-format graph loaders and `dag_jsonl` —
/// replays authored bytes and never reads [`RawRow::value`]. Acquiring through
/// [`RawRow`] would decode every row into a `Value` tree the consumer
/// immediately discards, so this type carries only what such a consumer reads.
#[derive(Debug, Clone)]
pub struct RawDocument {
    /// Exact authored bytes of one document.
    pub wire: Bytes,
    /// Source coordinate used by validation diagnostics.
    pub origin: RowOrigin,
}

/// Framed wire-only documents over a buffer this loader owns.
///
/// The JSONL counterpart of [`rows_from_owned_bytes`] for consumers that never
/// read a decoded [`Value`]. Each document's `wire` is a zero-copy slice of
/// `bytes`, and each line is validated as JSON syntax without building a tree.
pub fn wire_documents_from_owned_bytes(
    bytes: &Bytes,
    path: Option<&Path>,
    framing: JsonlFraming,
) -> Result<Vec<RawDocument>> {
    match framing {
        JsonlFraming::Universal => {
            collect_wire_documents(universal_jsonl_lines(bytes), path, bytes)
        }
        JsonlFraming::LfOnly => {
            collect_wire_documents(bytes.split(|byte| *byte == b'\n'), path, bytes)
        }
    }
}

/// Parse one framed document per line, retaining each line's exact authored
/// bytes as a zero-copy slice of `buffer`.
///
/// Diagnostics match [`collect_rows`]: the same UTF-8 trimming, the same
/// one-based line numbers, and the same `invalid JSON` message. Only the
/// decoded `Value` is omitted.
fn collect_wire_documents<'a>(
    lines: impl Iterator<Item = &'a [u8]>,
    path: Option<&Path>,
    buffer: &Bytes,
) -> Result<Vec<RawDocument>> {
    let mut documents = Vec::new();
    let shared_path: Option<Arc<Path>> = path.map(Arc::from);
    for (line_index, line) in lines.enumerate() {
        let (text, line) = match trim_jsonl_line_utf8(line) {
            Ok(text) => (Some(text), text.as_bytes()),
            Err(line) => (None, line),
        };
        if line.is_empty() {
            continue;
        }
        let origin = match &shared_path {
            Some(path) => RowOrigin::FileLine {
                path: Arc::clone(path),
                line: line_index + 1,
            },
            None => RowOrigin::Inline { index: line_index },
        };
        // Syntax-validate the line without materializing a tree; the token is a
        // subslice of `line`, which is a subslice of `buffer`, so `slice_ref`
        // keeps the document zero-copy.
        let raw: &RawValue = match text {
            Some(text) => serde_json::from_str(text),
            None => serde_json::from_slice(line),
        }
        .map_err(|error| DatasetError::Validation(format!("{origin}: invalid JSON: {error}")))?;
        documents.push(RawDocument {
            wire: buffer.slice_ref(raw.get().as_bytes()),
            origin,
        });
    }
    Ok(documents)
}

/// Regression coverage for the whole-file readers' source-buffer lifetime.
#[cfg(test)]
mod wire_retention_tests {
    use super::{
        DatasetSource, JsonlFraming, jsonl_rows, rows_from_owned_bytes,
        rows_from_owned_bytes_releasing,
    };
    use bytes::Bytes;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A `Bytes` owner whose drop is observable.
    ///
    /// [`Bytes::from_owner`] keeps the owner alive for every slice derived from
    /// it, so its drop flag proves whether returned rows still hold the source
    /// buffer. A `Vec`-backed `Bytes` cannot show this: only the allocation is
    /// freed and nothing observable runs.
    struct Owner {
        data: Vec<u8>,
        dropped: Arc<AtomicBool>,
    }

    impl AsRef<[u8]> for Owner {
        fn as_ref(&self) -> &[u8] {
            &self.data
        }
    }

    impl Drop for Owner {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    fn owned_source() -> (Bytes, Arc<AtomicBool>) {
        let dropped = Arc::new(AtomicBool::new(false));
        let source = Bytes::from_owner(Owner {
            data: b"{\"id\":1}\n{\"id\":2}\n{\"id\":3}\n".to_vec(),
            dropped: dropped.clone(),
        });
        (source, dropped)
    }

    /// Without the release path every row keeps a slice of `source`, so
    /// dropping the caller's only handle leaves the whole corpus resident.
    #[test]
    fn releasing_reader_drops_the_source_buffer_when_it_returns() {
        let (source, dropped) = owned_source();
        let rows = rows_from_owned_bytes_releasing(&source, None, JsonlFraming::LfOnly)
            .expect("the fixture is valid JSONL");
        assert_eq!(rows.len(), 3, "every framed record must still decode");
        assert!(
            rows.iter().all(|row| row.wire.is_none()),
            "a releasing reader must not retain any row's wire"
        );
        drop(source);
        assert!(
            dropped.load(Ordering::SeqCst),
            "the source buffer must be released once the last row is decoded"
        );
    }

    /// A byte source already owns its buffer, so `jsonl_rows` must hand each
    /// row a slice of it rather than a per-row copy.
    #[test]
    fn byte_source_rows_share_the_source_buffer() {
        let source = Bytes::from_static(b"{\"id\":1}\n{\"id\":2}\n");
        let rows = jsonl_rows(&DatasetSource::Bytes(source.clone())).expect("valid JSONL");
        assert_eq!(rows.len(), 2);
        let base = source.as_ptr() as usize;
        let end = base + source.len();
        for (index, row) in rows.iter().enumerate() {
            let wire = row
                .wire
                .as_deref()
                .expect("a retaining read keeps the wire");
            assert_eq!(wire, format!("{{\"id\":{}}}", index + 1).as_bytes());
            let pointer = wire.as_ptr() as usize;
            assert!(
                pointer >= base && pointer < end,
                "row {index}'s wire must be a slice of the source buffer, not a copy"
            );
        }
    }

    /// The mirrored case: a retaining reader's rows keep the buffer alive, so
    /// the release test above cannot pass by accident.
    #[test]
    fn retaining_reader_keeps_the_source_buffer_alive_with_the_rows() {
        let (source, dropped) = owned_source();
        let rows = rows_from_owned_bytes(&source, None, JsonlFraming::LfOnly)
            .expect("the fixture is valid JSONL");
        drop(source);
        assert!(
            !dropped.load(Ordering::SeqCst),
            "a retaining reader's rows must keep the source buffer alive"
        );
        assert_eq!(rows[1].wire.as_deref(), Some(b"{\"id\":2}".as_slice()));
        drop(rows);
        assert!(
            dropped.load(Ordering::SeqCst),
            "dropping the last row must release the source buffer"
        );
    }

    /// The wire-only reader returns the same authored bytes, in the same order,
    /// as the row reader, and keeps the same line-numbered diagnostic. It is
    /// the acquisition path for a consumer that never reads a decoded value.
    #[test]
    fn wire_documents_match_rows_and_keep_the_line_diagnostic() {
        use super::wire_documents_from_owned_bytes;

        let source = Bytes::from_static(b"{\"id\":1}\n{\"id\":2}\n{\"id\":3}\n");
        let rows = rows_from_owned_bytes(&source, None, JsonlFraming::Universal)
            .expect("the fixture is valid JSONL");
        let documents = wire_documents_from_owned_bytes(&source, None, JsonlFraming::Universal)
            .expect("the fixture is valid JSONL");
        assert_eq!(documents.len(), rows.len());
        for (document, row) in documents.iter().zip(&rows) {
            assert_eq!(Some(document.wire.as_ref()), row.wire.as_deref());
            assert_eq!(document.origin, row.origin);
        }

        let malformed = Bytes::from_static(b"{\"id\":1}\n{\"id\":");
        let row_error = rows_from_owned_bytes(&malformed, None, JsonlFraming::Universal)
            .expect_err("the second line is malformed")
            .to_string();
        let document_error =
            wire_documents_from_owned_bytes(&malformed, None, JsonlFraming::Universal)
                .expect_err("the second line is malformed")
                .to_string();
        assert_eq!(document_error, row_error);
        assert!(document_error.contains("invalid JSON"), "{document_error}");
    }
}

/// The JSONL readers decode through the `&str` entry point once a line is
/// valid UTF-8. These tests pin the validation that entry point must keep:
/// the same rejections the byte decoder produced, and the same content for
/// text that is valid.
#[cfg(test)]
mod decode_validation_tests {
    use super::{DatasetSource, jsonl_rows_lf_typed, rows_from_bytes_lf};
    use bytes::Bytes;
    use serde_json::Value;

    /// A row with bytes that are not valid UTF-8 inside a string.
    fn invalid_utf8_row() -> Vec<u8> {
        let mut line = br#"{"messages":[{"role":"user","content":""#.to_vec();
        line.extend_from_slice(&[0xff, 0xfe]);
        line.extend_from_slice(br#""}]}"#);
        line
    }

    /// The fast path must not turn an invalid-UTF-8 line into a decode: it
    /// falls back to the byte decoder, so the row still fails with that
    /// decoder's own error text.
    #[test]
    fn invalid_utf8_row_keeps_the_byte_decoder_error() {
        let line = invalid_utf8_row();
        let expected =
            serde_json::from_slice::<Value>(&line).expect_err("the fixture is not UTF-8");
        let error = rows_from_bytes_lf(&line, None).expect_err("invalid UTF-8 must be rejected");
        assert!(
            format!("{error}").contains(&expected.to_string()),
            "the rejection must keep the byte decoder's error: {error}"
        );
    }

    /// The typed channel mirrors the `Value` channel; both must reject the
    /// same bytes with the same text.
    #[test]
    fn typed_row_rejects_invalid_utf8_like_the_value_path() {
        let line = invalid_utf8_row();
        let value_error = rows_from_bytes_lf(&line, None)
            .expect_err("invalid UTF-8 must be rejected")
            .to_string();
        let typed_error = jsonl_rows_lf_typed(&DatasetSource::Bytes(Bytes::from(line)))
            .expect_err("invalid UTF-8 must be rejected")
            .to_string();
        assert_eq!(value_error, typed_error);
    }

    /// A raw control character inside a string is invalid JSON. The `&str`
    /// entry point still runs `skip_to_escape(true)`, so the rejection stands.
    #[test]
    fn raw_control_character_in_a_string_is_still_rejected() {
        let line = b"{\"messages\":[{\"role\":\"user\",\"content\":\"a\x01b\"}]}";
        let error = rows_from_bytes_lf(line, None).expect_err("a raw control character is invalid");
        assert!(
            format!("{error}").contains("control character"),
            "got {error}"
        );
    }

    /// A lone surrogate in a `\u` escape is invalid in a UTF-8 string and is
    /// rejected only because the escape scan keeps `validate = true`
    /// (`parse_unicode_escape`). An escaped control character such as
    /// `\u0000` is legal JSON and must still decode.
    #[test]
    fn lone_surrogate_escape_is_still_rejected() {
        let line = br#"{"messages":[{"role":"user","content":"a\udc00b"}]}"#;
        let error =
            rows_from_bytes_lf(line, None).expect_err("a lone surrogate is invalid in UTF-8");
        assert!(
            format!("{error}").to_lowercase().contains("surrogate"),
            "got {error}"
        );
    }

    /// `\u0000` is a legal JSON escape; the fast path must not start rejecting
    /// it.
    #[test]
    fn escaped_nul_still_decodes() {
        let line = br#"{"messages":[{"role":"user","content":"a\u0000b"}]}"#;
        let rows = rows_from_bytes_lf(line, None).expect("an escaped NUL is legal JSON");
        assert_eq!(
            rows[0].value["messages"][0]["content"].as_str(),
            Some("a\u{0}b")
        );
    }

    /// Valid multibyte text must decode to exactly the authored content.
    #[test]
    fn valid_multibyte_text_decodes() {
        let line = "{\"messages\":[{\"role\":\"user\",\"content\":\"héllo — ✓\"}]}";
        let rows = rows_from_bytes_lf(line.as_bytes(), None).expect("valid UTF-8 must decode");
        assert_eq!(rows.len(), 1, "one framed record");
        assert_eq!(
            rows[0].value["messages"][0]["content"].as_str(),
            Some("héllo — ✓")
        );
    }
}

/// Framing and padding coverage for the shared JSONL read seam.
///
/// The fast paths added for speed must be indistinguishable from the
/// general `&str` trimming and `slice::split` framing they replace, including
/// on inputs a corpus rarely contains.
#[cfg(test)]
mod jsonl_seam_tests {
    use super::{lf_jsonl_lines, trim_jsonl_line, universal_jsonl_lines};

    /// Every record `slice::split` would produce, in order.
    fn split_records(bytes: &[u8]) -> Vec<&[u8]> {
        bytes.split(|byte| *byte == b'\n').collect()
    }

    #[test]
    fn lf_framing_matches_split_on_every_shape() {
        for bytes in [
            b"".as_slice(),
            b"\n",
            b"a\n",
            b"a\nb",
            b"a\n\nb\n",
            b"\n\n\n",
            b"no newline at all",
            b"a\r\nb\n",
        ] {
            assert_eq!(
                lf_jsonl_lines(bytes).collect::<Vec<_>>(),
                split_records(bytes),
                "framing diverged for {bytes:?}"
            );
        }
    }

    #[test]
    fn universal_framing_terminates_on_cr_crlf_and_lf() {
        let records: Vec<&[u8]> = universal_jsonl_lines(b"a\r\nb\rc\nd").collect();
        assert_eq!(
            records,
            vec![
                b"a".as_slice(),
                b"b".as_slice(),
                b"c".as_slice(),
                b"d".as_slice()
            ]
        );
        // A trailing terminator does not yield a final empty record here: the
        // iterator stops at the empty remainder, which is the documented
        // behavior of this reader (unlike `slice::split`).
        let records: Vec<&[u8]> = universal_jsonl_lines(b"a\n").collect();
        assert_eq!(records, vec![b"a".as_slice()]);
    }

    #[test]
    fn unpadded_ascii_is_returned_untouched() {
        let line = br#"{"text":"hello"}"#;
        let trimmed = trim_jsonl_line(line);
        assert_eq!(trimmed, line);
        assert_eq!(
            trimmed.as_ptr(),
            line.as_ptr(),
            "the fast path must not copy"
        );
    }

    #[test]
    fn ascii_padding_is_stripped() {
        assert_eq!(trim_jsonl_line(b" \t\r\n{\"a\":1}\r\n\t "), br#"{"a":1}"#);
        assert_eq!(trim_jsonl_line(b"\x1c\x1f{}\x1e"), b"{}");
        assert_eq!(trim_jsonl_line(b"   "), b"");
    }

    #[test]
    fn non_ascii_padding_is_stripped_through_the_str_fallback() {
        // U+00A0 NO-BREAK SPACE and U+3000 IDEOGRAPHIC SPACE are Python
        // `str.strip()` padding but multi-byte, so the byte fast path must
        // defer to the decoded form.
        assert_eq!(trim_jsonl_line("\u{a0}{}\u{3000}".as_bytes()), b"{}");
    }

    #[test]
    fn invalid_utf8_is_left_intact_for_the_decoder_to_reject() {
        let line = b"{\"a\":\"\xff\"}";
        assert_eq!(trim_jsonl_line(line), line);
    }
}

#[cfg(test)]
mod trace_format_header_tests {
    use super::{is_consumed_trace_format_header, trace_format_header_value};
    use serde_json::json;

    /// The recognition rule is a JSON object whose ONLY top-level key is
    /// `_format`; everything else is ordinary row data.
    #[test]
    fn only_a_lone_format_key_is_a_header() {
        let header = json!({"_format": {"id": "mooncake_trace", "format_version": 1}});
        assert!(trace_format_header_value(&header).is_some());
        // A `_format` key beside data keys is row data.
        let inline = json!({"_format": {"id": "mooncake_trace"}, "timestamp": 0});
        assert!(trace_format_header_value(&inline).is_none());
        // Not an object, or no `_format` key at all.
        assert!(trace_format_header_value(&json!([1, 2])).is_none());
        assert!(trace_format_header_value(&json!({"timestamp": 0})).is_none());
    }

    /// The byte-level fast path must not decide recognition. JSON lets a key
    /// escape its characters, so `{"_format": …}` decodes to the same
    /// `_format` key the loader consumes while containing no `_format` bytes.
    /// A literal `_format` scan called that header row data and reintroduced
    /// the whole defect for it.
    #[test]
    fn an_escaped_format_key_is_still_a_header() {
        // `\u005f` is `_`; the bytes contain no `_format` substring.
        let escaped_underscore = b"{\"\\u005fformat\":{\"id\":\"mooncake_trace\"}}";
        assert!(
            is_consumed_trace_format_header(escaped_underscore),
            "an escaped `_` still decodes to the `_format` key the loader consumes"
        );
        // `\u0066` is `f`; the bytes contain NEITHER `_format` NOR `format`,
        // which is what made a `format` byte scan the wrong superset.
        let escaped_f = b"{\"_\\u0066ormat\":{\"id\":\"mooncake_trace\"}}";
        assert!(
            is_consumed_trace_format_header(escaped_f),
            "an escaped `f` decodes to `_format` while containing no `format` bytes"
        );
        // The same escapes in an ordinary record are still row data, because the
        // decoded object carries keys beside `_format`.
        let escaped_with_data = b"{\"\\u005fformat\":{\"id\":\"mooncake_trace\"},\"timestamp\":0}";
        assert!(!is_consumed_trace_format_header(escaped_with_data));
        // A record that merely mentions the word is decoded and rejected.
        assert!(!is_consumed_trace_format_header(
            br#"{"format":"csv","timestamp":0}"#
        ));
    }

    /// A header is skipped only for a family whose loader consumes it, so the
    /// count cannot undercount a file another loader decodes as a row.
    #[test]
    fn only_a_consuming_family_header_is_skipped() {
        assert!(is_consumed_trace_format_header(
            br#"{"_format":{"id":"mooncake_trace","format_version":1}}"#
        ));
        assert!(!is_consumed_trace_format_header(
            br#"{"_format":{"id":"bailian_trace","format_version":1}}"#
        ));
        // Padding is the caller's to strip; a padded line is not recognized.
        assert!(!is_consumed_trace_format_header(
            b"  {\"_format\":{\"id\":\"mooncake_trace\"}}"
        ));
        // A header whose `id` is not a string names no family.
        assert!(!is_consumed_trace_format_header(
            br#"{"_format":{"id":["mooncake_trace"]}}"#
        ));
        assert!(!is_consumed_trace_format_header(br#"{"timestamp":0}"#));
        assert!(!is_consumed_trace_format_header(b"not json"));
    }
}

#[cfg(test)]
mod json_document_tests {
    use super::{file, read_json_document};

    /// A gzip JSONL corpus named `.json` is inspected one record at a time.
    ///
    /// The decoded-byte ceiling is the observable: the first record is well
    /// under it while the full corpus is far over it. A reader that
    /// decompresses the corpus to decide its framing fails with
    /// `DecodedGzipLimit`; streaming the first record returns `None` and
    /// leaves the loader to stream the corpus under the same ceiling. Runs in
    /// a child because the ceiling is process-global.
    #[test]
    fn a_gzip_jsonl_corpus_named_json_is_not_materialized_whole() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.json");
        let mut plain = String::from("{\"text\":\"alpha\"}\n");
        for _ in 0..4096 {
            plain.push_str("{\"text\":\"padding-padding-padding-padding\"}\n");
        }
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, plain.as_bytes()).unwrap();
        std::fs::write(&path, encoder.finish().unwrap()).unwrap();

        // Above the first record, far below the corpus.
        let limit = 128u64;
        assert!(
            plain.len() as u64 > limit * 100,
            "the fixture must exceed the ceiling by a wide margin"
        );
        let limit = limit.to_string();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(a_gzip_jsonl_corpus_named_json_is_not_materialized_whole)
            ),
            &[(file::MAX_DECODED_BYTES_ENV, Some(limit.as_str()))],
        ) {
            return;
        }

        let document = read_json_document(&path)
            .expect("deciding a JSONL corpus's framing must not decompress the whole corpus");
        assert!(
            document.is_none(),
            "a JSONL corpus named .json is line-delimited, not one document"
        );
    }
}

#[cfg(test)]
mod redacted_label_tests {
    use super::{DatasetSource, trace_source_label};

    /// A remote source's label is a user-facing diagnostic, so its userinfo
    /// and credential query parameters must not survive. The host stays
    /// readable, which is the part a user needs to fix the failure.
    #[test]
    fn url_label_redacts_userinfo_and_credential_query_parameters() {
        let source = DatasetSource::Url(
            "https://user:password@example.invalid/data?token=secret".to_owned(),
        );
        let label = source.redacted_label();
        assert!(label.contains("example.invalid"), "{label}");
        for secret in ["user", "password", "secret"] {
            assert!(!label.contains(secret), "leaked {secret:?}: {label}");
        }
    }

    /// Every non-URL variant is already credential-free, so redaction must
    /// leave it byte-identical to `label()` — including the Hugging Face
    /// coordinates a graph diagnostic names.
    #[test]
    fn non_url_labels_are_unchanged() {
        let sources = [
            DatasetSource::Inline(serde_json::Value::Null),
            DatasetSource::Bytes(bytes::Bytes::from_static(b"[]")),
            DatasetSource::HuggingFace {
                dataset: "openai/gsm8k".to_owned(),
                config: "main".to_owned(),
                split: "train".to_owned(),
                max_rows: None,
                revision: None,
            },
        ];
        for source in sources {
            assert_eq!(source.redacted_label(), source.label(), "{source:?}");
        }
    }

    /// The trace loader's `{source}` reaches the same redaction; its inline
    /// rendering is deliberately narrower than `label()`.
    #[test]
    fn trace_source_label_redacts_a_remote_url() {
        let source = DatasetSource::Url(
            "https://user:password@example.invalid/data?token=secret".to_owned(),
        );
        let label = trace_source_label(&source);
        assert!(label.contains("example.invalid"), "{label}");
        for secret in ["user", "password", "secret"] {
            assert!(!label.contains(secret), "leaked {secret:?}: {label}");
        }
    }
}

#[cfg(test)]
mod media_column_tests {
    use super::default_media_column;

    /// `default_media_column` is the one owner of the format → defaulted media
    /// column mapping. The distributed controller's media-materialization check
    /// consumes both values — the option key and the default column name — while
    /// `auto`'s classification depends only on whether a key is present
    /// (`is_some()`), never on the values. Pin both values here so a value drift
    /// fails in the owning crate instead of silently changing the controller's
    /// `media_key`.
    #[test]
    fn default_media_column_pins_each_format_to_its_column_and_kind() {
        assert_eq!(
            default_media_column("mmvu"),
            Some(("video_column", "video")),
            "mmvu must default to the video column"
        );
        assert_eq!(
            default_media_column("hf_asr"),
            Some(("audio_column", "audio")),
            "hf_asr must default to the audio column"
        );
        assert_eq!(
            default_media_column("hf_instruction_response"),
            None,
            "a real format with no defaulted media column must map to None"
        );
    }
}
