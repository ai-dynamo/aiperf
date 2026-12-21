// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict JSON request/result contract for one native benchmark run.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::model::report::profile_contract::ProfileArtifactContract;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One plugins.yaml-shaped catalog entry.
#[derive(Debug, Serialize)]
pub struct CatalogEntry {
    /// Human-readable factory description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<&'static str>,
    /// Factory metadata consumed by Config preflight.
    #[serde(skip_serializing_if = "Value::is_null")]
    pub metadata: Value,
}

/// Linked runner inventory, reported through the in-process
/// `aiperf::execute_mode::capabilities_catalog` API and printed as JSON
/// by `aiperf --capabilities`.
#[derive(Debug, Serialize)]
pub struct Catalog {
    /// Catalog document version.
    pub schema_version: &'static str,
    /// Endpoint dialect inventory.
    pub endpoint: BTreeMap<String, CatalogEntry>,
    /// Transport inventory.
    pub transport: BTreeMap<String, CatalogEntry>,
    /// Custom dataset loaders. Kept for the plugins.yaml document shape;
    /// `AIPerfRegistry::catalog` (`aiperf_engine::runtime::registry`) leaves it
    /// empty -- Rust's `LoaderRegistry` is one flat, format-agnostic list
    /// with no custom/public split, so it is not mapped onto these two
    /// document fields.
    pub custom_dataset_loader: BTreeMap<String, CatalogEntry>,
    /// Public dataset loaders. Same caveat as [`Self::custom_dataset_loader`].
    pub public_dataset_loader: BTreeMap<String, CatalogEntry>,
    /// Dataset samplers, populated from the linked `SamplerRegistry`.
    pub dataset_sampler: BTreeMap<String, CatalogEntry>,
    /// Streaming dataset source inventory. Omitted when none is linked, so a
    /// non-streaming build serializes without the key.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub stream_source: BTreeMap<String, CatalogEntry>,
    /// Streaming format inventory.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub stream_format: BTreeMap<String, CatalogEntry>,
    /// Streaming session-program inventory.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub stream_session_program: BTreeMap<String, CatalogEntry>,
    /// Streaming action-sink inventory.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub stream_action_sink: BTreeMap<String, CatalogEntry>,
}

pub use crate::protocol::sidecar_input::{LiveStreamingSpec, OTelStreamingSpec};

/// Tokenizer source understood by the native dataset composer.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerSpec {
    /// Built-in encoding name, local tokenizer.json, or local model directory.
    #[serde(default = "default_tokenizer_name")]
    pub name: String,
    /// Count chat-shaped request bodies through the tokenizer's chat template.
    #[serde(default)]
    pub apply_chat_template: bool,
    /// Opt-in server-side tokenizer origin (e.g. `http://host:8000`).
    ///
    /// When set, tokenization is offloaded to the server's `/tokenize` and
    /// `/detokenize` endpoints instead of a local encoding, and [`name`] selects
    /// the model sent in tokenizer requests. Absent by default, which keeps the
    /// local built-in / Hugging Face path in force.
    ///
    /// [`name`]: Self::name
    #[serde(default)]
    pub server_url: Option<String>,
    /// Per-wire-model tokenizer names, keyed by the wire model name.
    ///
    /// Populated only when the run derives its tokenizer names from the model
    /// names (no explicit `tokenizer.name` authored): each model then
    /// tokenizes with its own alias-resolved tokenizer, matching the oracle's
    /// `TokenizerConfig.get_tokenizer_name_for_model` and
    /// `InferenceResultParser`'s per-model tokenizer table. An explicit
    /// `tokenizer.name` collapses every model onto [`Self::name`] and leaves
    /// this empty. A model absent from the map uses [`Self::name`].
    #[serde(default)]
    pub per_model: BTreeMap<String, String>,
    /// Identity of the [`Self::name`] binding.
    #[serde(default)]
    pub identity: TokenizerBindingIdentity,
    /// Identity of each [`Self::per_model`] binding, keyed by the wire model
    /// name. Identity belongs to the binding, not to the source: the same
    /// snapshot directory can be reached through a repository id and through
    /// its own local path, and those two bindings select different tokenizer
    /// classes. A model absent from the map has the default (empty) identity.
    #[serde(default)]
    pub per_model_identity: BTreeMap<String, TokenizerBindingIdentity>,
}

impl TokenizerSpec {
    /// The oracle `name_or_path` of `model`'s per-model binding, if any.
    pub fn model_name_or_path(&self, model: &str) -> Option<&str> {
        self.per_model_identity
            .get(model)
            .and_then(|identity| identity.name_or_path.as_deref())
    }
}

/// How one tokenizer binding was resolved, beyond its loadable source path.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerBindingIdentity {
    /// The oracle's `AutoTokenizer.from_pretrained` argument, when it is not
    /// the binding's source path.
    ///
    /// Online, the oracle passes the alias-resolved Hugging Face repository
    /// id, and a few repository ids select the raw `tokenizer.json` pipeline
    /// by name (`MODEL_IDS_TO_TOKENIZERS_BACKEND`). Lowering records that id
    /// for a source it resolved from the Hub while online. `None` loads the
    /// source under its own path, as the oracle loads a local directory or an
    /// offline snapshot.
    #[serde(default)]
    pub name_or_path: Option<String>,
    /// The resolved Hub repository, independent of online/offline mode, for
    /// prepared-artifact compatibility. `None` for local and built-in sources.
    #[serde(default)]
    pub repository: Option<String>,
    /// The class pipeline the binding loads with, for prepared-artifact
    /// compatibility. `None` when no Hugging Face class selection applies
    /// (built-in encodings and native tiktoken directories).
    #[serde(default)]
    pub class: Option<crate::tokenizers::ClassPipeline>,
}

impl Default for TokenizerSpec {
    fn default() -> Self {
        Self {
            name: default_tokenizer_name(),
            apply_chat_template: false,
            server_url: None,
            per_model: BTreeMap::new(),
            identity: TokenizerBindingIdentity::default(),
            per_model_identity: BTreeMap::new(),
        }
    }
}

fn default_tokenizer_name() -> String {
    "builtin".into()
}

/// Native metric aggregation settings lowered from Config v2.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsSpec {
    /// Optional trend timeslice duration in seconds.
    #[serde(default)]
    pub slice_duration_seconds: Option<f64>,
    /// Per-request SLO thresholds in each metric's display unit.
    #[serde(default)]
    pub slos: BTreeMap<String, f64>,
    /// Retain each Record-metric value in a bounded-memory t-digest sketch instead
    /// of the full value vector, trading exact percentiles for O(1) memory. Off by
    /// default; enabled by `AIPERF_METRICS_SKETCH` / `--sketch-metrics`.
    #[serde(default)]
    pub sketch: bool,
    /// Closed-loop steady-state windowing for concurrency-target runs. Disabled
    /// by default; enabled by `--steady-state`.
    #[serde(default)]
    pub steady_state: SteadyStateSpec,
    /// Client/server token-count discrepancy threshold, in percentage points.
    /// Absent selects the native default.
    #[serde(default)]
    pub usage_diff_threshold_pct: Option<f64>,
    /// Requested-vs-actual OSL threshold, in percentage points. Absent selects
    /// the native default.
    #[serde(default)]
    pub osl_mismatch_threshold_pct: Option<f64>,
    /// Absolute OSL-mismatch cap in tokens. Absent selects the native default.
    #[serde(default)]
    pub osl_mismatch_max_tokens: Option<f64>,
    /// T-digest compression for sketch retention (integer 20..=10000,
    /// validated; default 500). Resolved once by the native parent from
    /// `AIPERF_METRICS_TDIGEST_COMPRESSION`; engine/controller/workers consume
    /// only this typed value.
    #[serde(default)]
    pub tdigest_compression: Option<u32>,
}

/// Steady-state windowing settings lowered from Config v2.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SteadyStateSpec {
    /// Enables steady-state detection and summarization.
    #[serde(default)]
    pub enabled: bool,
    /// Occupancy fraction of the concurrency target; absent selects the native
    /// default (0.8). Must be a finite number in `(0, 1]` when present; an
    /// out-of-range value is refused at config validation.
    #[serde(default)]
    pub fraction: Option<f64>,
    /// Hybrid latency mode: latency/percentile metrics come from the whole
    /// profiling phase, only throughput comes from the steady window.
    #[serde(default)]
    pub hybrid_latency: bool,
}

impl From<crate::config::model::metrics::SteadyState> for SteadyStateSpec {
    fn from(value: crate::config::model::metrics::SteadyState) -> Self {
        Self {
            enabled: value.enabled,
            fraction: value.fraction,
            hybrid_latency: value.hybrid_latency,
        }
    }
}

impl TryFrom<crate::config::model::metrics::Metrics> for MetricsSpec {
    type Error = String;

    /// Lower the authoring-shaped config metrics to the runner spec: coerce the
    /// open `slos` value bag to `f64` and unwrap the optional `sketch`/
    /// `steady_state` to their concrete forms. Fails if any SLO threshold is not
    /// a number; the caller propagates that error and refuses the run rather
    /// than defaulting the whole metrics policy.
    fn try_from(value: crate::config::model::metrics::Metrics) -> Result<Self, String> {
        let mut slos = BTreeMap::new();
        for (key, raw) in value.slos {
            let number = raw
                .as_f64()
                .ok_or_else(|| format!("metrics.slos[{key:?}] must be a number"))?;
            slos.insert(key, number);
        }
        Ok(Self {
            slice_duration_seconds: value.slice_duration_seconds,
            slos,
            sketch: value.sketch.unwrap_or(false),
            steady_state: value
                .steady_state
                .map(SteadyStateSpec::from)
                .unwrap_or_default(),
            usage_diff_threshold_pct: value.usage_diff_threshold_pct,
            osl_mismatch_threshold_pct: value.osl_mismatch_threshold_pct,
            osl_mismatch_max_tokens: value.osl_mismatch_max_tokens,
            tdigest_compression: value.tdigest_compression,
        })
    }
}

/// Artifact paths relative to the exclusive run directory.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactSpec {
    /// Per-request metrics JSONL path, or absent when records are disabled.
    #[serde(default)]
    pub records_path: Option<PathBuf>,
    /// Wide per-request metrics Parquet sidecar path, or absent when the
    /// columnar export is disabled. Parquet is an unconditional dependency, so
    /// every build decodes and honours this field.
    #[serde(default)]
    pub records_parquet_path: Option<PathBuf>,
    /// Per-request metrics CSV sidecar path (`profile_export_records.csv`), or
    /// absent when the CSV export is disabled.
    #[serde(default)]
    pub records_csv_path: Option<PathBuf>,
    /// Raw request/response JSONL path, or absent when raw
    /// capture is disabled.
    #[serde(default)]
    pub raw_path: Option<PathBuf>,
    /// Aggregated profiling response text and selected metrics JSON path.
    #[serde(default)]
    pub outputs_path: Option<PathBuf>,
    /// Per-session formatted request payloads (`inputs.json`) path, or absent
    /// when the inputs export is disabled.
    #[serde(default)]
    pub inputs_path: Option<PathBuf>,
    /// Include transport timing details on JSONL records.
    #[serde(default)]
    pub trace: bool,
    /// Normalized export stem driving the summary, timeslice, GPU-telemetry,
    /// and server-metrics export filenames; absent → built-in per-file names.
    #[serde(default)]
    pub export_stem: Option<String>,
    /// Pre-rendered user files to materialize under the run artifact directory;
    /// the entry type is the typed model's own
    /// [`crate::config::model::artifacts::UserFile`].
    #[serde(default)]
    pub user_files: Vec<crate::config::model::artifacts::UserFile>,
    /// Base path (relative to the run directory) for the `--dry-run` dataset
    /// analysis artifact family. When set, both the graph and scheduled paths
    /// retain records (it disqualifies exact-fold) and emit
    /// `dataset_analysis.{txt,json,csv,html}` beside this path. Absent when
    /// the analysis is not requested. Populated by the CLI dry-run gating.
    #[serde(default)]
    pub dataset_analysis_path: Option<PathBuf>,
    /// KV-cache block size (tokens) for the dry-run cache-reuse analysis. Absent →
    /// the analysis default (16). Ignored when `dataset_analysis_path` is absent.
    #[serde(default)]
    pub dataset_analysis_block_size: Option<u32>,
    /// Explicit realized-LRU cache capacity (blocks) added as a sweep point in the
    /// dry-run analysis. Ignored when `dataset_analysis_path` is absent.
    #[serde(default)]
    pub dataset_analysis_cache_blocks: Option<u64>,
    /// Request per-conversation breakdowns in the dry-run analysis. Ignored when
    /// `dataset_analysis_path` is absent.
    #[serde(default)]
    pub dataset_analysis_per_conversation: bool,
    /// Recorded-agent tool timing output path.
    #[serde(default)]
    pub graph_tool_time_path: Option<PathBuf>,
    /// Recorded-agent trace summary output path.
    #[serde(default)]
    pub graph_trace_summary_path: Option<PathBuf>,
    /// Recorded-agent normalized replay metrics JSON output path.
    #[serde(default)]
    pub graph_replay_metrics_path: Option<PathBuf>,
    /// Optional recorded-agent normalized replay metrics CSV output path.
    #[serde(default)]
    pub graph_replay_metrics_csv_path: Option<PathBuf>,
    /// Recorded-agent replay failure output path.
    #[serde(default)]
    pub graph_replay_failures_path: Option<PathBuf>,
    /// Recorded-agent replay provenance output path.
    #[serde(default)]
    pub graph_replay_provenance_path: Option<PathBuf>,
    /// Recorded-agent backend metadata output path.
    #[serde(default)]
    pub graph_replay_backend_metadata_path: Option<PathBuf>,
    /// Explicitly selected profile artifact contract; absent resolves to the
    /// native default. Decoded (never stripped) so distributed worker groups
    /// observe the same selection as the parent. Optional-but-non-null like
    /// the typed model field.
    #[serde(
        default,
        deserialize_with = "crate::model::report::profile_contract::deserialize_optional_profile_contract"
    )]
    pub profile_contract: Option<ProfileArtifactContract>,
}

pub use crate::protocol::sidecar_input::{
    GpuTelemetryMetricSpec, GpuTelemetrySourceSpec, GpuTelemetrySpec, GpuTelemetryUnitSpec,
    NetworkLatencyProbeSpec, NetworkLatencySpec, ServerMetricsDiscoveryMode,
    ServerMetricsDiscoverySpec, ServerMetricsFormatSpec, ServerMetricsSpec, ServerMetricsTlsSpec,
};

/// Selection policy for one or more inference models.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelsSpec {
    /// Model selection algorithm.
    #[serde(default)]
    pub strategy: ModelSelectionStrategy,
    /// Non-empty model list.
    pub items: Vec<ModelItemSpec>,
}

impl From<crate::config::model::models::ModelStrategy> for ModelSelectionStrategy {
    fn from(value: crate::config::model::models::ModelStrategy) -> Self {
        use crate::config::model::models::ModelStrategy;
        match value {
            ModelStrategy::RoundRobin => Self::RoundRobin,
            ModelStrategy::Random => Self::Random,
            ModelStrategy::Weighted => Self::Weighted,
        }
    }
}

impl From<crate::config::model::models::Models> for ModelsSpec {
    /// Lower the authoring models section to the runner spec. `config::ModelItem`
    /// is already `{name, weight}`, so this is a direct field map with no `Value`
    /// round-trip.
    fn from(value: crate::config::model::models::Models) -> Self {
        Self {
            strategy: value.strategy.into(),
            items: value
                .items
                .into_iter()
                .map(|item| ModelItemSpec {
                    name: item.name,
                    weight: item.weight,
                })
                .collect(),
        }
    }
}

/// Supported model selection algorithms.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelSelectionStrategy {
    /// Deterministic cycling in authored order.
    #[default]
    RoundRobin,
    /// Uniform random selection.
    Random,
    /// Authored weighted random selection.
    Weighted,
}

/// One selectable inference model.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelItemSpec {
    /// Server-facing model identifier.
    pub name: String,
    /// Required only for weighted selection.
    #[serde(default)]
    pub weight: Option<f64>,
}

// One declaration owns public variants and the private gated serde image.
// Field serde attributes are emitted only on the private image: deriving
// `Deserialize` on PhaseSpec itself would expose an inherent validation-free
// deserialize method. The image also generates the `Serialize` impl (see
// `impl Serialize for PhaseSpec`), which is what lets the config-to-protocol
// projection encode an already-typed `PhaseSpec` instead of re-decoding the
// config phase JSON.
macro_rules! define_phase_spec {
    ($( $(#[$variant_doc:meta])* $variant:ident {
        $( $(#[$field_doc:meta])* [$($serde_attr:tt)*] $field:ident: $ty:ty, )*
    }, )*) => {
        /// Ordered phase variants accepted by the native scheduler.
        /// Serialization and deserialization share the gated semantic validation.
        #[derive(Clone)]
        pub enum PhaseSpec {
            $( $(#[$variant_doc])* $variant { $( $(#[$field_doc])* $field: $ty, )* }, )*
        }
        #[derive(Deserialize, Serialize)]
        #[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields, remote = "PhaseSpec")]
        enum PhaseSpecDef {
            $( $variant { $( $($serde_attr)* $field: $ty, )* }, )*
        }
    };
}

define_phase_spec! {
    /// Closed-loop concurrency scheduling.
    Concurrency {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Active session limit.
        []
        concurrency: usize,
    },
    /// Poisson request-rate scheduling.
    Poisson {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Mean turns per second.
        []
        rate: f64,
        /// Optional active-session cap.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
    /// Gamma request-rate scheduling.
    Gamma {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Mean turns per second.
        []
        rate: f64,
        /// Gamma shape parameter.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        smoothness: Option<f64>,
        /// Optional active-session cap.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
    /// Neyman–Scott clustered request-rate scheduling.
    NeymanScott {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Aggregate mean requests per second.
        []
        rate: f64,
        /// Expected offspring count per cluster.
        [#[serde(default = "crate::config::model::phase::default_cluster_size")]]
        cluster_size: f64,
        /// Cluster displacement time scale, seconds.
        [#[serde(default = "crate::config::model::phase::default_cluster_span")]]
        cluster_span: f64,
        /// Optional active-session cap.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
    /// Bartlett–Lewis clustered request-rate scheduling.
    BartlettLewis {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Aggregate mean requests per second.
        []
        rate: f64,
        /// Expected arrivals per cluster, at least one.
        [#[serde(default = "crate::config::model::phase::default_cluster_size")]]
        cluster_size: f64,
        /// Cluster lifetime time scale, seconds.
        [#[serde(default = "crate::config::model::phase::default_cluster_span")]]
        cluster_span: f64,
        /// Optional active-session cap.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
    /// Cox arrivals with piecewise-constant Gamma-modulated intensity.
    Cox {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Aggregate mean requests per second.
        []
        rate: f64,
        /// Gamma intensity multiplier shape.
        [#[serde(default = "crate::config::model::phase::default_intensity_shape")]]
        intensity_shape: f64,
        /// Intensity refresh interval, seconds.
        [#[serde(default = "crate::config::model::phase::default_intensity_interval")]]
        intensity_interval: f64,
        /// Optional active-session cap.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
    /// Constant-interval request-rate scheduling.
    Constant {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Mean turns per second.
        []
        rate: f64,
        /// Optional active-session cap.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
    /// Per-user open-loop pacing and churn.
    UserCentric {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Aggregate turns per second across users.
        []
        rate: f64,
        /// Initial number of simulated users.
        []
        users: usize,
        /// Optional concurrent-session cap.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
    /// Replay dataset-authored timestamps.
    FixedSchedule {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Normalize the first retained timestamp to phase start.
        [#[serde(default = "true_value")]]
        auto_offset: bool,
        /// Inclusive trace filter and manual schedule zero in milliseconds.
        [#[serde(default, skip_serializing_if = "Option::is_none", serialize_with = "serialize_optional_integral_f64")]]
        start_offset: Option<f64>,
        /// Inclusive trace end filter in milliseconds.
        [#[serde(default, skip_serializing_if = "Option::is_none", serialize_with = "serialize_optional_integral_f64")]]
        end_offset: Option<f64>,
        /// Optional session-concurrency cap (oracle `FixedSchedulePhase.concurrency`).
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
    /// AgentX agentic-replay: per-trajectory t\*-sampled warmup→profiling dispatch
    /// with byte-exact cache-bust. The mode owns its own timing (t\*, warmup leads,
    /// profiling offsets) and reuses the scheduled runtime for transport/metrics.
    AgenticReplay {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Trajectory-start window lower ratio (`--trajectory-start-min-ratio`).
        [#[serde(default)]]
        start_min_ratio: f64,
        /// Trajectory-start window upper ratio (`--trajectory-start-max-ratio`).
        [#[serde(default = "one_value")]]
        start_max_ratio: f64,
        /// Per-tree PROFILING runtime idle-watchdog cap in seconds.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        idle_gap_cap_seconds: Option<f64>,
        /// Global system-idle cap in seconds; shifts pending replay work without rewriting trace timing.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        system_idle_gap_cap_seconds: Option<f64>,
        /// Anchor each phase-start burst at the earliest post-t\* request
        /// (`--burst-phase-starts`) instead of spreading by recorded offset.
        [#[serde(default)]]
        burst_phase_starts: bool,
        /// Opt-in finite replay: select each distinct loaded root at
        /// most once at its recorded turn 0, never recycle a drained lane, and
        /// end after every selected tree has drained. Default off preserves the
        /// existing steady-state/duration modes unchanged.
        [#[serde(default)]]
        finite_replay: bool,
        /// Live session-tree lanes (`--concurrency`): the oracle samples exactly
        /// this many trajectories and keeps exactly this many trees live,
        /// recycling a lane only after its whole tree drains. The workload owns
        /// this tree-level cap, so [`PhaseSpec::concurrency`] stays `None`
        /// (per-session issuer slots would starve subagent children).
        []
        concurrency: usize,
    },
    /// Source-paced graph load: the graph source sets the arrival pace.
    ///
    /// Graph-only. Carries the shared phase policy but authors no rate; the
    /// source supplies its own pacing. Legal only with a graph source that
    /// supplies its own pacing — today `generated_agent` alone.
    SourcePaced {
        /// Shared phase policy.
        [#[serde(flatten)]]
        common: PhaseCommonSpec,
        /// Optional stream-count override: replaces a streams profile's
        /// `concurrent_sessions`, bounding root sessions in flight, not
        /// requests. The source owns this cap, so [`PhaseSpec::concurrency`]
        /// stays `None`; an arrival profile refuses it at run start.
        [#[serde(default, skip_serializing_if = "Option::is_none")]]
        concurrency: Option<usize>,
    },
}

#[cfg(test)]
mod phase_definition_tests {
    use super::*;

    #[test]
    fn generated_phase_definition_preserves_defaults_and_validation_gate() {
        let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
        }))
        .unwrap();
        assert!(matches!(
            phase,
            PhaseSpec::FixedSchedule {
                auto_offset: true,
                concurrency: None,
                ..
            }
        ));
        let mut phase: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "agentic_replay", "name": "profiling", "exclude_from_results": false,
            "concurrency": 1,
        }))
        .unwrap();
        assert!(matches!(
            phase,
            PhaseSpec::AgenticReplay {
                start_min_ratio: 0.0,
                start_max_ratio: 1.0,
                burst_phase_starts: false,
                ..
            }
        ));
        let encoded = serde_json::to_value(&phase).expect("encode agentic replay");
        assert!(encoded.get("idle_gap_cap_seconds").is_none());
        let PhaseSpec::AgenticReplay {
            idle_gap_cap_seconds,
            ..
        } = &mut phase
        else {
            panic!("agentic replay variant");
        };
        *idle_gap_cap_seconds = Some(2.5);
        let encoded = serde_json::to_value(&phase).expect("encode agentic replay with idle cap");
        assert_eq!(encoded["idle_gap_cap_seconds"], serde_json::json!(2.5));
        assert!(
            serde_json::from_value::<PhaseSpec>(serde_json::json!({
                "type": "agentic_replay", "name": "profiling", "exclude_from_results": false,
                "concurrency": 1, "start_min_ratio": 0.9, "start_max_ratio": 0.1,
            }))
            .is_err()
        );
        assert!(
            serde_json::from_value::<PhaseSpec>(serde_json::json!({
                "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
                "unknown_policy": true,
            }))
            .is_err()
        );
    }

    #[test]
    fn serialization_applies_the_same_semantic_gate_as_deserialization() {
        let mut agentic: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "agentic_replay", "name": "profiling", "exclude_from_results": false,
            "concurrency": 1,
        }))
        .expect("valid agentic replay");
        let PhaseSpec::AgenticReplay {
            start_min_ratio, ..
        } = &mut agentic
        else {
            panic!("agentic replay variant");
        };
        *start_min_ratio = 5.0;
        let error =
            serde_json::to_value(&agentic).expect_err("out-of-range ratio must not serialize");
        assert!(error.to_string().contains("start_min_ratio"), "{error}");

        let mut agentic: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "agentic_replay", "name": "profiling", "exclude_from_results": false,
            "concurrency": 1,
        }))
        .expect("valid agentic replay");
        let PhaseSpec::AgenticReplay { concurrency, .. } = &mut agentic else {
            panic!("agentic replay variant");
        };
        *concurrency = 0;
        let error = serde_json::to_value(&agentic)
            .expect_err("zero agentic concurrency must not serialize");
        assert!(error.to_string().contains("at least 1"), "{error}");

        let mut source_paced: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "source_paced", "name": "profiling", "exclude_from_results": false,
            "concurrency": 1,
        }))
        .expect("valid source-paced phase");
        let PhaseSpec::SourcePaced { concurrency, .. } = &mut source_paced else {
            panic!("source-paced variant");
        };
        *concurrency = Some(0);
        let error = serde_json::to_value(&source_paced)
            .expect_err("zero source-paced concurrency must not serialize");
        assert!(error.to_string().contains("at least 1"), "{error}");
    }
    #[test]
    fn fixed_schedule_offsets_preserve_fractional_zero_and_range_forms() {
        let phase = |start_offset| {
            let mut phase: PhaseSpec = serde_json::from_value(serde_json::json!({
                "type": "fixed_schedule", "name": "profiling",
                "exclude_from_results": false,
            }))
            .expect("valid fixed schedule");
            let PhaseSpec::FixedSchedule {
                start_offset: offset,
                ..
            } = &mut phase
            else {
                panic!("fixed schedule variant");
            };
            *offset = Some(start_offset);
            phase
        };
        for (value, expected) in [
            (10.0, serde_json::json!(10)),
            (10.5, serde_json::json!(10.5)),
            (-0.0, serde_json::json!(0)),
        ] {
            let encoded = serde_json::to_value(phase(value)).expect("offset encodes");
            assert_eq!(encoded["start_offset"], expected, "value={value:?}");
        }

        let encoded = serde_json::to_value(phase(i64::MIN as f64)).expect("lower edge encodes");
        assert_eq!(encoded["start_offset"], serde_json::json!(i64::MIN));
        let upper_exclusive = -(i64::MIN as f64);
        let encoded = serde_json::to_value(phase(upper_exclusive)).expect("upper edge encodes");
        assert_eq!(encoded["start_offset"], serde_json::json!(upper_exclusive));
        let below_upper = upper_exclusive - 1024.0;
        let encoded = serde_json::to_value(phase(below_upper)).expect("integer below edge encodes");
        assert_eq!(
            encoded["start_offset"],
            serde_json::json!(below_upper as i64)
        );
    }
}

const fn true_value() -> bool {
    true
}

const fn one_value() -> f64 {
    1.0
}

/// Keep authored integral fixed-schedule offsets as JSON integers on the
/// internal workload-config boundary. Direct protocol decoding still admits
/// fractional offsets, so non-integral values retain their floating-point form.
fn serialize_optional_integral_f64<S>(value: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        Some(value)
            if value.is_finite()
                && value.fract() == 0.0
                && *value >= i64::MIN as f64
                && *value < -(i64::MIN as f64) =>
        {
            serializer.serialize_i64(*value as i64)
        }
        Some(value) => serializer.serialize_f64(*value),
        None => serializer.serialize_none(),
    }
}

/// Policy shared by every phase scheduling variant.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseCommonSpec {
    /// Stable workflow phase name.
    pub name: String,
    /// Semantic role (`warmup` or `profiling`); inferred for canonical names when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<PhaseRoleSpec>,
    /// Exclude phase metrics from profiling output.
    pub exclude_from_results: bool,
    /// Stop after this many issued turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests: Option<u64>,
    /// Stop after this many started sessions, or resolve one full dataset pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sessions: Option<crate::config::model::phase::PhaseSessions>,
    /// Runtime-only full-pass provenance retained after resolving the public bound.
    #[serde(skip)]
    pub sessions_from_dataset: bool,
    /// Stop after this duration in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// Prefill concurrency cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_concurrency: Option<usize>,
    /// Additional return grace after duration expiry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// Handoff after sending instead of waiting for returns.
    #[serde(default)]
    pub seamless: bool,
    /// Session-concurrency ramp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency_ramp: Option<RampSpec>,
    /// Prefill-concurrency ramp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ramp: Option<RampSpec>,
    /// Request-rate ramp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_ramp: Option<RampSpec>,
    /// Post-send cancellation policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancellation: Option<CancellationSpec>,
    /// Optional single-run adaptive load controller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_scale: Option<AdaptiveScaleSpec>,
    /// Optional agentic cache-warmup duration in seconds. Recorded-graph execution
    /// uses it as the cache-pressure window; absence selects the pair's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agentic_cache_warmup_duration: Option<f64>,
    /// Deterministic cache-pressure warmup request budget per concurrency lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_requests_per_lane: Option<u32>,
    /// Agentic auto-warmup barrier grace in seconds (`--agentic-warmup-grace-period`).
    /// Applied only to the synthesized agentic warmup phase, not profiling grace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agentic_warmup_grace_period: Option<f64>,
    /// Abort profiling when `errors/total` exceeds this ratio after a grace floor
    /// of `max(concurrency, 10)` records (`--failed-request-threshold`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_request_threshold: Option<f64>,
    /// Piecewise-linear request-rate schedule (mutually exclusive with scalar `rate`).
    #[serde(default, alias = "rateSeries", skip_serializing_if = "Option::is_none")]
    pub rate_series: Option<RateSeriesSpec>,
}

/// Semantic runtime role for one authored phase.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PhaseRoleSpec {
    /// Excluded from aggregate profiling results.
    Warmup,
    /// Contributes to benchmark results.
    Profiling,
}

/// Piecewise-linear request-rate schedule on the wire.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RateSeriesSpec {
    /// Strictly increasing control points (≥2).
    pub points: Vec<RateSeriesPointSpec>,
}

/// One request-rate control point.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RateSeriesPointSpec {
    #[serde(alias = "timeS")]
    pub time_s: f64,
    pub qps: f64,
}

impl PhaseCommonSpec {
    /// Resolve the semantic role, inferring canonical names when `kind` is omitted.
    pub fn semantic_role(&self) -> PhaseRoleSpec {
        use crate::config::model::phase::{PhaseRole, semantic_phase_role};
        let kind = self.kind.map(|kind| match kind {
            PhaseRoleSpec::Warmup => PhaseRole::Warmup,
            PhaseRoleSpec::Profiling => PhaseRole::Profiling,
        });
        match semantic_phase_role(&self.name, kind, self.exclude_from_results) {
            PhaseRole::Warmup => PhaseRoleSpec::Warmup,
            PhaseRole::Profiling => PhaseRoleSpec::Profiling,
        }
    }

    /// Whether this phase is excluded from aggregate profiling results.
    pub fn is_warmup(&self) -> bool {
        matches!(self.semantic_role(), PhaseRoleSpec::Warmup)
    }
}

/// Fully resolved adaptive-scale policy for one profiling phase.
///
/// The wire carries the effective maximum rather than asking the native runner
/// to rediscover an omitted-field default.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveScaleSpec {
    /// Controlled live load variable.
    pub control_variable: AdaptiveControlVariableSpec,
    /// Inclusive lower bound, preserving its authored JSON numeric form.
    pub minimum: serde_json::Number,
    /// Inclusive upper bound after Config-v2 inference, preserving its JSON numeric form.
    pub maximum: serde_json::Number,
    /// Tumbling assessment-window duration in seconds.
    pub assessment_period_seconds: f64,
    /// Required boundary hold duration in seconds.
    pub sustain_duration_seconds: f64,
    /// Minimum successful completions for a conclusive window.
    pub min_completed_requests: usize,
    /// Controller strategy; exactly one algorithm is currently supported.
    pub strategy_type: AdaptiveStrategyTypeSpec,
    /// Control increment policy.
    pub step_policy: AdaptiveStepPolicySpec,
    /// Minimum increment for SLA-margin scaling.
    pub base_step: usize,
    /// Largest SLA-margin multiplier.
    pub max_step_multiplier: usize,
    /// Current-value percentage for fixed-percent steps.
    pub step_percent: f64,
    /// Conjunctive SLA filters in authored order.
    pub sla_filters: Vec<AdaptiveSlaFilterSpec>,
}

impl AdaptiveScaleSpec {
    /// Numeric minimum for the runtime controller, without changing the wire form.
    pub fn minimum_as_f64(&self) -> Result<f64, String> {
        self.minimum
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| "adaptive minimum is not representable as a finite f64".to_owned())
    }

    /// Numeric maximum for the runtime controller, without changing the wire form.
    pub fn maximum_as_f64(&self) -> Result<f64, String> {
        self.maximum
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| "adaptive maximum is not representable as a finite f64".to_owned())
    }

    /// Check both authored bounds for consumers that require finite f64 values.
    fn validate_numeric_forms(&self) -> Result<(), String> {
        self.minimum_as_f64()?;
        self.maximum_as_f64()?;
        Ok(())
    }
}

/// Live control variable supported by the native actuator registry.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveControlVariableSpec {
    /// Session concurrency.
    Concurrency,
    /// Requests admitted but awaiting their first token.
    PrefillConcurrency,
    /// Mean issue rate.
    RequestRate,
    /// Active user-centric target.
    Users,
}

/// Supported adaptive controller strategy.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveStrategyTypeSpec {
    /// Monotone discover, boundary sustain, and one recovery.
    RampUntilFail,
}

/// Adaptive step-size policy.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveStepPolicySpec {
    /// Scale a base increment using the tightest normalized SLA margin.
    SlaMargin,
    /// Increment by a fixed percentage of the current control value.
    FixedPercentStep,
}

/// One adaptive SLA predicate.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveSlaFilterSpec {
    /// Supported metric tag or alias.
    pub metric_tag: String,
    /// Aggregate statistic.
    pub stat: String,
    /// Comparison operator.
    pub op: String,
    /// Finite threshold in the metric's public display unit.
    pub threshold: f64,
}

/// One Clock-driven phase ramp.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RampSpec {
    /// Total duration in seconds.
    pub duration: f64,
    /// Curve type.
    #[serde(default)]
    pub strategy: RampStrategySpec,
}

/// Arrival pattern selecting the inter-arrival distribution.
///
/// Pure wire/authoring vocabulary: `aiperf-adaptive`'s interval
/// generators map each variant onto a concrete distribution implementation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArrivalPattern {
    /// Fixed interval `1/rate` — deterministic, evenly spaced.
    Constant,
    /// Exponential inter-arrivals (a Poisson process); realistic bursty traffic.
    Poisson,
    /// Gamma inter-arrivals with tunable burstiness (`shape = smoothness`):
    /// `< 1` burstier, `= 1` Poisson-equivalent, `> 1` smoother.
    Gamma,
    /// Poisson parents with a random cluster of displaced offspring.
    NeymanScott {
        /// Expected offspring count per cluster.
        cluster_size: f64,
        /// Cluster displacement time scale, seconds.
        cluster_span: f64,
    },
    /// Poisson parents with a finite offspring train.
    BartlettLewis {
        /// Expected arrivals per cluster, including its first arrival.
        cluster_size: f64,
        /// Cluster lifetime time scale, seconds.
        cluster_span: f64,
    },
    /// Poisson arrivals conditional on a piecewise-constant random intensity.
    Cox {
        /// Gamma intensity multiplier shape.
        intensity_shape: f64,
        /// Intensity refresh interval, seconds.
        intensity_interval: f64,
    },
    /// Zero delay; throughput is bounded by the concurrency limit, not a rate.
    ConcurrencyBurst,
}

/// Supported Clock-driven ramp curves.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RampStrategySpec {
    /// Linear curve.
    #[default]
    Linear,
    /// Exponential ease-in curve.
    Exponential,
    /// Seeded Poisson step trajectory.
    Poisson,
}

/// Post-send cancellation configuration.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CancellationSpec {
    /// Percentage in `[0, 100]`.
    pub rate: f64,
    /// Delay after request send completion in seconds.
    #[serde(default)]
    pub delay: f64,
}

impl PhaseSpec {
    /// Shared policy fields.
    pub fn common(&self) -> &PhaseCommonSpec {
        match self {
            Self::Concurrency { common, .. }
            | Self::Poisson { common, .. }
            | Self::NeymanScott { common, .. }
            | Self::BartlettLewis { common, .. }
            | Self::Cox { common, .. }
            | Self::Gamma { common, .. }
            | Self::Constant { common, .. }
            | Self::UserCentric { common, .. }
            | Self::FixedSchedule { common, .. }
            | Self::AgenticReplay { common, .. }
            | Self::SourcePaced { common, .. } => common,
        }
    }

    /// Mutable shared policy fields.
    pub fn common_mut(&mut self) -> &mut PhaseCommonSpec {
        match self {
            Self::Concurrency { common, .. }
            | Self::Poisson { common, .. }
            | Self::NeymanScott { common, .. }
            | Self::BartlettLewis { common, .. }
            | Self::Cox { common, .. }
            | Self::Gamma { common, .. }
            | Self::Constant { common, .. }
            | Self::UserCentric { common, .. }
            | Self::FixedSchedule { common, .. }
            | Self::AgenticReplay { common, .. }
            | Self::SourcePaced { common, .. } => common,
        }
    }

    /// Effective session-concurrency target.
    pub fn concurrency(&self) -> Option<usize> {
        match self {
            Self::Concurrency { concurrency, .. } => Some(*concurrency),
            Self::Poisson { concurrency, .. }
            | Self::NeymanScott { concurrency, .. }
            | Self::BartlettLewis { concurrency, .. }
            | Self::Cox { concurrency, .. }
            | Self::Gamma { concurrency, .. }
            | Self::Constant { concurrency, .. }
            | Self::UserCentric { concurrency, .. }
            | Self::FixedSchedule { concurrency, .. } => *concurrency,
            Self::AgenticReplay { .. } | Self::SourcePaced { .. } => None,
        }
    }

    /// Request-rate arrival policy, absent for schedule-authored workloads.
    pub fn request_arrival(&self) -> Option<(ArrivalPattern, Option<f64>, Option<f64>)> {
        match self {
            Self::Concurrency { .. } => Some((ArrivalPattern::ConcurrencyBurst, None, None)),
            Self::Poisson { rate, .. } => Some((ArrivalPattern::Poisson, Some(*rate), None)),
            Self::NeymanScott {
                rate,
                cluster_size,
                cluster_span,
                ..
            } => Some((
                ArrivalPattern::NeymanScott {
                    cluster_size: *cluster_size,
                    cluster_span: *cluster_span,
                },
                Some(*rate),
                None,
            )),
            Self::BartlettLewis {
                rate,
                cluster_size,
                cluster_span,
                ..
            } => Some((
                ArrivalPattern::BartlettLewis {
                    cluster_size: *cluster_size,
                    cluster_span: *cluster_span,
                },
                Some(*rate),
                None,
            )),
            Self::Cox {
                rate,
                intensity_shape,
                intensity_interval,
                ..
            } => Some((
                ArrivalPattern::Cox {
                    intensity_shape: *intensity_shape,
                    intensity_interval: *intensity_interval,
                },
                Some(*rate),
                None,
            )),
            Self::Gamma {
                rate, smoothness, ..
            } => Some((ArrivalPattern::Gamma, Some(*rate), *smoothness)),
            Self::Constant { rate, .. } => Some((ArrivalPattern::Constant, Some(*rate), None)),
            Self::UserCentric { .. }
            | Self::FixedSchedule { .. }
            | Self::AgenticReplay { .. }
            | Self::SourcePaced { .. } => None,
        }
    }

    /// Validate this phase's adaptive bounds against its effective concurrency.
    ///
    /// Mirrors `crate::config::validate::validate_adaptive_scale_bounds` at the
    /// lowered phase, so a load overlay that changes concurrency is refused
    /// where re-preparing the document with that value authored would refuse
    /// it, rather than failing later at `start`. This holds for a document that
    /// authors `control.max`; a maximum that preparation inferred is already
    /// baked into the lowered spec and is not re-derived for the new
    /// concurrency.
    pub fn validate_adaptive_bounds(&self) -> Result<(), String> {
        let Some(adaptive) = &self.common().adaptive_scale else {
            return Ok(());
        };
        let variable = match adaptive.control_variable {
            AdaptiveControlVariableSpec::Concurrency => "concurrency",
            AdaptiveControlVariableSpec::PrefillConcurrency => "prefill_concurrency",
            AdaptiveControlVariableSpec::RequestRate => "request_rate",
            AdaptiveControlVariableSpec::Users => "users",
        };
        crate::config::validate::validate_adaptive_bound(
            variable,
            adaptive.minimum_as_f64()?,
            adaptive.maximum_as_f64()?,
            self.concurrency()
                .map(|target| u32::try_from(target).unwrap_or(u32::MAX)),
        )
    }

    /// Target authored rate for request-rate and user-centric workloads.
    pub fn rate(&self) -> Option<f64> {
        match self {
            Self::Poisson { rate, .. }
            | Self::NeymanScott { rate, .. }
            | Self::BartlettLewis { rate, .. }
            | Self::Cox { rate, .. }
            | Self::Gamma { rate, .. }
            | Self::Constant { rate, .. }
            | Self::UserCentric { rate, .. } => Some(*rate),
            Self::Concurrency { .. }
            | Self::FixedSchedule { .. }
            | Self::AgenticReplay { .. }
            | Self::SourcePaced { .. } => None,
        }
    }
}

impl PhaseSpec {
    /// Enforce the semantic bounds that are not expressible in the serde image.
    fn validate(&self) -> Result<(), String> {
        if let Some(adaptive) = &self.common().adaptive_scale {
            // With arbitrary_precision, integer forms can exceed exact f64
            // conversion. Without it, Number::as_f64 is finite by construction;
            // retain one defensive gate for either representation.
            adaptive.validate_numeric_forms()?;
        }
        use crate::config::model::phase::{
            validate_bartlett_lewis_parameters, validate_cox_parameters,
            validate_neyman_scott_parameters,
        };
        match self {
            Self::NeymanScott {
                rate,
                cluster_size,
                cluster_span,
                ..
            } => validate_neyman_scott_parameters(*rate, *cluster_size, *cluster_span),
            Self::BartlettLewis {
                rate,
                cluster_size,
                cluster_span,
                ..
            } => validate_bartlett_lewis_parameters(*rate, *cluster_size, *cluster_span),
            Self::Cox {
                rate,
                intensity_shape,
                intensity_interval,
                ..
            } => validate_cox_parameters(*rate, *intensity_shape, *intensity_interval),
            _ => Ok(()),
        }?;
        if let Self::AgenticReplay {
            start_min_ratio,
            start_max_ratio,
            concurrency,
            ..
        } = self
        {
            crate::protocol::validate_trajectory_start_window(
                ("start_min_ratio", Some(*start_min_ratio)),
                ("start_max_ratio", Some(*start_max_ratio)),
            )?;
            if *concurrency == 0 {
                return Err("agentic_replay concurrency must be at least 1".to_owned());
            }
        }
        if let Self::SourcePaced {
            concurrency: Some(0),
            ..
        } = self
        {
            return Err("source_paced concurrency must be at least 1".to_owned());
        }
        Ok(())
    }
}

impl<'de> serde::Deserialize<'de> for PhaseSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let spec = PhaseSpecDef::deserialize(deserializer)?;
        spec.validate().map_err(D::Error::custom)?;
        Ok(spec)
    }
}

impl Serialize for PhaseSpec {
    /// Encode the typed scheduler contract through the same semantic gate as
    /// decoding, so a directly constructed invalid spec cannot bypass it.
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.validate().map_err(serde::ser::Error::custom)?;
        PhaseSpecDef::serialize(self, serializer)
    }
}

impl From<crate::config::model::phase::PhaseRole> for PhaseRoleSpec {
    fn from(role: crate::config::model::phase::PhaseRole) -> Self {
        match role {
            crate::config::model::phase::PhaseRole::Warmup => Self::Warmup,
            crate::config::model::phase::PhaseRole::Profiling => Self::Profiling,
        }
    }
}

impl From<&crate::config::model::phase::Cancellation> for CancellationSpec {
    fn from(value: &crate::config::model::phase::Cancellation) -> Self {
        let crate::config::model::phase::Cancellation { rate, delay } = value;
        Self {
            rate: *rate,
            delay: *delay,
        }
    }
}

impl From<&crate::config::model::rate_series::RateSeries> for RateSeriesSpec {
    fn from(value: &crate::config::model::rate_series::RateSeries) -> Self {
        let crate::config::model::rate_series::RateSeries { points } = value;
        Self {
            points: points
                .iter()
                .map(|point| {
                    let crate::config::model::rate_series::RateSeriesPoint { time_s, qps } = point;
                    RateSeriesPointSpec {
                        time_s: *time_s,
                        qps: *qps,
                    }
                })
                .collect(),
        }
    }
}

/// Decode one authored token through the protocol enum's own serde definition.
///
/// The protocol type owns its wire names, so a renamed variant or a new alias
/// is accepted here without a second hand-kept string table; an unknown token
/// fails with serde's own expected-variant list.
fn wire_token<T>(field: &str, token: &str) -> Result<T, String>
where
    T: serde::de::DeserializeOwned,
{
    T::deserialize(serde::de::value::StrDeserializer::<serde::de::value::Error>::new(token))
        .map_err(|error| format!("{field}: {error}"))
}

impl TryFrom<&crate::config::model::phase::Ramp> for RampSpec {
    type Error = String;

    fn try_from(value: &crate::config::model::phase::Ramp) -> Result<Self, String> {
        let crate::config::model::phase::Ramp { duration, strategy } = value;
        let strategy = wire_token("ramp strategy", &strategy.to_ascii_lowercase())?;
        Ok(Self {
            duration: *duration,
            strategy,
        })
    }
}

impl TryFrom<&crate::config::model::phase::AdaptiveScale> for AdaptiveScaleSpec {
    type Error = String;

    fn try_from(value: &crate::config::model::phase::AdaptiveScale) -> Result<Self, String> {
        let crate::config::model::phase::AdaptiveScale {
            control_variable,
            minimum,
            maximum,
            assessment_period_seconds,
            sustain_duration_seconds,
            min_completed_requests,
            strategy_type,
            step_policy,
            base_step,
            max_step_multiplier,
            step_percent,
            sla_filters,
        } = value;
        let control_variable = wire_token("control_variable", control_variable)?;
        let strategy_type = wire_token("strategy_type", strategy_type)?;
        let step_policy = wire_token("step_policy", step_policy)?;
        let minimum = minimum.clone();
        let maximum = maximum.clone();
        let min_completed_requests = usize::try_from(*min_completed_requests).map_err(|_| {
            format!("min_completed_requests {min_completed_requests} does not fit usize")
        })?;
        let base_step = usize::try_from(*base_step)
            .map_err(|_| format!("base_step {base_step} does not fit usize"))?;
        let max_step_multiplier = usize::try_from(*max_step_multiplier)
            .map_err(|_| format!("max_step_multiplier {max_step_multiplier} does not fit usize"))?;
        let spec = Self {
            control_variable,
            minimum,
            maximum,
            assessment_period_seconds: *assessment_period_seconds,
            sustain_duration_seconds: *sustain_duration_seconds,
            min_completed_requests,
            strategy_type,
            step_policy,
            base_step,
            max_step_multiplier,
            step_percent: *step_percent,
            sla_filters: sla_filters
                .iter()
                .map(|filter| {
                    let crate::config::model::phase::SlaFilter {
                        metric_tag,
                        stat,
                        op,
                        threshold,
                    } = filter;
                    AdaptiveSlaFilterSpec {
                        metric_tag: metric_tag.clone(),
                        stat: stat.clone(),
                        op: op.clone(),
                        threshold: *threshold,
                    }
                })
                .collect(),
        };
        spec.validate_numeric_forms()?;
        Ok(spec)
    }
}

/// Preserve an authored fixed-schedule offset only when its integer value is
/// exactly representable as f64; never round it into a different schedule.
fn exact_fixed_schedule_offset(phase_name: &str, value: i64, field: &str) -> Result<f64, String> {
    let projected = value as f64;
    // The positive exclusive boundary rounds to 2^63, whose float-to-int cast
    // saturates back to i64::MAX and would otherwise fake a round trip.
    if value != i64::MAX && projected as i64 == value {
        Ok(projected)
    } else {
        Err(format!(
            "phase {phase_name:?}: {field} {value} is not exactly representable as f64"
        ))
    }
}

impl TryFrom<&crate::config::model::phase::Phase> for PhaseSpec {
    type Error = String;

    /// Project one authored config phase onto the strict scheduler contract.
    ///
    /// This is the only config→protocol phase bridge: the whole carrier and
    /// both components are destructured exhaustively (no `..`), so a flattened
    /// component, common field, or variant added to either definition fails to
    /// compile here instead of being dropped silently. `timing_mode` is
    /// deliberately dropped — execution-mode selection reads it from the
    /// authored phases in `BenchmarkRun`, not from `PhaseSpec`.
    fn try_from(phase: &crate::config::model::phase::Phase) -> Result<Self, String> {
        use crate::config::model::phase::{Phase, PhaseCommon, PhaseKind};

        let Phase {
            common: phase_common,
            kind: phase_kind,
        } = phase;
        let PhaseCommon {
            name,
            kind: role,
            exclude_from_results,
            seamless,
            requests,
            sessions,
            duration,
            prefill_concurrency,
            grace_period,
            concurrency_ramp,
            prefill_ramp,
            rate_ramp,
            cancellation,
            agentic_cache_warmup_duration,
            warmup_requests_per_lane,
            agentic_warmup_grace_period,
            failed_request_threshold,
            timing_mode: _,
            adaptive_scale,
            rate_series,
        } = phase_common;
        let as_usize = |value: u32| {
            usize::try_from(value)
                .map_err(|_| format!("phase {name:?}: concurrency {value} does not fit usize"))
        };
        let common = PhaseCommonSpec {
            name: name.clone(),
            kind: role.map(PhaseRoleSpec::from),
            exclude_from_results: *exclude_from_results,
            requests: *requests,
            sessions: *sessions,
            sessions_from_dataset: false,
            duration: *duration,
            prefill_concurrency: prefill_concurrency
                .map(|value| {
                    usize::try_from(value).map_err(|_| {
                        format!("phase {name:?}: prefill_concurrency {value} does not fit usize")
                    })
                })
                .transpose()?,
            grace_period: *grace_period,
            seamless: *seamless,
            concurrency_ramp: concurrency_ramp
                .as_ref()
                .map(RampSpec::try_from)
                .transpose()
                .map_err(|error| format!("phase {name:?}: concurrency_ramp: {error}"))?,
            prefill_ramp: prefill_ramp
                .as_ref()
                .map(RampSpec::try_from)
                .transpose()
                .map_err(|error| format!("phase {name:?}: prefill_ramp: {error}"))?,
            rate_ramp: rate_ramp
                .as_ref()
                .map(RampSpec::try_from)
                .transpose()
                .map_err(|error| format!("phase {name:?}: rate_ramp: {error}"))?,
            cancellation: cancellation.as_ref().map(CancellationSpec::from),
            adaptive_scale: adaptive_scale
                .as_ref()
                .map(AdaptiveScaleSpec::try_from)
                .transpose()
                .map_err(|error| format!("phase {name:?}: adaptive_scale: {error}"))?,
            agentic_cache_warmup_duration: *agentic_cache_warmup_duration,
            warmup_requests_per_lane: *warmup_requests_per_lane,
            agentic_warmup_grace_period: *agentic_warmup_grace_period,
            failed_request_threshold: *failed_request_threshold,
            rate_series: rate_series.as_ref().map(RateSeriesSpec::from),
        };
        Ok(match phase_kind {
            PhaseKind::Concurrency { concurrency: limit } => Self::Concurrency {
                common,
                concurrency: as_usize(*limit)?,
            },
            PhaseKind::Poisson {
                rate,
                concurrency: limit,
            } => Self::Poisson {
                common,
                rate: *rate,
                concurrency: limit.map(as_usize).transpose()?,
            },
            PhaseKind::Gamma {
                rate,
                concurrency: limit,
                smoothness,
            } => Self::Gamma {
                common,
                rate: *rate,
                smoothness: *smoothness,
                concurrency: limit.map(as_usize).transpose()?,
            },
            PhaseKind::NeymanScott {
                rate,
                concurrency: limit,
                cluster_size,
                cluster_span,
            } => Self::NeymanScott {
                common,
                rate: *rate,
                concurrency: limit.map(as_usize).transpose()?,
                cluster_size: *cluster_size,
                cluster_span: *cluster_span,
            },
            PhaseKind::BartlettLewis {
                rate,
                concurrency: limit,
                cluster_size,
                cluster_span,
            } => Self::BartlettLewis {
                common,
                rate: *rate,
                concurrency: limit.map(as_usize).transpose()?,
                cluster_size: *cluster_size,
                cluster_span: *cluster_span,
            },
            PhaseKind::Cox {
                rate,
                concurrency: limit,
                intensity_shape,
                intensity_interval,
            } => Self::Cox {
                common,
                rate: *rate,
                concurrency: limit.map(as_usize).transpose()?,
                intensity_shape: *intensity_shape,
                intensity_interval: *intensity_interval,
            },
            PhaseKind::Constant {
                rate,
                concurrency: limit,
            } => Self::Constant {
                common,
                rate: *rate,
                concurrency: limit.map(as_usize).transpose()?,
            },
            PhaseKind::UserCentric {
                rate,
                users,
                concurrency: limit,
            } => Self::UserCentric {
                common,
                rate: *rate,
                users: usize::try_from(*users)
                    .map_err(|_| format!("phase {name:?}: users {users} does not fit usize"))?,
                concurrency: limit.map(as_usize).transpose()?,
            },
            PhaseKind::FixedSchedule {
                auto_offset,
                start_offset,
                end_offset,
                concurrency: limit,
            } => Self::FixedSchedule {
                common,
                auto_offset: *auto_offset,
                start_offset: start_offset
                    .map(|value| exact_fixed_schedule_offset(name, value, "start_offset"))
                    .transpose()?,
                end_offset: end_offset
                    .map(|value| exact_fixed_schedule_offset(name, value, "end_offset"))
                    .transpose()?,
                concurrency: limit.map(as_usize).transpose()?,
            },
            PhaseKind::SourcePaced { concurrency: limit } => Self::SourcePaced {
                common,
                concurrency: limit.map(as_usize).transpose()?,
            },
        })
    }
}

#[cfg(test)]
mod phase_conversion_tests {
    use super::*;
    use crate::config::model::phase::Phase;

    fn config_phase(value: serde_json::Value) -> Phase {
        serde_json::from_value(value).expect("config phase decodes")
    }

    #[test]
    fn clustered_config_producer_and_phase_consumer_preserve_parameters() {
        for (kind, shape, expected) in [
            (
                "neyman_scott",
                serde_json::json!({"cluster_size": 2.5, "cluster_span": 0.75}),
                ArrivalPattern::NeymanScott {
                    cluster_size: 2.5,
                    cluster_span: 0.75,
                },
            ),
            (
                "bartlett_lewis",
                serde_json::json!({"cluster_size": 3.5, "cluster_span": 0.25}),
                ArrivalPattern::BartlettLewis {
                    cluster_size: 3.5,
                    cluster_span: 0.25,
                },
            ),
            (
                "cox",
                serde_json::json!({"intensity_shape": 0.5, "intensity_interval": 0.125}),
                ArrivalPattern::Cox {
                    intensity_shape: 0.5,
                    intensity_interval: 0.125,
                },
            ),
        ] {
            let mut value = serde_json::json!({"type": kind, "name": "profiling", "rate": 20.0, "concurrency": 3,
                "requests": 12, "exclude_from_results": false, "seamless": false});
            value
                .as_object_mut()
                .unwrap()
                .extend(shape.as_object().unwrap().clone());
            let phase = config_phase(value);
            let spec = PhaseSpec::try_from(&phase).unwrap();
            assert_eq!(spec.request_arrival(), Some((expected, Some(20.0), None)));
            assert_eq!(spec.concurrency(), Some(3));
            assert_eq!(spec.rate(), Some(20.0));
            let encoded = serde_json::to_value(&spec).unwrap();
            let decoded: PhaseSpec = serde_json::from_value(encoded.clone()).unwrap();
            assert_eq!(decoded.request_arrival(), spec.request_arrival());
            assert_eq!(decoded.common().requests, Some(12));
            let mut bad = encoded;
            bad[if kind == "cox" {
                "intensity_shape"
            } else {
                "cluster_size"
            }] = serde_json::json!(0.0);
            assert!(serde_json::from_value::<PhaseSpec>(bad).is_err());
        }
    }

    #[test]
    fn clustered_phase_serialization_uses_the_shared_semantic_gate() {
        for kind in ["neyman_scott", "bartlett_lewis", "cox"] {
            let mut spec: PhaseSpec = serde_json::from_value(serde_json::json!({
                "type": kind, "name": "profiling", "rate": 20.0,
                "exclude_from_results": false, "requests": 4,
            }))
            .unwrap();
            assert!(serde_json::to_value(&spec).is_ok());
            match &mut spec {
                PhaseSpec::NeymanScott { cluster_size, .. }
                | PhaseSpec::BartlettLewis { cluster_size, .. } => *cluster_size = 0.0,
                PhaseSpec::Cox {
                    intensity_shape, ..
                } => *intensity_shape = 0.0,
                _ => panic!("test constructs only clustered phases"),
            }
            assert!(
                serde_json::to_value(&spec).is_err(),
                "{kind} must not bypass shared validation"
            );
        }
    }

    #[test]
    fn clustered_phase_consumer_materializes_defaults_and_rejects_foreign_fields() {
        for kind in ["neyman_scott", "bartlett_lewis", "cox"] {
            let value = serde_json::json!({"type": kind, "name": "profiling", "rate": 20.0,
                "exclude_from_results": false, "requests": 4});
            let spec: PhaseSpec = serde_json::from_value(value.clone()).unwrap();
            let encoded = serde_json::to_value(spec).unwrap();
            if kind == "cox" {
                assert_eq!(encoded["intensity_shape"], 1.0);
                assert_eq!(encoded["intensity_interval"], 1.0);
            } else {
                assert_eq!(encoded["cluster_size"], 10.0);
                assert_eq!(encoded["cluster_span"], 1.0);
            }
            let mut bad = value;
            bad[if kind == "cox" {
                "cluster_size"
            } else {
                "intensity_shape"
            }] = serde_json::json!(2.0);
            assert!(serde_json::from_value::<PhaseSpec>(bad).is_err());
        }
    }

    fn expect_concurrency(spec: &PhaseSpec) {
        assert!(matches!(
            spec,
            PhaseSpec::Concurrency { concurrency: 7, .. }
        ));
    }

    fn expect_poisson(spec: &PhaseSpec) {
        assert!(matches!(
            spec,
            PhaseSpec::Poisson {
                rate,
                concurrency: Some(3),
                ..
            } if (*rate - 5.0).abs() < f64::EPSILON
        ));
    }

    fn expect_gamma(spec: &PhaseSpec) {
        assert!(matches!(
            spec,
            PhaseSpec::Gamma {
                rate,
                smoothness: Some(0.5),
                concurrency: None,
                ..
            } if (*rate - 2.5).abs() < f64::EPSILON
        ));
    }

    fn expect_constant(spec: &PhaseSpec) {
        assert!(matches!(
            spec,
            PhaseSpec::Constant {
                rate,
                concurrency: None,
                ..
            } if (*rate - 1.0).abs() < f64::EPSILON
        ));
    }

    fn expect_user_centric(spec: &PhaseSpec) {
        assert!(matches!(
            spec,
            PhaseSpec::UserCentric {
                users: 4,
                concurrency: Some(2),
                ..
            }
        ));
    }

    fn expect_fixed_schedule(spec: &PhaseSpec) {
        assert!(matches!(
            spec,
            PhaseSpec::FixedSchedule {
                auto_offset: false,
                start_offset: Some(10.0),
                end_offset: Some(20.0),
                concurrency: Some(1),
                ..
            }
        ));
    }

    fn expect_source_paced(spec: &PhaseSpec) {
        assert!(matches!(
            spec,
            PhaseSpec::SourcePaced {
                concurrency: Some(5),
                ..
            }
        ));
    }

    /// One authored config phase and the assertion for its protocol counterpart.
    type VariantCase = (serde_json::Value, fn(&PhaseSpec));

    /// Every authored variant reaches its protocol counterpart, and the
    /// scenario/validation-only `timing_mode` is dropped rather than carried
    /// into the strict `deny_unknown_fields` contract.
    #[test]
    fn config_phase_projects_every_variant_onto_the_protocol_contract() {
        let cases: [VariantCase; 7] = [
            (
                serde_json::json!({
                    "type": "concurrency", "name": "profiling",
                    "exclude_from_results": false, "seamless": false, "concurrency": 7,
                    "timing_mode": "agentic_replay",
                }),
                expect_concurrency,
            ),
            (
                serde_json::json!({
                    "type": "poisson", "name": "profiling",
                    "exclude_from_results": false, "seamless": false,
                    "rate": 5.0, "concurrency": 3,
                }),
                expect_poisson,
            ),
            (
                serde_json::json!({
                    "type": "gamma", "name": "profiling",
                    "exclude_from_results": false, "seamless": false,
                    "rate": 2.5, "smoothness": 0.5,
                }),
                expect_gamma,
            ),
            (
                serde_json::json!({
                    "type": "constant", "name": "profiling",
                    "exclude_from_results": false, "seamless": false, "rate": 1.0,
                }),
                expect_constant,
            ),
            (
                serde_json::json!({
                    "type": "user_centric", "name": "profiling",
                    "exclude_from_results": false, "seamless": false,
                    "rate": 3.0, "users": 4, "concurrency": 2,
                }),
                expect_user_centric,
            ),
            (
                serde_json::json!({
                    "type": "fixed_schedule", "name": "profiling",
                    "exclude_from_results": false, "seamless": false,
                    "auto_offset": false, "start_offset": 10, "end_offset": 20,
                    "concurrency": 1,
                }),
                expect_fixed_schedule,
            ),
            (
                serde_json::json!({
                    "type": "source_paced", "name": "profiling",
                    "exclude_from_results": false, "seamless": false,
                    "concurrency": 5,
                }),
                expect_source_paced,
            ),
        ];
        for (mut value, check) in cases {
            value["timing_mode"] = serde_json::json!("agentic_replay");
            let authored = config_phase(value);
            let spec = PhaseSpec::try_from(&authored).expect("config phase projects");
            check(&spec);
            assert_eq!(spec.common().name, "profiling");
            let encoded = serde_json::to_value(&spec).expect("typed spec encodes");
            assert!(
                encoded.get("timing_mode").is_none(),
                "timing_mode must not reach the protocol contract: {encoded}"
            );
            if matches!(spec, PhaseSpec::FixedSchedule { .. }) {
                assert_eq!(encoded["start_offset"], serde_json::json!(10));
                assert_eq!(encoded["end_offset"], serde_json::json!(20));
                let text = serde_json::to_string(&encoded).expect("encode fixed schedule");
                assert!(text.contains(r#""start_offset":10,"#), "{text}");
                assert!(text.contains(r#""end_offset":20,"#), "{text}");
            }
        }
    }

    /// The projection carries ramps, cancellation, adaptive policy, and a rate
    /// series, and the encoded spec decodes back through the validating gate.
    #[test]
    fn config_phase_projection_round_trips_through_the_strict_decode() {
        let authored = config_phase(serde_json::json!({
            "type": "concurrency", "name": "profiling", "kind": "profiling",
            "exclude_from_results": false, "seamless": true,
            "concurrency": 8, "requests": 100, "sessions": 4,
            "duration": 60.0, "prefill_concurrency": 2, "grace_period": 3.5,
            "concurrency_ramp": {"duration": 5.0, "strategy": "linear"},
            "prefill_ramp": {"duration": 2.0, "strategy": "exponential"},
            "rate_ramp": {"duration": 3.0, "strategy": "poisson"},
            "cancellation": {"rate": 0.25, "delay": 1.5},
            "agentic_cache_warmup_duration": 12.0,
            "warmup_requests_per_lane": 3,
            "agentic_warmup_grace_period": 4.0,
            "failed_request_threshold": 0.1,
            "rate_series": {"points": [
                {"time_s": 0.0, "qps": 1.0},
                {"time_s": 10.0, "qps": 5.0},
            ]},
            "adaptive_scale": {
                "control_variable": "concurrency", "minimum": 1, "maximum": 8,
                "assessment_period_seconds": 1.0, "sustain_duration_seconds": 2.0,
                "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 2,
                "step_percent": 0.0,
                "sla_filters": [
                    {"metric_tag": "request_latency", "stat": "p95", "op": "le", "threshold": 100.0}
                ]
            },
        }));
        let spec = PhaseSpec::try_from(&authored).expect("config phase projects");
        let common = spec.common();
        assert!(common.seamless);
        assert_eq!(common.kind, Some(PhaseRoleSpec::Profiling));
        assert_eq!(common.requests, Some(100));
        assert_eq!(common.sessions.and_then(|value| value.count()), Some(4));
        assert_eq!(common.duration, Some(60.0));
        assert_eq!(common.prefill_concurrency, Some(2));
        assert_eq!(common.grace_period, Some(3.5));
        assert_eq!(
            common.concurrency_ramp.as_ref().map(|ramp| ramp.duration),
            Some(5.0)
        );
        assert_eq!(
            common.prefill_ramp.as_ref().map(|ramp| ramp.strategy),
            Some(RampStrategySpec::Exponential)
        );
        assert_eq!(
            common.rate_ramp.as_ref().map(|ramp| ramp.strategy),
            Some(RampStrategySpec::Poisson)
        );
        assert_eq!(
            common.cancellation.as_ref().map(|value| value.delay),
            Some(1.5)
        );
        assert_eq!(common.agentic_cache_warmup_duration, Some(12.0));
        assert_eq!(common.warmup_requests_per_lane, Some(3));
        assert_eq!(common.agentic_warmup_grace_period, Some(4.0));
        assert_eq!(common.failed_request_threshold, Some(0.1));
        assert_eq!(
            common
                .rate_series
                .as_ref()
                .map(|series| series.points.len()),
            Some(2)
        );
        let adaptive = common.adaptive_scale.as_ref().expect("adaptive policy");
        assert!(matches!(
            adaptive.control_variable,
            AdaptiveControlVariableSpec::Concurrency
        ));
        assert_eq!(adaptive.minimum_as_f64().expect("minimum"), 1.0);
        assert_eq!(adaptive.maximum_as_f64().expect("maximum"), 8.0);
        assert_eq!(adaptive.sla_filters.len(), 1);

        let encoded = serde_json::to_value(&spec).expect("typed spec encodes");
        assert_eq!(encoded["adaptive_scale"]["minimum"], serde_json::json!(1));
        assert_eq!(encoded["adaptive_scale"]["maximum"], serde_json::json!(8));
        let text = serde_json::to_string(&encoded).expect("encode adaptive bounds");
        assert!(text.contains(r#""minimum":1,"#), "{text}");
        assert!(text.contains(r#""maximum":8,"#), "{text}");
        let decoded: PhaseSpec =
            serde_json::from_value(encoded.clone()).expect("encoded spec decodes");
        assert_eq!(decoded.common().name, "profiling");
        assert_eq!(decoded.common().requests, Some(100));
        assert_eq!(
            decoded
                .common()
                .rate_series
                .as_ref()
                .map(|series| series.points.len()),
            Some(2)
        );
        assert_eq!(encoded["kind"], serde_json::json!("profiling"));
    }

    #[test]
    fn adaptive_bounds_preserve_fractional_numeric_form() {
        let authored = config_phase(serde_json::json!({
            "type": "concurrency", "name": "profiling",
            "exclude_from_results": false, "seamless": false, "concurrency": 1,
            "adaptive_scale": {
                "control_variable": "concurrency", "minimum": 1.5, "maximum": 8.5,
                "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
                "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 2,
                "step_percent": 0.0, "sla_filters": []
            },
        }));
        let spec = PhaseSpec::try_from(&authored).expect("fractional bounds project");
        let adaptive = spec.common().adaptive_scale.as_ref().expect("adaptive");
        assert_eq!(adaptive.minimum_as_f64().expect("minimum"), 1.5);
        assert_eq!(adaptive.maximum_as_f64().expect("maximum"), 8.5);
        let encoded = serde_json::to_value(&spec).expect("fractional bounds encode");
        assert_eq!(encoded["adaptive_scale"]["minimum"], serde_json::json!(1.5));
        assert_eq!(encoded["adaptive_scale"]["maximum"], serde_json::json!(8.5));
    }

    /// The projection accepts every wire token the protocol enums define, so
    /// the accepted names cannot drift from the strict decode.
    #[test]
    fn config_phase_projection_accepts_every_protocol_wire_token() {
        for (authored_strategy, wire_strategy) in [
            ("linear", "linear"),
            ("Linear", "linear"),
            ("EXPONENTIAL", "exponential"),
            ("Poisson", "poisson"),
        ] {
            let authored = config_phase(serde_json::json!({
                "type": "concurrency", "name": "profiling",
                "exclude_from_results": false, "seamless": false, "concurrency": 1,
                "concurrency_ramp": {"duration": 1.0, "strategy": authored_strategy},
            }));
            let projected = PhaseSpec::try_from(&authored).expect("ramp strategy projects");
            let encoded = serde_json::to_value(projected).expect("typed spec encodes");
            assert_eq!(
                encoded["concurrency_ramp"]["strategy"],
                serde_json::json!(wire_strategy)
            );
        }
        for variable in [
            "concurrency",
            "prefill_concurrency",
            "request_rate",
            "users",
        ] {
            for policy in ["sla_margin", "fixed_percent_step"] {
                let authored = config_phase(serde_json::json!({
                    "type": "concurrency", "name": "profiling",
                    "exclude_from_results": false, "seamless": false, "concurrency": 1,
                    "adaptive_scale": {
                        "control_variable": variable, "minimum": 1, "maximum": 2,
                        "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
                        "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                        "step_policy": policy, "base_step": 1, "max_step_multiplier": 1,
                        "step_percent": 0.0, "sla_filters": []
                    },
                }));
                let projected = PhaseSpec::try_from(&authored).expect("adaptive token projects");
                let encoded = serde_json::to_value(projected).expect("typed spec encodes");
                assert_eq!(
                    encoded["adaptive_scale"]["control_variable"],
                    serde_json::json!(variable)
                );
                assert_eq!(
                    encoded["adaptive_scale"]["step_policy"],
                    serde_json::json!(policy)
                );
            }
        }
    }

    /// Values the strict contract cannot represent fail at the projection with
    /// a named field instead of surfacing later as a decode error.
    #[test]
    fn config_phase_projection_refuses_unrepresentable_values() {
        let bad_ramp = config_phase(serde_json::json!({
            "type": "concurrency", "name": "profiling",
            "exclude_from_results": false, "seamless": false, "concurrency": 1,
            "rate_ramp": {"duration": 1.0, "strategy": "sigmoid"},
        }));
        let error = PhaseSpec::try_from(&bad_ramp)
            .map(|_| ())
            .expect_err("unknown ramp strategy");
        assert!(error.contains("rate_ramp"), "{error}");
        assert!(error.contains("sigmoid"), "{error}");
        assert!(error.contains("expected one of"), "{error}");

        let bad_adaptive = config_phase(serde_json::json!({
            "type": "concurrency", "name": "profiling",
            "exclude_from_results": false, "seamless": false, "concurrency": 1,
            "adaptive_scale": {
                "control_variable": "throughput", "minimum": 1, "maximum": 2,
                "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
                "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 1,
                "step_percent": 0.0, "sla_filters": []
            },
        }));
        let error = PhaseSpec::try_from(&bad_adaptive)
            .map(|_| ())
            .expect_err("unknown control variable");
        assert!(error.contains("control_variable"), "{error}");

        let negative_step = config_phase(serde_json::json!({
            "type": "concurrency", "name": "profiling",
            "exclude_from_results": false, "seamless": false, "concurrency": 1,
            "adaptive_scale": {
                "control_variable": "concurrency", "minimum": 1, "maximum": 2,
                "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
                "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin", "base_step": -1, "max_step_multiplier": 1,
                "step_percent": 0.0, "sla_filters": []
            },
        }));
        let error = PhaseSpec::try_from(&negative_step)
            .map(|_| ())
            .expect_err("negative base step");
        assert!(error.contains("base_step"), "{error}");

        let excessive_offset = config_phase(serde_json::json!({
            "type": "fixed_schedule", "name": "profiling",
            "exclude_from_results": false, "seamless": false,
            "auto_offset": false, "start_offset": i64::MAX,
        }));
        let error = PhaseSpec::try_from(&excessive_offset)
            .map(|_| ())
            .expect_err("an offset that cannot round-trip through f64 must be refused");
        assert!(error.contains("start_offset"), "{error}");
        assert!(error.contains("profiling"), "{error}");
        assert!(error.contains("exactly representable"), "{error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distributed artifact spec decodes the selected profile artifact
    /// contract, keeps absence native-default, and rejects explicit null and
    /// unknown spellings (optional-but-non-null).
    #[test]
    fn artifact_spec_decodes_the_optional_non_null_profile_contract() {
        let absent: ArtifactSpec = serde_json::from_str("{}").expect("absent contract decodes");
        assert_eq!(absent.profile_contract, None);
        let selected: ArtifactSpec =
            serde_json::from_str(r#"{"profile_contract":"agentx-1.0.12"}"#).expect("selected");
        assert_eq!(
            selected.profile_contract,
            Some(ProfileArtifactContract::AgentX1_0_12)
        );
        for bad in [
            r#"{"profile_contract":null}"#,
            r#"{"profile_contract":"bogus"}"#,
        ] {
            assert!(
                serde_json::from_str::<ArtifactSpec>(bad).is_err(),
                "{bad} must be rejected"
            );
        }
    }

    /// `PhaseSpec::AgenticReplay`'s bounds are `serde(default)` on the bare
    /// `--execute` wire and feed `timestamped_t_star_ms` directly, so an
    /// out-of-range bound must be refused at decode rather than sampling a
    /// `t*` past the end of the trace.
    #[test]
    fn agentic_replay_refuses_an_out_of_range_trajectory_bound() {
        let error = serde_json::from_value::<super::PhaseSpec>(serde_json::json!({
            "type": "agentic_replay",
            "name": "profiling",
            "exclude_from_results": false,
            "start_min_ratio": 5.0,
            "concurrency": 4,
        }))
        .err()
        .expect("5.0 must be refused");
        assert!(error.to_string().contains("start_min_ratio"), "{error}");
    }

    /// Agentic replay carries its live session-tree lane count on the wire;
    /// it is required and positive, and never becomes an issuer session cap.
    #[test]
    fn agentic_replay_carries_a_required_positive_lane_concurrency() {
        let decode = |value: serde_json::Value| serde_json::from_value::<super::PhaseSpec>(value);
        let phase = decode(serde_json::json!({
            "type": "agentic_replay",
            "name": "profiling",
            "exclude_from_results": false,
            "concurrency": 4,
        }))
        .unwrap();
        assert!(matches!(
            phase,
            super::PhaseSpec::AgenticReplay { concurrency: 4, .. }
        ));
        assert_eq!(phase.concurrency(), None);
        let missing = decode(serde_json::json!({
            "type": "agentic_replay",
            "name": "profiling",
            "exclude_from_results": false,
        }))
        .err()
        .expect("missing concurrency must be refused");
        assert!(missing.to_string().contains("concurrency"), "{missing}");
        let zero = decode(serde_json::json!({
            "type": "agentic_replay",
            "name": "profiling",
            "exclude_from_results": false,
            "concurrency": 0,
        }))
        .err()
        .expect("zero concurrency must be refused");
        assert!(zero.to_string().contains("at least 1"), "{zero}");
    }

    #[test]
    fn phase_common_carries_agentic_cache_warmup_duration() {
        let phase: PhaseSpec = serde_json::from_str(
            r#"{
                "type": "concurrency",
                "name": "warmup",
                "exclude_from_results": true,
                "concurrency": 1,
                "agentic_cache_warmup_duration": 12.5
            }"#,
        )
        .unwrap();
        assert_eq!(phase.common().agentic_cache_warmup_duration, Some(12.5));
    }

    #[test]
    fn phase_common_cache_warmup_defaults_to_absent() {
        let phase: PhaseSpec = serde_json::from_str(
            r#"{
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "concurrency": 1
            }"#,
        )
        .unwrap();
        assert_eq!(phase.common().agentic_cache_warmup_duration, None);
    }

    #[test]
    fn phase_common_decodes_full_pass_sessions_without_runtime_provenance() {
        let phase: PhaseSpec = serde_json::from_str(
            r#"{
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "concurrency": 1,
                "sessions": "all"
            }"#,
        )
        .unwrap();
        assert_eq!(
            phase.common().sessions,
            Some(crate::config::model::phase::PhaseSessions::All)
        );
        assert!(!phase.common().sessions_from_dataset);
        let runtime_field = serde_json::from_str::<PhaseSpec>(
            r#"{
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "concurrency": 1,
                "sessions": 1,
                "sessions_from_dataset": true
            }"#,
        );
        assert!(
            runtime_field.is_err(),
            "runtime-only provenance must not be accepted from phase JSON"
        );
    }

    #[test]
    fn phase_common_rejects_unknown_fields() {
        let result = serde_json::from_str::<PhaseSpec>(
            r#"{
                "type": "concurrency",
                "name": "warmup",
                "exclude_from_results": true,
                "concurrency": 1,
                "unknown_phase_field": true
            }"#,
        );
        let Err(error) = result else {
            panic!("phase accepted an unknown field")
        };
        assert!(error.to_string().contains("unknown field"));
    }
}
