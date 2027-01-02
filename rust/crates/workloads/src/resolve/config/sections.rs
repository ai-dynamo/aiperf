// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config v2 per-section option types: the `benchmark.*` document fragments
//! and their capture wrappers.
//!
//! The normalization path ([`crate::resolve::config::normalize`]) consumes the section captures
//! and their stage-two decoders directly.

use crate::resolve::options::canonical_options::dataset::CanonicalDatasetYaml;
use crate::resolve::options::canonical_options::phase::CanonicalPhaseYaml;
use crate::resolve::options::config::shapes::{OneOrMany, default_true};

use aiperf_macros::ConfigDecodeKeys;
use anyhow::{Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

use aiperf_core::config::model::config::Accuracy;
use aiperf_core::config::model::dataset_stream::ShadowReplay;
use aiperf_core::config::model::runtime::Runtime;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use std::collections::BTreeMap;

use crate::resolve::options::canonical_options::accuracy::CanonicalAccuracyYaml;
use crate::resolve::options::canonical_options::artifacts::CanonicalArtifactsYaml;
use crate::resolve::options::canonical_options::benchmark::CanonicalBenchmarkYaml;
use crate::resolve::options::canonical_options::endpoint::CanonicalEndpointYaml;
use crate::resolve::options::canonical_options::metrics::CanonicalMetricsYaml;
use crate::resolve::options::canonical_options::mlflow::CanonicalMlflowYaml;
use crate::resolve::options::canonical_options::otel::CanonicalOtelYaml;
use crate::resolve::options::canonical_options::runtime::CanonicalRuntimeYaml;
use crate::resolve::options::canonical_options::server_metrics::CanonicalServerMetricsYaml;
use crate::resolve::options::canonical_options::wandb::CanonicalWandbYaml;
use crate::resolve::options::canonical_plan::{AccuracyOverlay, CanonicalOverlay};
use crate::resolve::options::config::yaml_value::ConfigYamlValue;

/// Name a section's accepted canonical option spellings when the hand-owned
/// side of a two-stage decode rejects a direct child key.
///
/// The display hint, applied to every two-stage section rather than
/// only `benchmark`: serde's per-side `expected` list names only that side's
/// fields, so the canonical keys the same section accepts never appear in
/// the message. A section whose hand-owned side declares no fields at all
/// (`benchmark.wandb`, `benchmark.accuracy`) would otherwise render
/// "there are no fields" beside the accepted-key list, which states the
/// opposite of the truth;
/// [`crate::resolve::config::diagnostics::ConfigV2SectionDecodeError::with_accepted_keys_hint`]
/// drops that clause. The hint is display-only: it is never consulted by
/// [`crate::resolve::config::diagnostics::ConfigV2SectionDecodeError::diagnostic`], so the
/// kube redaction contract is unchanged.
pub(crate) fn with_canonical_spellings_hint(
    error: crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    section: &str,
    spellings: Vec<&'static str>,
) -> crate::resolve::config::diagnostics::ConfigV2SectionDecodeError {
    error.with_accepted_keys_hint(section, &spellings)
}

#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigBenchmark {
    // Two-stage decode: the capture wrapper absorbs the whole section so
    // document decode cannot fail inside it; the base construction splits
    // and decodes it (see `ConfigEndpointCapture`).
    pub endpoint: ConfigEndpointCapture,
    #[serde(default)]
    pub dataset: Option<CanonicalDatasetYaml>,
    #[serde(default)]
    pub datasets: Option<Vec<CanonicalDatasetYaml>>,
    #[serde(default, alias = "datasetStreams")]
    pub dataset_streams:
        Option<crate::resolve::options::canonical_options::dataset_stream::ConfigDatasetStreams>,
    #[serde(default, alias = "shadowReplay")]
    pub shadow_replay: Option<ShadowReplay>,
    #[serde(default)]
    pub phases: Option<OneOrMany<CanonicalPhaseYaml>>,
    #[serde(default)]
    pub profiling: Option<OneOrMany<CanonicalPhaseYaml>>,
    #[serde(default)]
    pub warmup: Option<OneOrMany<CanonicalPhaseYaml>>,
    // Two-stage decode target (capture wrapper): the section's canonical
    // option keys split into the generated fragment at the base construction
    // and decode under `benchmark.artifacts` (see `ConfigArtifactsCapture`),
    // exactly like `benchmark.endpoint` above.
    #[serde(default)]
    pub artifacts: Option<ConfigArtifactsCapture>,
    // Two-stage decode: the section arrives captured raw and splits into the
    // hand-owned tasks/enableCot surface plus the canonical option fragment
    // (see `ConfigAccuracyCapture`).
    #[serde(default)]
    pub accuracy: Option<ConfigAccuracyCapture>,
    /// The live-agent workload selector (`WorkloadKind::Agent`): the strict
    /// Config v2 `agent:` block, decoded through its typed authoring partial
    /// (the wire `Agent` carries no authoring defaults).
    #[serde(default)]
    pub agent: Option<crate::resolve::options::canonical_options::agent::ConfigAgent>,
    #[serde(default, alias = "agentxFast")]
    pub agentx_fast: Option<bool>,
    // Two-stage decode under the same capture type as the envelope placement
    // (see `ConfigRuntimeCapture`); the envelope-first merge happens after
    // decode.
    #[serde(default)]
    pub runtime: Option<ConfigRuntimeCapture>,
    #[serde(default, alias = "serverMetrics")]
    pub server_metrics: Option<ConfigServerMetricsCapture>,
    #[serde(default)]
    pub otel: Option<ConfigOtelCapture>,
    #[serde(default)]
    pub wandb: Option<ConfigWandbCapture>,
    #[serde(default)]
    pub mlflow: Option<ConfigMlflowCapture>,
    #[serde(default)]
    pub metrics: Option<CanonicalMetricsYaml>,
    // The benchmark owner's canonical option keys (`model`, `models`,
    // `metadata`, `replay_engine` / `replayEngine`, `unsafe_override` /
    // `unsafeOverride`, `scenario`, `trajectory_start_min_ratio` /
    // `trajectoryStartMinRatio`, `trajectory_start_max_ratio` /
    // `trajectoryStartMaxRatio`, `burst_phase_starts` /
    // `burstPhaseStarts`, `network_latency` / `networkLatency`,
    // `content_server` / `contentServer`, `tokenizer`, `transport`, and
    // `gpu_telemetry` / `gpuTelemetry`, and the `logging` section) are NOT fields here: they
    // arrive in the capture wrapper (see `ConfigBenchmarkCapture`)
    // and decode into the generated `CanonicalBenchmarkYaml` fragment in
    // stage two.
    #[serde(default)]
    pub slos: serde_json::Map<String, Value>,
}

/// Stage one of the two-stage `benchmark` decode: capture the raw section
/// map, then split the benchmark owner's canonical option keys (`model`,
/// `models`, the `metadata` section, `replay_engine`, `unsafe_override`,
/// `scenario`, the trajectory-start window bounds, `burst_phase_starts`,
/// `network_latency`, `content_server`, `tokenizer`, `transport`,
/// `gpu_telemetry`, `logging`, and their aliases) from the regular
/// `ConfigBenchmark` side in
/// [`ConfigBenchmarkCapture::decode`].
///
/// The `split_into` declaration keeps the option-surface parity gate's
/// decode-tree walk honest: the capture holds no closed keys of its own, so
/// the walk enumerates both split targets' accepted keys at `benchmark`
/// instead of treating the section as an opaque leaf.
#[derive(ConfigDecodeKeys)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigBenchmark, CanonicalBenchmarkYaml))]
pub struct ConfigBenchmarkCapture {
    pub captured: Vec<(String, ConfigYamlValue)>,
}

// Manually captured because a derived `#[serde(flatten)]` map buffers members
// through serde's `Content`, which cannot carry a wide-integer lexeme — the
// file dataset's exact-text `records` must survive this capture untouched.
impl<'de> Deserialize<'de> for ConfigBenchmarkCapture {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct CaptureVisitor;
        impl<'de> serde::de::Visitor<'de> for CaptureVisitor {
            type Value = ConfigBenchmarkCapture;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a benchmark section mapping")
            }
            fn visit_map<A>(
                self,
                mut map: A,
            ) -> std::result::Result<ConfigBenchmarkCapture, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut captured = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    let value = map.next_value::<ConfigYamlValue>()?;
                    captured.push((key, value));
                }
                Ok(ConfigBenchmarkCapture { captured })
            }
        }
        deserializer.deserialize_map(CaptureVisitor)
    }
}

impl ConfigBenchmarkCapture {
    /// Stage two of the benchmark decode: split the captured section map and
    /// decode both sides with leaf-precise, typed failures.
    ///
    /// The regular side decodes first, so a structural authoring error (an
    /// unknown key, a mistyped hand-owned field) takes precedence over a
    /// canonical option error — one deterministic order regardless of how
    /// many mistakes the section holds; within each side the captured map's
    /// sorted order picks the first error. Unknown-key rejection comes from
    /// the regular side's `deny_unknown_fields`; the fragment keeps its own
    /// generated `deny_unknown_fields` as defense in depth. Mirrors
    /// [`ConfigAccuracyCapture::decode`].
    pub fn decode(
        self,
    ) -> Result<
        (ConfigBenchmark, CanonicalBenchmarkYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = Vec::new();
        let mut fragment = Vec::new();
        for (key, value) in self.captured {
            if crate::resolve::options::canonical_options::benchmark::is_canonical_yaml_key(&key) {
                fragment.push((key, value));
            } else {
                regular.push((key, value));
            }
        }
        let regular = match crate::resolve::config::diagnostics::decode_config_v2_tree_section(
            "benchmark",
            &regular,
        ) {
            Ok(regular) => regular,
            Err(error) => {
                // The regular side's serde `expected` list names
                // only the hand-owned fields, so an unknown-key rejection
                // read as though `model`/`models`/`tokenizer` were not
                // accepted in this section. Attach the canonical option
                // spellings as a display-side hint; the kube diagnostic
                // path never renders it.
                return Err(with_canonical_spellings_hint(
                    error,
                    "benchmark",
                    crate::resolve::options::canonical_options::benchmark::canonical_yaml_spellings(
                    ),
                ));
            }
        };
        let fragment = crate::resolve::config::diagnostics::decode_config_v2_tree_section(
            "benchmark",
            &fragment,
        )?;
        Ok((regular, fragment))
    }
}

/// The regular side of the two-stage `benchmark.accuracy` decode. Every
/// accepted `benchmark.accuracy` key is a canonical option declared in
/// `crate::resolve::options::canonical_options::accuracy` (including the one-or-many `tasks`
/// spelling and the `enableCot` bool, whose surfaces migrated onto the
/// declaration axis), so this decoder is empty. It is kept so the capture's
/// `split_into` parity-gate registration, the regular-first decode order, and
/// the unknown-key rejection (`deny_unknown_fields`) survive unchanged.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigAccuracy {}

/// Stage one of the two-stage `benchmark.accuracy` decode: capture the raw
/// section map, then split canonical option keys from the (now empty) regular
/// side in [`ConfigAccuracyCapture::decode`].
///
/// The `split_into` declaration keeps the option-surface parity gate's
/// decode-tree walk honest: the capture holds no closed keys of its own, so
/// the walk enumerates both split targets' accepted keys at
/// `benchmark.accuracy` instead of treating the section as an opaque leaf.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigAccuracy, CanonicalAccuracyYaml))]
pub struct ConfigAccuracyCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigAccuracyCapture {
    /// Stage two of the accuracy decode: split the captured section map and
    /// decode both sides with leaf-precise, typed failures.
    ///
    /// The regular side decodes first, so a structural authoring error (an
    /// unknown key) takes precedence over a canonical option error — one
    /// deterministic order regardless of how many mistakes the section holds;
    /// within each side the captured map's sorted order picks the first
    /// error. Unknown-key rejection comes from the regular side's
    /// `deny_unknown_fields`; the fragment keeps its own generated
    /// `deny_unknown_fields` as defense in depth.
    fn decode(
        self,
    ) -> Result<
        (ConfigAccuracy, CanonicalAccuracyYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in self.captured {
            if crate::resolve::options::canonical_options::accuracy::is_canonical_yaml_key(&key) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.accuracy",
            regular,
        )
        .map_err(|error| {
            with_canonical_spellings_hint(
                error,
                "accuracy",
                crate::resolve::options::canonical_options::accuracy::canonical_yaml_spellings(),
            )
        })?;
        let fragment = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.accuracy",
            fragment,
        )?;
        Ok((regular, fragment))
    }

    /// Finalize the wire accuracy model: apply the canonical fragment
    /// (running each authored option's declared validator in declaration
    /// order), then fail closed when no surface authored a non-empty
    /// benchmark. A section that authors dependent fields but omits
    /// `benchmark` takes the oracle's field-accurate orphan refusal
    /// (`AccuracyConfig._require_benchmark_when_accuracy_fields_set` at 62510dc2b
    /// — the oracle's message names the
    /// flag-spelled fields even for a document-authored section); an entirely
    /// empty section keeps the native required-key failure, in place of
    /// serde's `missing field` structural error.
    /// The decoded section and its YAML-layer field operations.
    pub fn into_accuracy(self) -> Result<(Accuracy, Vec<(&'static str, CanonicalOverlay)>)> {
        // The Python oracle at 62510dc2b counts an explicitly null-authored
        // nullable boolean as SET (`{"enable_cot","verbose"} &
        // model_fields_set`). An
        // `enableCot: null` decodes to `None` and emits no field operation,
        // so that presence is taken from the raw section map before the
        // typed decode consumes it.
        let null_authored_fields: Vec<&'static str> =
            crate::resolve::options::canonical_options::accuracy::NULL_AUTHORED_ACCURACY_KEYS
                .iter()
                .filter(|(yaml_key, _)| self.captured.get(*yaml_key).is_some_and(Value::is_null))
                .map(|(_, field_name)| *field_name)
                .collect();
        let (_regular, canonical) = self.decode()?;
        let mut accuracy = Accuracy {
            benchmark: String::new(),
            tasks: None,
            n_shots: None,
            enable_cot: None,
            grader: None,
            grader_engine: None,
            system_prompt: None,
            verbose: false,
        };
        let operations = canonical.apply(&mut accuracy)?;
        for (_, overlay) in &operations {
            if let CanonicalOverlay::Accuracy(AccuracyOverlay::Field(op)) = overlay {
                op.clone().apply(&mut accuracy);
            }
        }
        if accuracy.benchmark.trim().is_empty() {
            let mut orphaned_fields: Vec<&'static str> = operations
                .iter()
                .filter_map(|(_, overlay)| match overlay {
                    CanonicalOverlay::Accuracy(AccuracyOverlay::Field(op)) => {
                        op.orphan_field_name()
                    }
                    _ => None,
                })
                .collect();
            orphaned_fields.extend(null_authored_fields);
            ensure!(
                orphaned_fields.is_empty(),
                "{}",
                crate::resolve::options::canonical_options::accuracy::orphaned_accuracy_fields_message(
                    &mut orphaned_fields,
                    &crate::resolve::options::canonical_options::accuracy::available_accuracy_benchmarks(
                    ),
                )
            );
            bail!("benchmark.accuracy.benchmark must not be empty");
        }
        Ok((accuracy, operations))
    }
}

#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigEndpoint {
    // The endpoint canonical option declarations in
    // `crate::resolve::options::canonical_options::endpoint` own the endpoint-URL leaves
    // (`url`, `urls`), the endpoint type leaf (`type`), the endpoint-level
    // transport plugin id (`transport`), the request timeout surface
    // (`timeout`), the simple scalar fields (`connection_limit`, `http2`,
    // `keepalive_timeout`, `pollingIntervalSeconds`, `proxy_from_env`,
    // `ssl_verify`), the readiness-probe timing and mode fields
    // (`waitForModelTimeout`, `waitForModelInterval`, `waitForModelMode`),
    // the simple optional fields (`uds_path`, `proxy`, `readinessPath`,
    // `maxResponseBodyBytes`), the boolean options (`streaming`,
    // `allow_empty_content` / `allowEmptyContent`,
    // `use_legacy_max_tokens` / `useLegacyMaxTokens`, `use_server_token_count`
    // / `useServerTokenCount`, `downloadVideoContent` /
    // `download_video_content`, `per_chunk_usage` / `perChunkUsage`,
    // `uuid_and_strip` / `uuidAndStrip`), the optional string fields
    // (`session_header` / `sessionHeader`, `apiKey` / `api_key`, `path`,
    // `aws_region` / `awsRegion`, `aws_profile` / `awsProfile`,
    // `aws_service` / `awsService`), and
    // the enum options (`url_strategy` / `urlStrategy`, `connection_reuse` /
    // `connectionReuse`, `request_content_type` / `requestContentType`,
    // `auth_type` / `authType`), the hook-policy sections (`resetKvCache` /
    // `reset_kv_cache`, `serverProfiler` / `server_profiler`), the
    // `template` section, and the `dryRun` / `dry_run` section; each
    // declaration carries its contract
    // comment. Their keys are NOT fields here: they
    // arrive in the capture wrapper (see `ConfigEndpointCapture`) and decode
    // in stage two.
    #[serde(default)]
    pub headers: aiperf_core::model::exchange::headers::HeaderList,
    #[serde(default)]
    pub extra: serde_json::Map<String, Value>,
}

/// Capture form of the endpoint section: the first decode stage.
///
/// The lone `#[serde(flatten)]` map absorbs every key the section carries,
/// so document decode cannot fail inside `benchmark.endpoint`. The Config-v2
/// base construction runs the second stage ([`Self::decode`]): split the
/// captured map by the canonical fragment's accepted key set (canonical
/// spellings plus aliases, from
/// `canonical_options::endpoint::ENDPOINT_CANONICAL_OPTIONS` via
/// [`crate::resolve::options::canonical_options::endpoint::is_canonical_yaml_key`] —
/// machine-readable, so the split cannot drift from the generated serde
/// surface) and decode both sides under fresh `serde_path_to_error`
/// trackers. See [`crate::resolve::config::diagnostics::ConfigV2SectionDecodeError`]
/// for why the two-stage split replaces the single-stage `#[serde(flatten)]
/// canonical: CanonicalEndpointYaml` field this capture supersedes (the
/// serde `flatten`/path-tracker interaction).
///
/// The `split_into` declaration keeps the option-surface parity gate's
/// decode-tree walk honest: the capture holds no closed keys of its own, so
/// the walk enumerates both split targets' accepted keys at
/// `benchmark.endpoint` instead of treating the section as an opaque leaf.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigEndpoint, CanonicalEndpointYaml))]
pub struct ConfigEndpointCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigEndpointCapture {
    /// Stage two of the endpoint decode: split the captured section map and
    /// decode both sides with leaf-precise, typed failures.
    ///
    /// The regular side decodes first, so a structural authoring error (a
    /// mistyped `headers` map, an unknown key) takes precedence over a
    /// canonical option error — one deterministic order regardless of how many
    /// mistakes the section holds; within each side the captured map's
    /// sorted order picks the first error. Unknown-key rejection comes from
    /// the regular side's `deny_unknown_fields` (effective again now that
    /// `ConfigEndpoint` has no `flatten` field); the fragment keeps its own
    /// generated `deny_unknown_fields` as defense in depth.
    pub fn decode(
        self,
    ) -> Result<
        (ConfigEndpoint, CanonicalEndpointYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut captured = self.captured;
        // Mirror the oracle's `normalize_before_validation` url→urls hoist:
        // the plural wins when both
        // keys are authored (the singular drops, exactly as the oracle's
        // YAML+CLI deep-merge resolution), and a non-string singular authors
        // `urls` directly — a list stays a list; any other scalar reaches
        // the `urls` list decode and rejects there. A string singular keeps
        // its own leaf: the fold owns the deliberate `url: auto` →
        // detection deviation and the single-element normalization.
        if let Some(url) = captured.remove("url") {
            match (captured.contains_key("urls"), url) {
                (true, _) => {}
                (false, value @ Value::String(_)) => {
                    captured.insert("url".to_owned(), value);
                }
                (false, value) => {
                    captured.insert("urls".to_owned(), value);
                }
            }
        }
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in captured {
            if crate::resolve::options::canonical_options::endpoint::is_canonical_yaml_key(&key) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.endpoint",
            regular,
        )
        .map_err(|error| {
            with_canonical_spellings_hint(
                error,
                "endpoint",
                crate::resolve::options::canonical_options::endpoint::canonical_yaml_spellings(),
            )
        })?;
        let fragment = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.endpoint",
            fragment,
        )?;
        Ok((regular, fragment))
    }
}

/// The hand-owned key of the Config-v2 `benchmark.otel` section: the open
/// `customResourceAttributes` bag (with `resourceAttributes` retained as an alias). The `stream*` pair migrated to the canonical
/// owner (one `--stream` flag feeds both wire bools, and each
/// YAML key is an ordinary canonical leaf). The canonical keys decode through
/// [`CanonicalOtelYaml`] via [`ConfigOtelCapture`].
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigOtel {
    #[serde(
        default,
        rename = "customResourceAttributes",
        alias = "custom_resource_attributes",
        alias = "resourceAttributes",
        alias = "resource_attributes"
    )]
    pub resource_attributes: BTreeMap<String, String>,
}

/// Capture form of the otel section: the first decode stage.
///
/// Mirrors [`ConfigEndpointCapture`]: the flattened map absorbs every key
/// the section carries, and [`Self::decode`] splits it by the otel owner's
/// accepted canonical key set (canonical spellings plus aliases, from
/// `canonical_options::otel::OTEL_CANONICAL_OPTIONS` via
/// [`crate::resolve::options::canonical_options::otel::is_canonical_yaml_key`]) and decodes
/// both sides under fresh `serde_path_to_error` trackers.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigOtel, CanonicalOtelYaml))]
pub struct ConfigOtelCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigOtelCapture {
    /// Stage two of the otel decode: split the captured section map, decode
    /// the regular side first (structural errors take precedence, matching
    /// the endpoint capture), then the canonical fragment, and finally gate
    /// the required `metricsUrl` presence.
    ///
    /// The presence gate runs last because the hand-written `ConfigOtel`
    /// decoder reported type and unknown-field errors while iterating the
    /// map and the `missing field` error only at its end; decoding both
    /// sides first keeps a canonical type error ahead of a missing
    /// `metricsUrl` the same way. The gate decodes the fragment map (both
    /// `metricsUrl` spellings route there) against
    /// [`ConfigOtelRequiredKeys`], so absence keeps the hand-written
    /// decoder's exact `missing field `metricsUrl`` failure and an explicit
    /// `null` — which the fragment decodes as omission — keeps its
    /// `invalid type: null` failure.
    pub fn decode(
        self,
    ) -> Result<
        (ConfigOtel, CanonicalOtelYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in self.captured {
            if crate::resolve::options::canonical_options::otel::is_canonical_yaml_key(&key) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.otel",
            regular,
        )
        .map_err(|error| {
            with_canonical_spellings_hint(
                error,
                "otel",
                crate::resolve::options::canonical_options::otel::canonical_yaml_spellings(),
            )
        })?;
        let gate = fragment.clone();
        let fragment = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.otel",
            fragment,
        )?;
        crate::resolve::config::diagnostics::decode_config_v2_section::<ConfigOtelRequiredKeys>(
            "benchmark.otel",
            gate,
        )?;
        Ok((regular, fragment))
    }
}

/// Presence gate for the otel section's required `metricsUrl`: the canonical
/// fragment decodes the value (an explicit `null` is omission there), so
/// this second decode of the same captured keys reproduces the hand-written
/// decoder's contract exactly — absence fails with
/// `missing field `metricsUrl`` and `null` fails with
/// `invalid type: null, expected a string`.
#[derive(Deserialize)]
pub struct ConfigOtelRequiredKeys {
    /// Presence is the contract; the canonical fragment owns the value.
    #[serde(rename = "metricsUrl", alias = "metrics_url")]
    #[allow(dead_code)]
    metrics_url: String,
}

/// The Config-v2 `benchmark.wandb` section is fully canonical-owned: every
/// accepted key decodes through [`CanonicalWandbYaml`] via
/// [`ConfigWandbCapture`], so this regular side carries no fields and stays
/// only to fail closed on unknown keys. The grouped online/syncUrl/project
/// policy runs at the section consumption against the post-apply sink.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ConfigWandb {}

/// Capture form of the wandb section: the first decode stage.
///
/// Mirrors [`ConfigEndpointCapture`]: the flattened map absorbs every key
/// the section carries, and [`Self::decode`] splits it by the wandb owner's
/// accepted canonical key set
/// ([`crate::resolve::options::canonical_options::wandb::is_canonical_yaml_key`]) and decodes
/// both sides under fresh `serde_path_to_error` trackers, regular side
/// first.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigWandb, CanonicalWandbYaml))]
pub struct ConfigWandbCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigWandbCapture {
    /// Stage two of the wandb decode: split the captured section map and
    /// decode both sides with leaf-precise, typed failures (regular side
    /// first, matching the endpoint capture).
    pub fn decode(
        self,
    ) -> Result<
        (ConfigWandb, CanonicalWandbYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in self.captured {
            if crate::resolve::options::canonical_options::wandb::is_canonical_yaml_key(&key) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.wandb",
            regular,
        )
        .map_err(|error| {
            with_canonical_spellings_hint(
                error,
                "wandb",
                crate::resolve::options::canonical_options::wandb::canonical_yaml_spellings(),
            )
        })?;
        let fragment = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.wandb",
            fragment,
        )?;
        Ok((regular, fragment))
    }
}

/// The hand-owned key of the Config-v2 `benchmark.mlflow` section: the open
/// `tags` bag. The canonical keys (including the `artifactGlobs` list)
/// decode through [`CanonicalMlflowYaml`] via [`ConfigMlflowCapture`]; the
/// required-`trackingUri` gate, the trim transformations, and the
/// `artifactGlobs` per-entry trim/reject-empty run at the section
/// consumption with the hand-written `into_export` messages and first-error
/// order.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ConfigMlflow {
    #[serde(default)]
    pub tags: BTreeMap<String, String>,
}

/// Capture form of the mlflow section: the first decode stage.
///
/// Mirrors [`ConfigEndpointCapture`]: the flattened map absorbs every key
/// the section carries, and [`Self::decode`] splits it by the mlflow owner's
/// accepted canonical key set
/// ([`crate::resolve::options::canonical_options::mlflow::is_canonical_yaml_key`]) and decodes
/// both sides under fresh `serde_path_to_error` trackers, regular side
/// first.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigMlflow, CanonicalMlflowYaml))]
pub struct ConfigMlflowCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigMlflowCapture {
    /// Stage two of the mlflow decode: split the captured section map and
    /// decode both sides with leaf-precise, typed failures (regular side
    /// first, matching the endpoint capture).
    pub fn decode(
        self,
    ) -> Result<
        (ConfigMlflow, CanonicalMlflowYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in self.captured {
            if crate::resolve::options::canonical_options::mlflow::is_canonical_yaml_key(&key) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.mlflow",
            regular,
        )
        .map_err(|error| {
            with_canonical_spellings_hint(
                error,
                "mlflow",
                crate::resolve::options::canonical_options::mlflow::canonical_yaml_spellings(),
            )
        })?;
        let fragment = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.mlflow",
            fragment,
        )?;
        Ok((regular, fragment))
    }
}

#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigArtifacts {
    #[serde(default)]
    pub raw: bool,
    #[serde(default, alias = "exportOutputsJson")]
    pub export_outputs_json: Option<bool>,
    /// Explicitly selected profile artifact contract (`native` default;
    /// `agentx-1.0.12` selects the pinned AgentX 1.0.12 artifact shapes). Hand-owned like `raw`
    /// and `exportOutputsJson`: the contract REJECTS an explicit YAML
    /// `null`, which the generated canonical fragment's null-as-omission
    /// decode cannot express.
    /// Both spellings fold into the shared `ArtifactsOverlay::ProfileContract`
    /// at the hand fold below.
    #[serde(
        default,
        alias = "profileContract",
        deserialize_with = "aiperf_core::model::report::profile_contract::deserialize_optional_profile_contract"
    )]
    pub profile_contract: Option<ProfileArtifactContract>,
    // The artifacts canonical option declarations in
    // `crate::resolve::options::canonical_options::artifacts` own the `plot_required` /
    // `plotRequired`, `auto_plot` / `autoPlot`, `trace`,
    // `show_trace_timing` / `showTraceTiming`, `export_level` /
    // `exportLevel`, `prefix`, `records`, `summary`, `user_files` /
    // `userFiles`, `dir`, and `slice_duration` / `sliceDuration` surfaces;
    // those keys are NOT fields here:
    // they arrive in the capture wrapper (see `ConfigArtifactsCapture`) and
    // decode in stage two.
}

/// Capture-only decode target for the Config-v2 `benchmark.artifacts`
/// section: admits every section key as raw JSON so the section decode can
/// split the artifacts' canonical option keys (`plot_required`, `auto_plot`,
/// `trace`, `show_trace_timing`, `export_level`, `prefix`, `records`,
/// `summary`, `user_files`, `dir`, `slice_duration`, and their aliases)
/// into the generated `CanonicalArtifactsYaml` fragment
/// (keyed off the descriptor inventory via
/// [`crate::resolve::options::canonical_options::artifacts::is_canonical_yaml_key`]) and decode
/// both sides with leaf-precise, typed failures. See
/// [`crate::resolve::config::diagnostics::ConfigV2SectionDecodeError`] for why the
/// two-stage split replaces a single-stage `#[serde(flatten)] canonical:
/// CanonicalArtifactsYaml` field on `ConfigArtifacts` (the serde
/// `flatten`/`deny_unknown_fields`/path-tracker interaction); the endpoint
/// section uses the same pattern ([`ConfigEndpointCapture`]).
///
/// The `split_into` declaration keeps the option-surface parity gate's
/// decode-tree walk honest: the capture holds no closed keys of its own, so
/// the walk roots here and enumerates both split targets' accepted keys
/// instead of treating the section as an opaque leaf.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigArtifacts, CanonicalArtifactsYaml))]
pub struct ConfigArtifactsCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigArtifactsCapture {
    /// Stage two of the artifacts decode: split the captured section map and
    /// decode both sides with leaf-precise, typed failures.
    ///
    /// The regular side decodes first, so a structural authoring error (a
    /// mistyped `dir`, an unknown key) takes precedence over a canonical
    /// option error — one deterministic order regardless of how many
    /// mistakes the section holds; within each side the captured map's
    /// sorted order picks the first error. Unknown-key rejection comes from
    /// the regular side's `deny_unknown_fields` (effective again now that
    /// `ConfigArtifacts` has no `flatten` field); the fragment keeps its own
    /// generated `deny_unknown_fields` as defense in depth.
    pub fn decode(
        self,
    ) -> Result<
        (ConfigArtifacts, CanonicalArtifactsYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in self.captured {
            if crate::resolve::options::canonical_options::artifacts::is_canonical_yaml_key(&key) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.artifacts",
            regular,
        )
        .map_err(|error| {
            with_canonical_spellings_hint(
                error,
                "artifacts",
                crate::resolve::options::canonical_options::artifacts::canonical_yaml_spellings(),
            )
        })?;
        let fragment = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.artifacts",
            fragment,
        )?;
        Ok((regular, fragment))
    }
}

/// Config-v2 `runtime` section, authored either at the envelope root or at
/// `benchmark.runtime` (mutually exclusive, enforced at parse). Every
/// multi-word field accepts its camelCase spelling as an alias — the
/// oracle's own authoring contract (`alias_generator=to_camel` +
/// `populate_by_name`) and the frozen contract schema's serialization —
/// while the snake_case field name stays canonical on the option-surface
/// registry, the decode tree, and the wire. Oracle runtime keys the native
/// port retired are rejected by name ahead of decode; see
/// `RETIRED_RUNTIME_KEYS`.
///
/// This is the hand-owned remainder of the section: `workersMax`
/// (accept-only, no canonical option). The migrated keys (`workers`,
/// `workersMin`, `workerGroups`, `statsInterval`, `dispatch`, `ui`) are
/// canonical options declared in `crate::resolve::options::canonical_options::runtime` and
/// decoded through [`ConfigRuntimeCapture`].
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigRuntime {
    #[serde(default, alias = "workersMax")]
    workers_max: Option<u32>,
}

/// Stage one of the two-stage `runtime` decode: capture the raw section map,
/// then split canonical option keys from the hand-owned `workersMax` surface
/// in [`ConfigRuntimeCapture::decode`].
/// The same capture serves both placements: the document-root
/// envelope and `benchmark.runtime`.
///
/// The `split_into` declaration keeps the option-surface parity gate's
/// decode-tree walk honest: the capture holds no closed keys of its own, so
/// the walk enumerates both split targets' accepted keys at each placement
/// instead of treating the section as an opaque leaf.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigRuntime, CanonicalRuntimeYaml))]
pub struct ConfigRuntimeCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigRuntimeCapture {
    /// Stage two of the runtime decode: split the captured section map and
    /// decode both sides with leaf-precise, typed failures. `section` is the
    /// decode path of the placement being decoded (`runtime` at the envelope
    /// root, `benchmark.runtime` under the benchmark).
    ///
    /// The regular side decodes first, so a structural authoring error (a
    /// mistyped `workersMax`, an unknown key) takes precedence over a
    /// canonical option error — one deterministic order regardless of how many
    /// mistakes the section holds; within each side the captured map's
    /// sorted order picks the first error. Unknown-key rejection comes from
    /// the regular side's `deny_unknown_fields` (effective again now that
    /// `ConfigRuntime` has no `flatten` field); the fragment keeps its own
    /// generated `deny_unknown_fields` as defense in depth.
    fn decode(
        self,
        section: &'static str,
    ) -> Result<
        (ConfigRuntime, CanonicalRuntimeYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in self.captured {
            if crate::resolve::options::canonical_options::runtime::is_canonical_yaml_key(&key) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular =
            crate::resolve::config::diagnostics::decode_config_v2_section(section, regular)
                .map_err(|error| {
                    with_canonical_spellings_hint(
                    error,
                    "runtime",
                    crate::resolve::options::canonical_options::runtime::canonical_yaml_spellings(),
                )
                })?;
        let fragment =
            crate::resolve::config::diagnostics::decode_config_v2_section(section, fragment)?;
        Ok((regular, fragment))
    }

    /// Finalize the wire runtime model: build the hand-owned `workersMax`
    /// field over the model defaults (so `worker_groups` keeps its
    /// single-process default and `ui` its simple cadence), then apply the
    /// canonical fragment. The fragment's declared validators accept every
    /// authored value; the `statsInterval` range rule stays at the wire level
    /// (the core crate's `validate.rs`), unchanged.
    /// The decoded section: the resolved base (the hand-owned
    /// `workers_max` and any leaf still storing onto it) and the YAML-layer
    /// operations of its plain leaves.
    pub fn into_runtime(
        self,
        section: &'static str,
    ) -> Result<(Runtime, Vec<(&'static str, CanonicalOverlay)>)> {
        let (regular, canonical) = self.decode(section)?;
        let mut runtime = Runtime {
            workers_max: regular.workers_max,
            ..Runtime::default()
        };
        let operations = canonical.apply(&mut runtime)?;
        Ok((runtime, operations))
    }
}

/// The hand-owned key of the Config-v2 `benchmark.server_metrics` section:
/// the `enabled` toggle (hand-owned; its detection arm is runtime-ready with
/// no authoring surface). The canonical
/// keys (`urls`, `formats`) decode through [`CanonicalServerMetricsYaml`] via
/// [`ConfigServerMetricsCapture`].
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigServerMetrics {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// K8s pod-discovery policy (`benchmark.server_metrics.discovery`; the
    /// oracle's `ServerMetricsDiscoveryConfig`).
    /// The resolved wire model carries the section
    /// (`cfg.server_metrics.discovery`); this restores the authoring
    /// surface so the schema-advertised key decodes.
    #[serde(default)]
    pub discovery: Option<ConfigServerMetricsDiscovery>,
}

/// `benchmark.server_metrics.discovery` authoring. Mirrors the oracle's
/// `ServerMetricsDiscoveryConfig`: `mode` is the case-insensitive
/// auto/kubernetes/disabled enum, and `label_selector`/`namespace` require
/// a discovery-enabled mode (the oracle's `validate_discovery_options`).
///
/// Every member the published Config-v2 schema advertises under
/// `$defs.ServerMetricsDiscoveryConfig` decodes here, so an authored key never
/// fails as an *unknown field*: the K8s-only members are refused by
/// [`ConfigServerMetricsDiscovery::into_wire`] with a named error instead.
/// `timeout_seconds` is the discovery budget, so no accepted mode
/// honors it either.
#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigServerMetricsDiscovery {
    #[serde(default = "default_discovery_mode")]
    mode: String,
    /// The oracle's `to_camel` alias generator advertises `labelSelector`;
    /// both spellings decode.
    #[serde(default, alias = "labelSelector")]
    label_selector: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
    /// Discovery budget in seconds (schema `timeoutSeconds`, the oracle's
    /// `timeout_seconds` with its 30s default). Decoded so the schema's
    /// advertised spelling reaches the typed model and fails with a named
    /// refusal rather than an unknown-field error; never projected.
    #[serde(default, alias = "timeoutSeconds")]
    timeout_seconds: Option<f64>,
}

pub fn default_discovery_mode() -> String {
    "auto".to_owned()
}

impl ConfigServerMetricsDiscovery {
    /// Resolve into the wire policy, enforcing the oracle's mode enum and
    /// its disabled-mode member rejection
    /// (`ServerMetricsDiscoveryMode`/`validate_discovery_options`).
    ///
    /// `auto` and `kubernetes` both reach the native engine's in-cluster pod
    /// discovery (the engine's server-metrics discovery),
    /// which lists eligible `Running` pods and appends their scrape URLs to
    /// the configured ones. `namespace`/`label_selector` narrow that list.
    ///
    /// The one member the native engine cannot honor is `timeoutSeconds`: the
    /// published schema advertises it (the oracle's `timeout_seconds`, default
    /// 30s), so it decodes here rather than failing as an unknown field, but
    /// discovery runs on the oracle's fixed 30s default and no authored budget
    /// reaches it. It therefore fails closed with a named error instead of
    /// being accepted and dropped.
    pub fn into_wire(
        self,
    ) -> Result<aiperf_core::config::model::telemetry::ServerMetricsDiscovery> {
        let mode = self.mode.to_ascii_lowercase();
        ensure!(
            matches!(mode.as_str(), "auto" | "kubernetes" | "disabled"),
            "benchmark.server_metrics.discovery.mode must be one of: auto, kubernetes, disabled"
        );
        if mode == "disabled" {
            let mut authored = Vec::new();
            if self.label_selector.is_some() {
                authored.push("label_selector");
            }
            if self.namespace.is_some() {
                authored.push("namespace");
            }
            ensure!(
                authored.is_empty(),
                "{} can only be used when discovery mode is 'auto' or 'kubernetes'.",
                authored.join(", ")
            );
        }
        // The discovery budget is the one member the native engine cannot
        // honor. The published schema advertises `timeoutSeconds` (the
        // oracle's `timeout_seconds`, default 30s), so it decodes above rather
        // than failing as an unknown field; discovery runs on the oracle's
        // fixed 30s default and no authored budget reaches it, so it fails
        // closed instead of being accepted and dropped.
        ensure!(
            self.timeout_seconds.is_none(),
            "benchmark.server_metrics.discovery.timeoutSeconds is not supported by the installed native product: discovery runs on a fixed 30s budget, so the authored value has no effect. Remove timeoutSeconds or the discovery section"
        );
        Ok(
            aiperf_core::config::model::telemetry::ServerMetricsDiscovery {
                mode,
                namespace: self.namespace,
                label_selector: self.label_selector,
            },
        )
    }
}

/// Capture form of the server-metrics section: the first decode stage.
///
/// Mirrors [`ConfigWandbCapture`]: the flattened map absorbs every key the
/// section carries, and [`Self::decode`] splits it by the server-metrics
/// owner's accepted canonical key set
/// ([`crate::resolve::options::canonical_options::server_metrics::is_canonical_yaml_key`]) and
/// decodes both sides under fresh `serde_path_to_error` trackers, regular
/// side first.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigServerMetrics, CanonicalServerMetricsYaml))]
pub struct ConfigServerMetricsCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigServerMetricsCapture {
    /// Stage two of the server-metrics decode: split the captured section map
    /// and decode both sides with leaf-precise, typed failures (regular side
    /// first, matching the endpoint capture).
    pub fn decode(
        self,
    ) -> Result<
        (ConfigServerMetrics, CanonicalServerMetricsYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in self.captured {
            if crate::resolve::options::canonical_options::server_metrics::is_canonical_yaml_key(
                &key,
            ) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular =
            crate::resolve::config::diagnostics::decode_config_v2_section("benchmark.server_metrics", regular)
                .map_err(|error| {
                    with_canonical_spellings_hint(
                error,
                "serverMetrics",
                crate::resolve::options::canonical_options::server_metrics::canonical_yaml_spellings(),
            )
                })?;
        let fragment = crate::resolve::config::diagnostics::decode_config_v2_section(
            "benchmark.server_metrics",
            fragment,
        )?;
        Ok((regular, fragment))
    }
}
