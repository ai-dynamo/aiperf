// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config v2 document decode: the typed document tree, unsupported-key and
//! document-shape validation, and adaptive-search document types.
//!
//! The normalization path ([`crate::resolve::config::normalize`]) and the profile compilation
//! path consume [`deserialize_config_v2_document`] and the adaptive-search
//! types directly.

use crate::resolve::config::sections::{ConfigBenchmarkCapture, ConfigRuntimeCapture};
use anyhow::Context;

use std::collections::BTreeMap;

use aiperf_core::config::model::phase::SlaFilter;
use aiperf_macros::ConfigDecodeKeys;
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::resolve::options::canonical_options::multi_run::CanonicalMultiRunYaml;
use crate::resolve::options::canonical_options::root::CanonicalRootYaml;
use crate::resolve::options::canonical_options::sweep::normalize_search_path;
use crate::resolve::options::canonical_plan::PartialMultiRun;
use crate::resolve::options::config::yaml_value::{ConfigYamlValue, TreeDeserializer};

/// Serde field deserializer for the `noSweepTable` envelope flag: absence
/// resolves through the field's `#[serde(default)]`, but a PRESENT key must
/// carry a pydantic-lax boolean — an explicit `null` is rejected, matching
/// the oracle's non-Optional `no_sweep_table: bool`
/// (an `AIPerfConfig` field), which pydantic refuses against.
/// The rejection message is byte-identical to the
/// `parse_config_v2_partial` hand read, so `config validate`'s typed decode
/// and `profile`'s hand read agree, closing the two-command disagreement
/// between them. `Option::<bool>::deserialize` keeps the lax coercion for
/// every non-null value (the oracle accepts "yes"/1/0.0 and rejects
/// "bogus"/2) and returns `None` only for a present `null`, which is the
/// one shape the lax `bool` cannot produce.
pub fn reject_null_bool<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<bool>::deserialize(deserializer)? {
        Some(value) => Ok(Some(value)),
        None => Err(serde::de::Error::custom(
            "noSweepTable must be a boolean, got null",
        )),
    }
}

/// The Config-v2 schema version this decoder accepts, applied when the
/// document omits `schemaVersion`.
///
/// The published contract `aiperf-config.schema.json`
/// declares `schemaVersion` as `{"const": "2.0", "default": "2.0"}` and
/// requires only `benchmark`, and the Python oracle (ai-dynamo/aiperf @ a56e9873)
/// declares `AIPerfConfig.schema_version` as `Field(default="2.0")`,
/// so an omitted key is a valid document, not a
/// missing-field error. The value is still pinned: `normalize` refuses any version other
/// than `"2.0"`. The literal is owned by [`aiperf_core::config::schema_version`].
fn default_schema_version() -> String {
    aiperf_core::config::schema_version().to_owned()
}

#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigV2Document {
    #[serde(
        rename = "schemaVersion",
        alias = "schema_version",
        default = "default_schema_version"
    )]
    pub schema_version: String,
    // Two-stage decode: the section arrives captured raw and splits into the
    // hand-owned `ConfigBenchmark` surface plus the canonical option fragment
    // (see `ConfigBenchmarkCapture`), so a benchmark structural error
    // surfaces at the base construction, after the schemaVersion/multiRun
    // envelope checks.
    pub benchmark: ConfigBenchmarkCapture,
    // `randomSeed` is a canonical option of the `root` owner: the two-stage
    // document map partition (registered by `CONFIG_V2_DOCUMENT_ROOT_SPLIT`)
    // splits it into the
    // generated `CanonicalRootYaml` fragment before this struct decodes, so
    // it is deliberately absent here and still rejected as unknown on the
    // regular side.
    // Two-stage decode: the section arrives captured raw and splits into the
    // hand-owned workersMax/dispatch/ui surface plus the canonical option
    // fragment (see `ConfigRuntimeCapture`). The same capture type serves the
    // `benchmark.runtime` placement.
    #[serde(default)]
    pub runtime: Option<ConfigRuntimeCapture>,
    /// Declared authoring variables are retained for per-coordinate expansion.
    #[serde(default)]
    pub variables: serde_json::Map<String, Value>,
    /// Sweep authoring remains outside the benchmark tree for caller-specific
    /// static materialization or adaptive planner execution.
    #[serde(default)]
    pub sweep: Option<Value>,
    /// Multi-run trial mechanics; decoded through the two-stage
    /// [`ConfigMultiRunCapture`] split and finalized into
    /// [`ParsedConfigV2`]'s `multi_run` at the profile entry points.
    #[serde(default, rename = "multiRun", alias = "multi_run")]
    pub multi_run: Option<ConfigMultiRunCapture>,
    /// The `plot:` envelope is polymorphic (Form A path string or Form B
    /// inline mapping), so the document admits it opaquely;
    /// [`decode_config_v2_plot`] decodes and validates it at the profile and
    /// analysis entry points, mirroring the `sweep` section's separation.
    #[serde(default)]
    pub plot: Option<Value>,
    /// `noSweepTable` suppresses the streaming sweep table; also
    /// forwarded opaquely by the `AIPerfSweep` CR spec to the Python
    /// operator for Kubernetes CR parity.
    ///
    /// The oracle declares this as a non-Optional lax-mode `bool`
    /// (`AIPerfConfig.no_sweep_table`), so pydantic rejects an
    /// explicit `null` against it. The plain `Option<bool>` decode would
    /// treat a present `null` as omission and let `config validate` accept
    /// the file while `profile`'s hand read (`parse_config_v2_partial`)
    /// refuses it with `noSweepTable must be a boolean, got null` — the
    /// two-command disagreement this closes. `reject_null_bool` keeps
    /// the lax coercion for every non-null value but fails closed on an
    /// explicit `null`, so both commands agree with the oracle.
    #[serde(
        default,
        rename = "noSweepTable",
        alias = "no_sweep_table",
        deserialize_with = "reject_null_bool"
    )]
    pub no_sweep_table: Option<bool>,
}

/// The Config-v2 envelope `multiRun` section, mirroring the oracle's
/// `MultiRunConfig`.
///
/// This is the *finalized* multi-run policy the profile compilation merge
/// reads (via [`ParsedConfigV2::multi_run`]). The two-stage
/// [`ConfigMultiRunCapture`] decode splits
/// the section into the generated canonical fragment and the hand-owned
/// regular side, and [`ConfigMultiRunCapture::into_multi_run`] reconstructs
/// this full struct from both, preserving the field shape the merge consumes.
#[derive(Clone, Debug)]
pub struct ConfigMultiRun {
    pub num_runs: Option<u32>,
    pub cooldown_seconds: Option<f64>,
    pub confidence_level: Option<f64>,
    pub set_consistent_seed: Option<bool>,
    pub vary_seed_per_trial: Option<bool>,
    pub disable_warmup_after_first: Option<bool>,
    pub convergence: Option<ConfigConvergence>,
}

/// The envelope `multiRun.convergence` section, mirroring the oracle's
/// `ConvergenceConfig`. Presence enables adaptive early-stop: trials run
/// until the criterion fires or `numRuns` is hit, whichever comes first.
///
/// Like [`ConfigMultiRun`], this is the finalized shape the merge reads, not
/// a direct YAML decode target; [`ConfigMultiRunCapture::into_multi_run`]
/// rebuilds it from the canonical fragment's `metric`/`threshold`/`min_runs`
/// and `stat`/`mode` leaves.
#[derive(Clone, Debug)]
pub struct ConfigConvergence {
    pub metric: String,
    pub stat: Option<String>,
    pub mode: Option<String>,
    pub threshold: Option<f64>,
    pub min_runs: Option<u32>,
}

/// The hand-owned remainder of the `multiRun` section (the regular side of
/// the two-stage [`ConfigMultiRunCapture`] decode): every leaf has migrated
/// to a canonical option declared in `crate::resolve::options::canonical_options::multi_run`,
/// so the only field left is the `convergence` presence marker — an authored
/// `convergence: {}` must still reach the fail-closed metric presence check.
/// `deny_unknown_fields` rejects any key the canonical side does not claim,
/// preserving the pinned "unknown field `bogus`" failure.
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ConfigMultiRunRegular {
    convergence: Option<ConfigConvergenceRegular>,
}

/// The regular side of the recursive convergence-section split. Every
/// convergence leaf is canonical, so this decodes empty: it exists so an
/// authored (possibly empty) `convergence` key preserves section presence
/// for the fail-closed metric check, and its `deny_unknown_fields` rejects
/// any convergence key the canonical side did not claim.
#[derive(ConfigDecodeKeys, Default, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ConfigConvergenceRegular {}

/// Stage one of the two-stage `multiRun` decode: capture the raw section map,
/// then split canonical option keys from the hand-owned remainder in
/// [`ConfigMultiRunCapture::decode`]. The `multiRun` section is
/// profile-compilation policy, never the wire `BenchmarkRun`.
///
/// The `split_into` declaration keeps the option-surface parity gate's
/// decode-tree walk honest: the capture holds no closed keys of its own, so
/// the walk enumerates both split targets' accepted keys instead of treating
/// the section as an opaque leaf. The nested `convergence` section is fully
/// canonical, but the split still recurses one level so an authored
/// `convergence` key (even `convergence: {}`) preserves section presence on
/// the regular side for the fail-closed metric check — see [`Self::decode`].
#[derive(ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[config_decode(split_into(ConfigMultiRunRegular, CanonicalMultiRunYaml))]
pub struct ConfigMultiRunCapture {
    #[serde(flatten)]
    captured: serde_json::Map<String, Value>,
}

impl ConfigMultiRunCapture {
    /// Stage two of the multi-run decode: split the captured section map and
    /// decode both sides with leaf-precise, typed failures.
    ///
    /// The top-level split sends every canonical flat key to the fragment and
    /// any unknown key to the regular side (whose `deny_unknown_fields`
    /// rejects it). The `convergence` key is intercepted and split
    /// recursively: its object value is partitioned by the canonical
    /// convergence leaves, the canonical half is inserted under the
    /// fragment's `convergence` only when non-empty, and the regular half is
    /// inserted under the regular side's `convergence` whenever the key was
    /// authored (even when empty) so a `convergence: {}` section still
    /// reaches the fail-closed metric presence check. A non-object
    /// `convergence` value routes whole to the regular side so serde's type
    /// error names `ConfigConvergenceRegular` verbatim.
    ///
    /// The regular side decodes first, so a structural authoring error (an
    /// unknown key) takes precedence over a canonical option error — one
    /// deterministic order regardless of how many mistakes the section holds.
    fn decode(
        self,
        section: &'static str,
    ) -> Result<
        (ConfigMultiRunRegular, CanonicalMultiRunYaml),
        crate::resolve::config::diagnostics::ConfigV2SectionDecodeError,
    > {
        let mut regular = serde_json::Map::new();
        let mut fragment = serde_json::Map::new();
        for (key, value) in self.captured {
            if key == "convergence" {
                match value {
                    Value::Object(convergence) => {
                        let mut regular_convergence = serde_json::Map::new();
                        let mut fragment_convergence = serde_json::Map::new();
                        for (leaf, leaf_value) in convergence {
                            if crate::resolve::options::canonical_options::multi_run::is_canonical_convergence_yaml_key(&leaf)
                            {
                                fragment_convergence.insert(leaf, leaf_value);
                            } else {
                                regular_convergence.insert(leaf, leaf_value);
                            }
                        }
                        if !fragment_convergence.is_empty() {
                            fragment.insert(
                                "convergence".to_owned(),
                                Value::Object(fragment_convergence),
                            );
                        }
                        // Insert the regular convergence map whenever the key
                        // was authored, even when empty, so `convergence: {}`
                        // preserves section presence for the fail-closed
                        // metric check.
                        regular
                            .insert("convergence".to_owned(), Value::Object(regular_convergence));
                    }
                    // A non-object convergence value routes whole to the
                    // regular side so the type error names the regular
                    // convergence struct verbatim.
                    other => {
                        regular.insert("convergence".to_owned(), other);
                    }
                }
            } else if crate::resolve::options::canonical_options::multi_run::is_canonical_yaml_key(
                &key,
            ) {
                fragment.insert(key, value);
            } else {
                regular.insert(key, value);
            }
        }
        let regular =
            crate::resolve::config::diagnostics::decode_config_v2_section(section, regular)
                .map_err(|error| {
                    crate::resolve::config::sections::with_canonical_spellings_hint(
                error,
                "multiRun",
                crate::resolve::options::canonical_options::multi_run::canonical_yaml_spellings(),
            )
                })?;
        let fragment =
            crate::resolve::config::diagnostics::decode_config_v2_section(section, fragment)?;
        Ok((regular, fragment))
    }

    /// Finalize the multi-run policy the merge consumes. Apply the canonical
    /// fragment (running its declared validators in declaration order) into a
    /// [`PartialMultiRun`], then reconstruct today's full
    /// [`ConfigMultiRun`]/[`ConfigConvergence`] so [`ParsedConfigV2::multi_run`]
    /// and the merge's config-side reads are unchanged.
    ///
    /// The convergence section is rebuilt only when at least one side
    /// authored it. When the section is present the canonical `metric` is
    /// required: the hand-written decode made `metric` a required serde field
    /// (absence failed with "missing field `metric`"), and the finalizer
    /// preserves the fail-closed behavior by rejecting an absent metric with
    /// the same "multiRun convergence metric must not be empty" message the
    /// validator uses for an authored-empty one (mirroring the accuracy
    /// absent-benchmark consolidation).
    pub fn into_multi_run(self, section: &'static str) -> Result<ConfigMultiRun> {
        let (regular, canonical) = self.decode(section)?;
        let mut partial = PartialMultiRun::default();
        canonical.apply(&mut partial)?;
        let convergence = match (partial.convergence, regular.convergence) {
            (None, None) => None,
            (canonical_convergence, regular_convergence) => {
                let canonical_convergence = canonical_convergence.unwrap_or_default();
                // The regular side decodes empty (every convergence leaf is
                // canonical); it is read only for section presence.
                let _ = regular_convergence;
                let Some(metric) = canonical_convergence
                    .metric
                    .filter(|metric| !metric.is_empty())
                else {
                    bail!("multiRun convergence metric must not be empty");
                };
                Some(ConfigConvergence {
                    metric,
                    stat: canonical_convergence.stat,
                    mode: canonical_convergence.mode,
                    threshold: canonical_convergence.threshold,
                    min_runs: canonical_convergence.min_runs,
                })
            }
        };
        Ok(ConfigMultiRun {
            num_runs: partial.num_runs,
            cooldown_seconds: partial.cooldown_seconds,
            confidence_level: partial.confidence_level,
            set_consistent_seed: partial.set_consistent_seed,
            vary_seed_per_trial: partial.vary_seed_per_trial,
            disable_warmup_after_first: partial.disable_warmup_after_first,
            convergence,
        })
    }
}

/// Option-surface parity anchor for the Config-v2 document root: the
/// tree-routed document decode splits the root's canonical option keys into
/// the generated `CanonicalRootYaml` fragment (keyed off the descriptor
/// inventory via [`crate::resolve::options::canonical_options::root::is_canonical_yaml_key`])
/// and `ConfigV2Document`, decoding both sides with leaf-precise, typed
/// failures. See [`crate::resolve::config::diagnostics::ConfigV2SectionDecodeError`] for
/// why the two-stage split replaces a single-stage `#[serde(flatten)]
/// canonical: CanonicalRootYaml` field on `ConfigV2Document` (the serde
/// `flatten`/`deny_unknown_fields`/path-tracker interaction); the endpoint
/// section keeps a live capture type for the same pattern
/// ([`ConfigEndpointCapture`]).
///
/// The runtime document decode is tree-routed, so no capture struct carries
/// the root anymore; this dedicated `split_into` registration is the contract
/// the option-surface parity gate's decode-tree walk roots at (it reads the
/// registration by name), keeping the walk enumerating both split targets'
/// accepted keys instead of treating the document root as an opaque leaf.
#[doc(hidden)]
#[linkme::distributed_slice(crate::resolve::options::option_surface::CONFIG_DECODE_STRUCTS)]
pub static CONFIG_V2_DOCUMENT_ROOT_SPLIT:
    crate::resolve::options::option_surface::ConfigDecodeStruct =
    crate::resolve::options::option_surface::ConfigDecodeStruct {
        type_name: "ConfigV2DocumentCapture",
        fields: &[],
        tag: None,
        split_into: &["ConfigV2Document", "CanonicalRootYaml"],
    };

/// Python AIPerf `RuntimeConfig` keys native AIPerf does not support, each
/// with every spelling Python AIPerf accepts (its `alias_generator=
/// to_camel` + `populate_by_name` contract) and the static guidance the
/// named error carries. Recognizing them by name — ahead of serde's
/// `deny_unknown_fields` — lets an operator bringing a Python AIPerf
/// config tell an unsupported key (the named error) from a typo (the
/// generic unknown-field error).
pub const RETIRED_RUNTIME_KEYS: &[(&[&str], &str)] = &[
    (
        &["record_processors", "recordProcessors"],
        "record-processor thread count is selected by the native runtime; the \
         --record-processors CLI flag is accepted and ignored; \
         remove the key",
    ),
    (
        &["record_processors_per_pod", "recordProcessorsPerPod"],
        "the native runtime runs no record-processor pods; per-pod packing is a \
         Kubernetes orchestration concern outside the Config-v2 runtime block; \
         remove the key",
    ),
    (
        &["workers_per_pod", "workersPerPod"],
        "worker pod packing is a Kubernetes orchestration concern managed by the \
         operator, outside the Config-v2 runtime block; remove the key",
    ),
    (
        &["dataset_api_base_url", "datasetApiBaseUrl"],
        "the Python AIPerf operator injected this so worker pods could fetch datasets \
         from a controller sidecar; the native Kubernetes path distributes \
         resolved benchmark runs directly and has no consumer for it; remove \
         the key",
    ),
    (
        &["service_run_type", "serviceRunType"],
        "the command and role select the execution mode; remove the key",
    ),
    (
        &["communication"],
        "there is no inter-process communication section; remove the key",
    ),
];

/// Reject the intentionally-retired oracle runtime keys by name, before any
/// serde decode runs. Checks the envelope `runtime` placement first, then
/// `benchmark.runtime`, matching against `RETIRED_RUNTIME_KEYS` in fixed
/// table order and reporting the first match — one deterministic order
/// regardless of map iteration order or how many mistakes the document
/// holds, consistent with the decoder's first-error-wins philosophy. A
/// non-object `runtime` value is skipped and left to serde's type error;
/// anything the table does not claim (including near-miss spellings such as
/// `recordProcessor`) falls through to `deny_unknown_fields` and the
/// generic unknown-field error, which is exactly the typo signal.
pub fn reject_retired_runtime_keys(normalized: &ConfigYamlValue) -> Result<()> {
    for (section, pointer) in [
        ("runtime", "/runtime"),
        ("benchmark.runtime", "/benchmark/runtime"),
    ] {
        let Some(map) = normalized
            .pointer(pointer)
            .and_then(ConfigYamlValue::as_mapping)
        else {
            continue;
        };
        for &(spellings, guidance) in RETIRED_RUNTIME_KEYS {
            for &spelling in spellings {
                if map.iter().any(|(key, _)| key == spelling) {
                    return Err(
                        crate::resolve::config::diagnostics::ConfigV2RetiredKeyError::new(
                            section,
                            "runtime key",
                            spelling.to_owned(),
                            guidance,
                        )
                        .into(),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Top-level keys that mark the pre-restructure flat authoring
/// shape (oracle `_BODY_KEYS`) minus
/// `runtime`, which native Config-v2 also accepts at the document root. Both snake_case and camelCase spellings appear, as in
/// the oracle's set.
pub const FLAT_LEGACY_BODY_KEYS: &[&str] = &[
    "accuracy",
    "artifacts",
    "dataset",
    "datasets",
    "endpoint",
    "gpuTelemetry",
    "gpu_telemetry",
    "logging",
    "metrics",
    "model",
    "models",
    "phases",
    "serverMetrics",
    "server_metrics",
    "slos",
    "tokenizer",
];

/// Require benchmark body keys to appear inside the `benchmark:` envelope.
///
/// Documents with body keys at the top level receive an actionable placement
/// diagnostic instead of only the envelope's missing-field error.
/// A document that already has a `benchmark:` envelope is untouched here —
/// stray flat keys alongside it fail later as ordinary unknown fields.
pub fn reject_flat_legacy_shape(normalized: &ConfigYamlValue) -> Result<()> {
    let Some(map) = normalized.as_mapping() else {
        return Ok(());
    };
    if map.iter().any(|(key, _)| key == "benchmark") {
        return Ok(());
    }
    let flat_keys: Vec<&str> = FLAT_LEGACY_BODY_KEYS
        .iter()
        .copied()
        .filter(|key| map.iter().any(|(name, _)| name == key))
        .collect();
    ensure!(
        flat_keys.is_empty(),
        "Config-v2 requires a benchmark envelope: top-level keys [{}] belong under `benchmark:` \
         (schemaVersion defaults to \"2.0\"); Python aiperf auto-nests these keys with a deprecation \
         warning, but native AIPerf requires explicit nesting; see docs/tutorials/yaml-config.md",
        flat_keys.join(", ")
    );
    Ok(())
}

/// Decode one normalized Config-v2 authoring document with a field-tracked
/// error (see [`crate::resolve::config::diagnostics::ConfigV2DocumentDecodeError`]),
/// returning the regular document and the document root's canonical option
/// fragment.
///
/// The endpoint section is exempt from this tracker's view by design: it is
/// captured raw (`ConfigEndpointCapture`) and decoded at the base
/// construction under its own tracker, failing as
/// [`crate::resolve::config::diagnostics::ConfigV2SectionDecodeError`] — see that type
/// for why a single-stage `flatten` decode cannot report leaf-precise paths
/// inside the section. The document root's canonical keys (today:
/// `randomSeed`/`random_seed`) get the same two-stage treatment at this
/// level through a direct map partition, whose option-surface inventory is
/// registered by [`CONFIG_V2_DOCUMENT_ROOT_SPLIT`].
pub fn deserialize_config_v2_document(
    normalized: ConfigYamlValue,
) -> Result<(ConfigV2Document, CanonicalRootYaml)> {
    // An empty (or comment-only) YAML file parses to `null`; name that case
    // in the oracle's words ("Configuration file is
    // empty") ahead of every other check instead of leaking the internal
    // type name through the generic decode error ("invalid type: null,
    // expected struct ConfigV2Document"). The message
    // is static schema vocabulary, safe on every funnel path (profile,
    // `config validate`, sweep expansion, the Kubernetes materializer).
    ensure!(!normalized.is_null(), "Configuration file is empty");
    // Python AIPerf `RuntimeConfig` keys native AIPerf does not support fail
    // closed with a named error ahead of every other check, so an unsupported
    // key is distinguishable from a typo on each Config-v2 path — `aiperf
    // profile`, `aiperf config
    // validate`, sweep coordinate expansion, and the Kubernetes job
    // materializer all funnel through this one decode. The envelope runtime
    // placement scans before benchmark.runtime.
    reject_retired_runtime_keys(&normalized)?;
    reject_flat_legacy_shape(&normalized)?;
    // Stage one: split the document map without interpreting it. Only a
    // non-map top level falls back here; re-decode as `ConfigV2Document` on
    // the tracked slow path so that failure reports with the same type and
    // wording it had before the split. The split partitions the tree's
    // entries directly — a capture-decode would buffer members through
    // serde's `Content`, which cannot carry a wide-integer lexeme (the file
    // dataset's exact-text `records`). `CONFIG_V2_DOCUMENT_ROOT_SPLIT`
    // registers this partition as the option-surface parity gate's inventory
    // anchor; its type_name is an inventory key, not a decoder payload type.
    let captured = match normalized {
        ConfigYamlValue::Mapping(entries) => entries,
        other => {
            return decode_config_v2_document_tracked(&other)
                .map(|document| (document, CanonicalRootYaml::default()));
        }
    };
    // Stage two: split the captured map by the root fragment's accepted key
    // set and decode both sides. The regular side decodes first, so a
    // structural authoring error (a mistyped `benchmark`, an unknown key)
    // takes precedence over a canonical option error — one deterministic
    // order regardless of how many mistakes the document holds; within each
    // side the captured map's sorted order picks the first error.
    // Unknown-key rejection comes from the regular side's
    // `deny_unknown_fields` (effective again now that `ConfigV2Document` has
    // no `flatten` field); the fragment keeps its own generated
    // `deny_unknown_fields` as defense in depth. Mirrors
    // `ConfigEndpointCapture::decode`.
    let mut regular = Vec::new();
    let mut fragment = Vec::new();
    for (key, value) in captured {
        if crate::resolve::options::canonical_options::root::is_canonical_yaml_key(&key) {
            fragment.push((key, value));
        } else {
            regular.push((key, value));
        }
    }
    // Fast path taken by every caller (`aiperf profile`, sweep coordinate
    // loops, the Kubernetes materializer) whenever the regular side decodes
    // cleanly: no thread, no `serde_path_to_error` — identical cost shape to
    // what this call did before rejection diagnostics existed, plus the one
    // top-level partition the stage-one split walks. The field-tracked decode
    // below only runs on failure, which is also the only case where its
    // extra cost buys anything.
    let regular = ConfigYamlValue::Mapping(regular);
    let document = match ConfigV2Document::deserialize(TreeDeserializer::new(&regular)) {
        Ok(document) => document,
        Err(_) => decode_config_v2_document_tracked(&regular)?,
    };
    // The fragment's type tree is one scalar field per declared option, so
    // its field-tracked decode never needs the dedicated stack below.
    let fragment: CanonicalRootYaml = crate::resolve::options::config::yaml_value::decode_tree(
        &ConfigYamlValue::Mapping(fragment),
    )
    .map_err(crate::resolve::config::diagnostics::ConfigV2DocumentDecodeError::from)?;
    validate_config_v2_scenario_sweep(&document)?;
    validate_config_v2_adaptive_search_adaptive_scale(&document)?;
    Ok((document, fragment))
}

thread_local! {
    // Only presence and explicit opt-in cross this authoring scope; no source
    // values or provenance are rewritten to make later CLI overlays visible.
    static SCENARIO_SWEEP_CLI_POLICY: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

pub struct ScenarioSweepCliPolicyScope((bool, bool));

impl ScenarioSweepCliPolicyScope {
    pub fn enter(has_scenario: bool, unsafe_override: bool) -> Self {
        Self(SCENARIO_SWEEP_CLI_POLICY.replace((has_scenario, unsafe_override)))
    }
}

impl Drop for ScenarioSweepCliPolicyScope {
    fn drop(&mut self) {
        SCENARIO_SWEEP_CLI_POLICY.set(self.0);
    }
}

/// A scenario locks one configuration, not a family of swept configurations.
/// This envelope rule must run before callers discard or expand `sweep`.
pub fn validate_config_v2_scenario_sweep(document: &ConfigV2Document) -> Result<()> {
    if document.sweep.is_none() {
        return Ok(());
    }
    let authored = |names: &[&str]| {
        document
            .benchmark
            .captured
            .iter()
            .find(|(key, _)| names.contains(&key.as_str()))
            .map(|(_, value)| value)
    };
    let (cli_scenario, cli_unsafe_override) = SCENARIO_SWEEP_CLI_POLICY.get();
    if !cli_scenario && authored(&["scenario"]).is_none_or(ConfigYamlValue::is_null) {
        return Ok(());
    }
    let message = "scenario does not support parameter sweeps; a scenario locks one fixed configuration. Drop the sweep / scenario or explicitly set benchmark.unsafe_override=true";
    if cli_unsafe_override
        || authored(&["unsafe_override", "unsafeOverride"]).and_then(ConfigYamlValue::as_bool)
            == Some(true)
    {
        tracing::warn!("Scenario violation (override active): {message}");
        Ok(())
    } else {
        bail!("{message}")
    }
}

/// Reject nested adaptive loops: an `adaptive_search` sweep beside a phase
/// whose `adaptive_scale` lowers to *enabled*.
///
/// Oracle `AIPerfConfig.validate_adaptive_search_not_nested_with_adaptive_scale`,
/// a pydantic model validator that `load_config` runs, so the oracle's own
/// `config validate` refuses the document. The `profile` rules phase
/// ("adaptive search conflicts with phase adaptive_scale") applies the same
/// rule to the merged canonical plan; this decode applies it to the document,
/// so `config validate` and `config expand` refuse what `profile` refuses (pinned ai-dynamo/aiperf @ a56e9873).
///
/// This decode is the one seam every Config-v2 surface funnels through
/// (`profile`, `config validate`, `config expand`, sweep coordinate
/// expansion, the Kubernetes materializer), so the document rule lives here.
/// The `profile` copy stays as a post-lowering backstop: it also sees recipe
/// and CLI adaptive searches, which this seam (reading only `document.sweep`)
/// does not.
///
/// The phase list is read from the captured benchmark map because the typed
/// phase decode happens later in [`crate::resolve::config::normalize`]. A phase conflicts when
/// its `adaptive_scale` (or `adaptiveScale`) lowers to a true toggle, the
/// oracle's `getattr(phase, "adaptive_scale", False)` truthiness after
/// `_lower_adaptive_scale_block`;
/// `adaptive_scale_lowers_enabled` below states the exact rule (pinned ai-dynamo/aiperf @ a56e9873).
/// A disabled block (`adaptive_scale: false`, `{enabled: false}`, or
/// `{enabled: "off"}`) nests no adaptive loop and is not a conflict.
pub fn validate_config_v2_adaptive_search_adaptive_scale(
    document: &ConfigV2Document,
) -> Result<()> {
    let Some(sweep) = document.sweep.as_ref() else {
        return Ok(());
    };
    if sweep.get("type").and_then(Value::as_str) != Some("adaptive_search") {
        return Ok(());
    }
    let mut adaptive_phases: Vec<String> = Vec::new();
    // `benchmark.phases` is the oracle spelling; `benchmark.profiling` and
    // `benchmark.warmup` are the native split spellings of the same list, and
    // the three are mutually exclusive (`normalize` refuses a mix).
    for key in ["phases", "profiling", "warmup"] {
        let Some(value) = document
            .benchmark
            .captured
            .iter()
            .find(|(name, _)| name.as_str() == key)
            .map(|(_, value)| value)
        else {
            continue;
        };
        let items: &[ConfigYamlValue] = match value.as_sequence() {
            Some(items) => items,
            None => std::slice::from_ref(value),
        };
        for phase in items {
            // A declared block is only an adaptive loop when it lowers to
            // *enabled*. Lowering drops a disabled block
            // (`canonical_options/phase.rs` `.filter(|adaptive| adaptive.enabled)`),
            // so a disabled block beside an outer `adaptive_search` is a
            // legitimate configuration. Snake case wins over the alias, as in
            // the oracle's `_lower_adaptive_scale_block`.
            let declared = phase
                .get("adaptive_scale")
                .or_else(|| phase.get("adaptiveScale"))
                .is_some_and(adaptive_scale_lowers_enabled);
            if declared {
                adaptive_phases.push(
                    phase
                        .get("name")
                        .and_then(ConfigYamlValue::as_str)
                        .map_or_else(|| key.to_owned(), str::to_owned),
                );
            }
        }
    }
    if adaptive_phases.is_empty() {
        return Ok(());
    }
    bail!(
        "adaptive_search sweeps cannot be combined with adaptive_scale phases: {}. \
         Use either the outer adaptive_search sweep or per-phase adaptive_scale, not both.",
        adaptive_phases.join(", ")
    )
}

/// Whether an authored `adaptive_scale` value lowers to an *enabled* adaptive
/// loop, mirroring the oracle's `_lower_adaptive_scale_block` plus
/// `_parse_enabled` (ai-dynamo/aiperf @ a56e9873):
///
/// - `null` never lowers a toggle, so it is falsy;
/// - a mapping lowers `_parse_enabled(block.get("enabled"))`, so a missing or
///   `null` `enabled` is *enabled*;
/// - any other value is the toggle itself (`adaptive_scale: false`).
///
/// A toggle the oracle cannot parse (`"t"`, `0`, `"maybe"`, a sequence) makes
/// the oracle raise, so it counts as enabled here: the document is refused
/// either way. The oracle's string set is deliberately narrower than the
/// typed decode's pydantic-lax bool (`lax_str_as_bool` also takes `t/f/y/n`);
/// widening it would accept documents the oracle refuses.
fn adaptive_scale_lowers_enabled(adaptive_scale: &ConfigYamlValue) -> bool {
    if adaptive_scale.is_null() {
        return false;
    }
    let toggle = if adaptive_scale.is_object() {
        match adaptive_scale.get("enabled") {
            Some(enabled) => enabled,
            None => return true,
        }
    } else {
        adaptive_scale
    };
    oracle_parse_enabled(toggle) != Some(false)
}

/// The oracle's `_parse_enabled`: `None` is true, a bool is itself, and a
/// string is matched case-insensitively after trimming against
/// `true/yes/on/1` and `false/no/off/0`. `None` here means the oracle raises
/// "adaptive_scale.enabled must be a boolean".
fn oracle_parse_enabled(toggle: &ConfigYamlValue) -> Option<bool> {
    if toggle.is_null() {
        return Some(true);
    }
    if let Some(enabled) = toggle.as_bool() {
        return Some(enabled);
    }
    match toggle.as_str()?.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Some(true),
        "false" | "no" | "off" | "0" => Some(false),
        _ => None,
    }
}

/// `serde_path_to_error`'s field-tracking wrapper adds a deep, heavily
/// monomorphized call chain around `ConfigV2Document`'s large struct tree; in
/// an unoptimized (dev/test) build this has been observed to exceed a
/// thread's default stack even for a shallow authored document, because the
/// depth that matters is the *type* tree's, not the JSON's. Run it on a
/// dedicated thread with a generous stack — paid only on this rare failure
/// path, never on every parse — so it never depends on the caller's stack,
/// which may be a test-harness thread with a small default.
pub fn decode_config_v2_document_tracked(normalized: &ConfigYamlValue) -> Result<ConfigV2Document> {
    const DECODE_STACK_BYTES: usize = 32 * 1024 * 1024;
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .stack_size(DECODE_STACK_BYTES)
            .spawn_scoped(scope, || {
                serde_path_to_error::deserialize(TreeDeserializer::new(normalized))
                    .map_err(crate::resolve::config::diagnostics::ConfigV2DocumentDecodeError::from)
            })
            .context("spawn Config-v2 document decode thread")?;
        handle
            .join()
            .map_err(|_panic| anyhow::anyhow!("Config-v2 document decode thread panicked"))?
            .map_err(Into::into)
    })
}

/// Result-dependent exploration remains a typed envelope until native execution
/// starts a supervised planner session; it is never passed through as YAML.
#[derive(ConfigDecodeKeys, Clone, Debug, Deserialize, Serialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConfigSweep {
    AdaptiveSearch(ConfigAdaptiveSearch),
}

#[derive(ConfigDecodeKeys, Clone, Debug, Deserialize, Serialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigAdaptiveSearch {
    #[serde(default = "default_search_planner")]
    pub planner: String,
    #[serde(rename = "maxIterations", alias = "max_iterations")]
    pub max_iterations: u32,
    #[serde(
        default = "default_search_initial_points",
        rename = "nInitialPoints",
        alias = "n_initial_points"
    )]
    pub n_initial_points: u32,
    #[serde(default, rename = "randomSeed", alias = "random_seed")]
    pub random_seed: Option<u64>,
    #[serde(
        default = "default_plateau_window",
        rename = "plateauWindow",
        alias = "plateau_window"
    )]
    pub plateau_window: u32,
    #[serde(
        default = "default_plateau_threshold",
        rename = "plateauThreshold",
        alias = "plateau_threshold"
    )]
    pub plateau_threshold: f64,
    #[serde(
        default = "default_improvement_patience",
        rename = "improvementPatience",
        alias = "improvement_patience"
    )]
    pub improvement_patience: u32,
    #[serde(default, rename = "optunaSampler", alias = "optuna_sampler")]
    pub optuna_sampler: Option<String>,
    #[serde(default, rename = "optunaAcquisition", alias = "optuna_acquisition")]
    pub optuna_acquisition: Option<String>,
    #[serde(
        default = "default_optuna_terminator",
        rename = "optunaTerminator",
        alias = "optuna_terminator"
    )]
    pub optuna_terminator: String,
    #[serde(
        default = "default_sweep_cooldown",
        rename = "cooldownSeconds",
        alias = "cooldown_seconds"
    )]
    pub cooldown_seconds: f64,
    #[serde(default, rename = "postProcess", alias = "post_process")]
    pub post_process: Option<ConfigPostProcess>,
    #[serde(default, rename = "recipeName", alias = "recipe_name")]
    pub recipe_name: Option<String>,
    #[serde(
        default = "default_monotonic_stability_trials",
        rename = "monotonicStabilityTrials",
        alias = "monotonic_stability_trials"
    )]
    pub monotonic_stability_trials: u32,
    #[serde(default, rename = "slaReplicates", alias = "sla_replicates")]
    pub sla_replicates: u32,
    #[serde(
        default = "default_sla_precision",
        rename = "slaPrecision",
        alias = "sla_precision"
    )]
    pub sla_precision: String,
    #[serde(default, rename = "slaWarmupSeconds", alias = "sla_warmup_seconds")]
    pub sla_warmup_seconds: Option<f64>,
    #[serde(rename = "searchSpace", alias = "search_space")]
    pub search_space: Vec<ConfigAdaptiveDimension>,
    pub objectives: Vec<ConfigAdaptiveObjective>,
    #[serde(default, rename = "outcomeConstraints", alias = "outcome_constraints")]
    pub outcome_constraints: Vec<ConfigOutcomeConstraint>,
    #[serde(default, rename = "slaFilters", alias = "sla_filters")]
    pub sla_filters: Vec<SlaFilter>,
    #[serde(default, rename = "slaTiers", alias = "sla_tiers")]
    pub sla_tiers: Vec<ConfigSearchTier>,
    #[serde(
        default = "default_search_pooling",
        rename = "objectivePooling",
        alias = "objective_pooling"
    )]
    pub objective_pooling: String,
    #[serde(
        default = "default_constraint_mode",
        rename = "constraintMode",
        alias = "constraint_mode"
    )]
    pub constraint_mode: String,
}

pub fn default_search_planner() -> String {
    "bayesian".to_owned()
}

pub const fn default_search_initial_points() -> u32 {
    5
}

pub fn default_search_pooling() -> String {
    "mean".to_owned()
}

pub const fn default_plateau_window() -> u32 {
    8
}

pub const fn default_plateau_threshold() -> f64 {
    0.01
}

pub const fn default_improvement_patience() -> u32 {
    10
}

pub fn default_optuna_terminator() -> String {
    "none".to_owned()
}

pub fn default_constraint_mode() -> String {
    "penalty".to_owned()
}

pub enum CooldownBound {
    MultiRun,
    Duration,
}

pub fn cooldown_duration(
    seconds: f64,
    name: &str,
    bound: CooldownBound,
) -> Result<std::time::Duration> {
    let (maximum, upper_bound) = match bound {
        CooldownBound::MultiRun => (std::time::Duration::from_secs(86_400), "86400"),
        CooldownBound::Duration => (
            std::time::Duration::from_nanos(i64::MAX as u64),
            "9223372036.854775807",
        ),
    };
    let diagnostic = || {
        format!(
            "{name} must be finite and within the supported duration range [0, {upper_bound}] seconds (got {seconds:?})"
        )
    };
    ensure!(
        seconds.is_finite() && seconds >= 0.0 && seconds <= maximum.as_secs_f64(),
        "{}",
        diagnostic()
    );
    let duration = std::time::Duration::try_from_secs_f64(seconds).with_context(diagnostic)?;
    ensure!(duration <= maximum, "{}", diagnostic());
    ensure!(
        std::time::Instant::now().checked_add(duration).is_some(),
        "{name} exceeds the remaining representable monotonic deadline range, bounded by [0, {upper_bound}] seconds (got {seconds:?})"
    );
    Ok(duration)
}

pub const fn default_sweep_cooldown() -> f64 {
    0.0
}

pub const fn default_monotonic_stability_trials() -> u32 {
    2
}

pub fn default_sla_precision() -> String {
    "normal".to_owned()
}

#[derive(ConfigDecodeKeys, Clone, Debug, Deserialize, Serialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigPostProcess {
    pub handler: String,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
    #[serde(rename = "outputFilename", alias = "output_filename")]
    pub output_filename: String,
}

pub fn validate_config_post_process(owner: &str, post_process: &ConfigPostProcess) -> Result<()> {
    ensure!(
        !post_process.handler.trim().is_empty(),
        "{owner} postProcess handler must not be empty"
    );
    ensure!(
        !post_process.output_filename.is_empty(),
        "{owner} postProcess outputFilename must not be empty"
    );
    ensure!(
        !post_process.output_filename.contains('/') && !post_process.output_filename.contains('\\'),
        "{owner} postProcess outputFilename must be filename-only with no path separators"
    );
    ensure!(
        !post_process.output_filename.contains('\0'),
        "{owner} postProcess outputFilename must not contain NUL bytes"
    );
    ensure!(
        post_process.output_filename.ends_with(".json"),
        "{owner} postProcess outputFilename must end in .json"
    );
    let stem = &post_process.output_filename[..post_process.output_filename.len() - ".json".len()];
    ensure!(
        !stem.is_empty() && !stem.chars().all(|character| character == '.'),
        "{owner} postProcess outputFilename must have a non-dot stem before .json"
    );
    Ok(())
}

#[derive(ConfigDecodeKeys, Clone, Debug, Deserialize, Serialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigAdaptiveDimension {
    #[serde(deserialize_with = "deserialize_search_path")]
    pub path: String,
    #[serde(default = "default_search_kind")]
    pub kind: String,
    pub lo: f64,
    pub hi: f64,
    #[serde(default = "default_search_prior")]
    pub prior: String,
}

pub fn deserialize_search_path<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let path = String::deserialize(deserializer)?;
    Ok(normalize_search_path(&path).to_owned())
}

pub fn default_search_prior() -> String {
    "uniform".to_owned()
}

pub fn default_search_kind() -> String {
    "real".to_owned()
}

#[derive(ConfigDecodeKeys, Clone, Debug, Deserialize, Serialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigAdaptiveObjective {
    pub metric: String,
    #[serde(default = "default_search_stat")]
    pub stat: String,
    pub direction: String,
    #[serde(default)]
    pub threshold: Option<f64>,
}

#[derive(ConfigDecodeKeys, Clone, Debug, Deserialize, Serialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigOutcomeConstraint {
    pub metric: String,
    pub op: String,
    pub bound: f64,
}

pub fn default_search_stat() -> String {
    "avg".to_owned()
}

impl ConfigAdaptiveObjective {
    pub fn key(&self) -> String {
        format!("{}:{}", self.metric, self.stat)
    }
}

#[derive(ConfigDecodeKeys, Clone, Debug, Deserialize, Serialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigSearchTier {
    pub label: String,
    pub filters: Vec<SlaFilter>,
    #[serde(default, rename = "orderingRank", alias = "ordering_rank")]
    pub ordering_rank: Option<u32>,
}

pub fn search_sla_key(filter: &SlaFilter) -> String {
    format!(
        "sla:{}:{}:{}:{}",
        filter.metric_tag, filter.stat, filter.op, filter.threshold
    )
}

pub fn parse_search_dimension(authored: &str) -> Result<ConfigAdaptiveDimension> {
    let authored_repr = aiperf_core::cpython_compat::repr::python_repr_str(authored);
    let parts = authored.split(':').collect::<Vec<_>>();
    ensure!(
        matches!(parts.len(), 2 | 3),
        "--search-space {authored_repr} must use PATH:LO,HI[:KIND]"
    );
    let path = parts[0];
    ensure!(!path.is_empty(), "--search-space path must not be empty");
    let (lo, hi) = parts[1]
        .split_once(',')
        .with_context(|| format!("--search-space {authored_repr} must use PATH:LO,HI[:KIND]"))?;
    let lo = lo
        .parse::<f64>()
        .with_context(|| format!("--search-space {authored_repr} has an invalid lower bound"))?;
    let hi = hi
        .parse::<f64>()
        .with_context(|| format!("--search-space {authored_repr} has an invalid upper bound"))?;
    let kind = parts.get(2).copied().unwrap_or("real");
    ensure!(
        matches!(kind, "int" | "real"),
        "--search-space kind must be int or real"
    );
    if hi <= lo {
        bail!(
            "--search-space {authored_repr}: hi ({}) must be > lo ({}).",
            aiperf_core::cpython_compat::repr::float_str(hi),
            aiperf_core::cpython_compat::repr::float_str(lo)
        );
    }
    ensure!(
        lo.is_finite() && hi.is_finite(),
        "--search-space {authored_repr}: lo/hi must be finite, got {}.",
        aiperf_core::cpython_compat::repr::float_str(if !lo.is_finite() { lo } else { hi })
    );
    let normalized_path = normalize_search_path(path);
    let dimension = ConfigAdaptiveDimension {
        path: normalized_path.to_owned(),
        kind: kind.to_owned(),
        lo,
        hi,
        prior: "uniform".to_owned(),
    };
    crate::resolve::config::sweep::validate_search_space_path(normalized_path)
        .map_err(|error| anyhow::anyhow!("--search-space {authored_repr}: {error:#}"))?;
    crate::resolve::config::sweep::validate_search_space_dimension(&dimension)
        .map_err(|error| anyhow::anyhow!("--search-space {authored_repr}: {error:#}"))?;
    Ok(dimension)
}

pub fn parse_search_sla(authored: &str, owner: &str) -> Result<SlaFilter> {
    let parts = authored.split(':').collect::<Vec<_>>();
    ensure!(
        parts.len() == 4,
        "{owner} {authored:?} must use METRIC:STAT:OP:THRESHOLD"
    );
    ensure!(!parts[0].is_empty(), "{owner} metric must not be empty");
    ensure!(
        matches!(
            parts[1],
            "avg"
                | "min"
                | "max"
                | "p1"
                | "p5"
                | "p10"
                | "p25"
                | "p50"
                | "p75"
                | "p90"
                | "p95"
                | "p99"
        ),
        "{owner} stat must be one of avg, min, max, p1, p5, p10, p25, p50, p75, p90, p95, p99"
    );
    ensure!(
        matches!(parts[2], "lt" | "le" | "gt" | "ge"),
        "{owner} op must be one of lt, le, gt, ge"
    );
    let threshold = parts[3]
        .parse::<f64>()
        .with_context(|| format!("{owner} threshold must be a finite number"))?;
    ensure!(threshold.is_finite(), "{owner} threshold must be finite");
    Ok(SlaFilter {
        metric_tag: parts[0].to_owned(),
        stat: parts[1].to_owned(),
        op: parts[2].to_owned(),
        threshold,
    })
}

pub fn parse_search_tiers(values: &[String]) -> Result<Vec<ConfigSearchTier>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }
    ensure!(
        (2..=10).contains(&values.len()),
        "--search-sla-tier requires between 2 and 10 tiers"
    );
    let mut labels = std::collections::BTreeSet::new();
    values
        .iter()
        .enumerate()
        .map(|(index, authored)| {
            ensure!(
                !authored.trim().is_empty(),
                "--search-sla-tier value must not be empty"
            );
            let first = authored.split(',').next().unwrap_or_default();
            let (label, filters) = if first.matches(':').count() == 3 {
                (format!("tier_{}", index + 1), authored.as_str())
            } else {
                let (label, filters) = authored
                    .split_once(':')
                    .with_context(|| format!("--search-sla-tier {authored:?} has no filters"))?;
                (label.to_owned(), filters)
            };
            ensure!(
                !label.trim().is_empty() && labels.insert(label.clone()),
                "--search-sla-tier labels must be non-empty and unique"
            );
            let filters = filters
                .split(',')
                .map(|filter| parse_search_sla(filter.trim(), "--search-sla-tier"))
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                !filters.is_empty(),
                "--search-sla-tier must contain at least one filter"
            );
            Ok(ConfigSearchTier {
                label,
                filters,
                ordering_rank: None,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_envelope_guidance_describes_the_current_contract() {
        let flat = ConfigYamlValue::Mapping(vec![(
            "model".into(),
            ConfigYamlValue::Json(Value::String("m".into())),
        )]);
        let error = reject_flat_legacy_shape(&flat).unwrap_err().to_string();
        assert_eq!(
            error,
            "Config-v2 requires a benchmark envelope: top-level keys [model] belong under \
             `benchmark:` (schemaVersion defaults to \"2.0\"); Python aiperf auto-nests these \
             keys with a deprecation warning, but native AIPerf requires explicit nesting; \
             see docs/tutorials/yaml-config.md"
        );
        let nested = ConfigYamlValue::Mapping(vec![("benchmark".into(), flat)]);
        assert!(reject_flat_legacy_shape(&nested).is_ok());
    }

    /// The phase body shared by the fixtures below. `adaptive_scale` is
    /// appended by the fixture that declares it.
    const PHASE: &str = r#"  phases:
    - name: profiling
      type: concurrency
      concurrency: 8
      duration: 12.0
"#;

    const ADAPTIVE_SCALE_BLOCK: &str = r#"      adaptive_scale:
        enabled: true
        control_variable: concurrency
        min_concurrency: 1
        assessment_period: 1.0
        min_completed_requests: 1
        sustain_duration: 1.0
        strategy:
          type: ramp_until_fail
          step_policy: sla_margin
          base_step: 3
          max_step_multiplier: 1
      sla:
        request_latency:
          p95:
            le: 100
        goodput:
          avg:
            ge: 0.1
"#;

    const ADAPTIVE_SEARCH_SWEEP: &str = r#"sweep:
  type: adaptive_search
  planner: bayesian
  search_space:
    - {path: concurrency, lo: 1, hi: 16, kind: int}
  objectives:
    - {metric: output_token_throughput, stat: avg, direction: maximize}
  max_iterations: 20
"#;

    const NESTED_LOOP_MESSAGE: &str =
        "adaptive_search sweeps cannot be combined with adaptive_scale phases: profiling";

    const GRID_SWEEP: &str = r#"sweep:
  type: grid
  parameters:
    phases.profiling.concurrency: [1, 2]
"#;

    fn document(phase: &str, sweep: &str) -> String {
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: mock-model\n\
             \x20 endpoint:\n\
             \x20   url: http://127.0.0.1:8000\n\
             \x20 dataset:\n\
             \x20   type: synthetic\n\
             \x20   entries: 10\n\
             \x20   prompts:\n\
             \x20     isl: 16\n\
             \x20     osl: 8\n\
             {phase}{sweep}"
        )
    }

    fn decode(source: &str) -> Result<()> {
        let tree = crate::resolve::config::analysis::parse_config_v2_tree(source)?;
        deserialize_config_v2_document(tree).map(|_| ())
    }

    /// The published contract (`aiperf-config.schema.json`)
    /// declares `schemaVersion` with `default: "2.0"` and requires only
    /// `benchmark`; the oracle's `AIPerfConfig.schema_version` defaults to
    /// `"2.0"` too. A document that omits the key is therefore valid and must
    /// decode, with the default applied. A required field refused it with
    /// `missing field \`schemaVersion\``.
    #[test]
    fn a_document_without_schema_version_defaults_to_2_0() {
        let source = document(PHASE, "").replacen("schemaVersion: \"2.0\"\n", "", 1);
        let tree = crate::resolve::config::analysis::parse_config_v2_tree(&source).expect("parse");
        let document = deserialize_config_v2_document(tree.clone()).expect(
            "an omitted schemaVersion is valid: the contract and the oracle default it to \"2.0\"",
        );
        assert_eq!(document.0.schema_version, "2.0");
        crate::resolve::config::normalize::parse_config_v2_normalized(tree)
            .expect("the defaulted document must normalize its benchmark too");
    }

    #[test]
    fn an_authored_unsupported_schema_version_is_refused() {
        let source =
            document(PHASE, "").replacen("schemaVersion: \"2.0\"", "schemaVersion: \"1.0\"", 1);
        let tree = crate::resolve::config::analysis::parse_config_v2_tree(&source).expect("parse");
        let error = crate::resolve::config::normalize::parse_config_v2_normalized(tree)
            .expect_err("defaulting an omission must not replace an authored version");
        assert!(
            format!("{error:#}").contains("Config-v2 requires schemaVersion: \"2.0\""),
            "unexpected error: {error:#}"
        );
    }

    /// An `adaptive_search` sweep beside a phase that declares
    /// `adaptive_scale` is a nested adaptive loop. The oracle refuses it in
    /// `AIPerfConfig.validate_adaptive_search_not_nested_with_adaptive_scale`,
    /// which `validate_config_file` runs through `load_config`; the native
    /// document decode applies the same rule, so `config validate` and
    /// `config expand` refuse a document `profile` also refuses (pinned ai-dynamo/aiperf @ a56e9873).
    #[test]
    fn adaptive_search_beside_an_adaptive_scale_phase_is_refused() {
        let phase = format!("{PHASE}{ADAPTIVE_SCALE_BLOCK}");
        let error = decode(&document(&phase, ADAPTIVE_SEARCH_SWEEP))
            .expect_err("an adaptive_search sweep beside adaptive_scale must be refused");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains(
                "adaptive_search sweeps cannot be combined with adaptive_scale phases: profiling"
            ),
            "unexpected message: {rendered}"
        );
    }

    /// A block that omits `enabled` is *enabled*: the oracle's
    /// `_parse_enabled(None)` returns `True` (`adaptive_scale_phase.py`) and the typed decode defaults it with `default_true` (pinned ai-dynamo/aiperf @ a56e9873).
    /// A negation-dropping rewrite of the predicate flips exactly this row
    /// while every `enabled: true` fixture stays green.
    #[test]
    fn adaptive_search_beside_an_adaptive_scale_without_enabled_is_refused() {
        let implicit = ADAPTIVE_SCALE_BLOCK.replacen("        enabled: true\n", "", 1);
        assert!(
            !implicit.contains("enabled"),
            "the fixture must omit enabled"
        );
        let phase = format!("{PHASE}{implicit}");
        let error = decode(&document(&phase, ADAPTIVE_SEARCH_SWEEP))
            .expect_err("an adaptive_scale block without enabled is enabled and must be refused");
        assert!(
            format!("{error:#}").contains(NESTED_LOOP_MESSAGE),
            "unexpected message: {error:#}"
        );
    }

    /// The camelCase `adaptiveScale` spelling declares the same loop
    /// (the oracle's `_lower_adaptive_scale_block` reads either key).
    #[test]
    fn adaptive_search_beside_an_adaptive_scale_alias_phase_is_refused() {
        let aliased = ADAPTIVE_SCALE_BLOCK.replacen("adaptive_scale:", "adaptiveScale:", 1);
        assert!(
            !aliased.contains("adaptive_scale"),
            "the fixture must use the alias"
        );
        let phase = format!("{PHASE}{aliased}");
        let error = decode(&document(&phase, ADAPTIVE_SEARCH_SWEEP))
            .expect_err("an adaptiveScale phase beside adaptive_search must be refused");
        assert!(
            format!("{error:#}").contains(NESTED_LOOP_MESSAGE),
            "unexpected message: {error:#}"
        );
    }

    /// A *disabled* `adaptive_scale` block nests nothing: lowering drops it
    /// (`.filter(|adaptive| adaptive.enabled)`) and the oracle parses
    /// `enabled` into a boolean, so an outer `adaptive_search` beside it is a
    /// legitimate configuration. Refusing it would refuse a document both
    /// implementations run.
    #[test]
    fn adaptive_search_beside_a_disabled_adaptive_scale_is_accepted() {
        for spelling in ["false", "\"false\"", "\"no\"", "\"off\"", "\"0\""] {
            let disabled =
                ADAPTIVE_SCALE_BLOCK.replacen("enabled: true", &format!("enabled: {spelling}"), 1);
            assert_ne!(
                disabled, ADAPTIVE_SCALE_BLOCK,
                "the fixture must actually be disabled for this test to mean anything"
            );
            let phase = format!("{PHASE}{disabled}");
            decode(&document(&phase, ADAPTIVE_SEARCH_SWEEP)).unwrap_or_else(|error| {
                panic!("enabled: {spelling} is a disabled block, so it nests nothing: {error:#}")
            });
        }
    }

    /// An *enabled* block nests an adaptive loop however `enabled` is
    /// spelled, including an omitted `enabled` (the field defaults to true).
    #[test]
    fn adaptive_search_beside_an_enabled_adaptive_scale_is_refused() {
        let omitted = ADAPTIVE_SCALE_BLOCK.replacen("        enabled: true\n", "", 1);
        assert_ne!(
            omitted, ADAPTIVE_SCALE_BLOCK,
            "the fixture must actually omit `enabled` for this test to mean anything"
        );
        let cases = [
            ("enabled: true", ADAPTIVE_SCALE_BLOCK.to_owned()),
            (
                "enabled: \"true\"",
                ADAPTIVE_SCALE_BLOCK.replacen("enabled: true", "enabled: \"true\"", 1),
            ),
            ("omitted `enabled` (defaults to true)", omitted),
        ];
        for (label, block) in cases {
            let phase = format!("{PHASE}{block}");
            let error = decode(&document(&phase, ADAPTIVE_SEARCH_SWEEP)).expect_err(&format!(
                "{label} nests an adaptive loop and must be refused"
            ));
            let rendered = format!("{error:#}");
            assert!(
                rendered.contains(
                    "adaptive_search sweeps cannot be combined with adaptive_scale phases: profiling"
                ),
                "unexpected message for {label}: {rendered}"
            );
        }
    }

    /// The oracle's `_parse_enabled` (`adaptive_scale_phase.py`) lowers the string spellings `"false"/"no"/"off"/"0"` to a
    /// false toggle, and the typed decode's pydantic-lax bool accepts them
    /// too, so such a block nests no adaptive loop. Reading `enabled` as a
    /// JSON bool only refused these documents with the nested-loop message (pinned ai-dynamo/aiperf @ a56e9873).
    #[test]
    fn adaptive_search_beside_a_string_disabled_adaptive_scale_is_accepted() {
        for spelling in ["\"false\"", "\"no\"", "\" Off \"", "\"0\""] {
            let disabled =
                ADAPTIVE_SCALE_BLOCK.replacen("enabled: true", &format!("enabled: {spelling}"), 1);
            assert_ne!(
                disabled, ADAPTIVE_SCALE_BLOCK,
                "the fixture must be rewritten"
            );
            let phase = format!("{PHASE}{disabled}");
            if let Err(error) = decode(&document(&phase, ADAPTIVE_SEARCH_SWEEP)) {
                panic!("enabled: {spelling} does not nest an adaptive loop: {error:#}");
            }
        }
    }

    /// A non-mapping `adaptive_scale` is the toggle itself in the oracle's
    /// `_lower_adaptive_scale_block` (`adaptive_scale_phase.py`), so `adaptive_scale: false` lowers to a false toggle and is
    /// not a nested loop. This seam must not misreport it as one; whether the
    /// later typed phase decode accepts the scalar shorthand is that
    /// decoder's contract, not this rule's (pinned ai-dynamo/aiperf @ a56e9873).
    #[test]
    fn adaptive_search_beside_a_scalar_false_adaptive_scale_is_not_a_nested_loop() {
        for toggle in ["false", "\"off\""] {
            let phase = format!("{PHASE}      adaptive_scale: {toggle}\n");
            if let Err(error) = decode(&document(&phase, ADAPTIVE_SEARCH_SWEEP)) {
                panic!("adaptive_scale: {toggle} does not nest an adaptive loop: {error:#}");
            }
        }
    }

    /// A toggle the oracle cannot parse makes it raise, so the document is
    /// refused there; this seam must refuse it too rather than widen to the
    /// typed decode's pydantic-lax set (`"f"`/`"n"`) or numbers.
    #[test]
    fn adaptive_search_beside_an_unparseable_adaptive_scale_toggle_is_refused() {
        for spelling in ["\"f\"", "\"n\"", "0", "\"maybe\""] {
            let toggled =
                ADAPTIVE_SCALE_BLOCK.replacen("enabled: true", &format!("enabled: {spelling}"), 1);
            assert_ne!(
                toggled, ADAPTIVE_SCALE_BLOCK,
                "the fixture must be rewritten"
            );
            let phase = format!("{PHASE}{toggled}");
            let error = decode(&document(&phase, ADAPTIVE_SEARCH_SWEEP))
                .expect_err("an unparseable enabled toggle must be refused");
            assert!(
                format!("{error:#}").contains(NESTED_LOOP_MESSAGE),
                "enabled: {spelling}: unexpected message: {error:#}"
            );
        }
    }

    /// The same sweep without the `adaptive_scale` block is a legitimate
    /// adaptive search and must keep decoding.
    #[test]
    fn adaptive_search_without_adaptive_scale_is_accepted() {
        decode(&document(PHASE, ADAPTIVE_SEARCH_SWEEP))
            .expect("an adaptive_search sweep without adaptive_scale is accepted");
    }

    /// A static sweep beside an `adaptive_scale` phase is a supported
    /// configuration (`profile` runs it), so the new rule must not touch it.
    #[test]
    fn static_sweep_beside_an_adaptive_scale_phase_is_accepted() {
        let phase = format!("{PHASE}{ADAPTIVE_SCALE_BLOCK}");
        decode(&document(&phase, GRID_SWEEP))
            .expect("a static sweep beside adaptive_scale is accepted");
    }
}
