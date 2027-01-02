// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 source analysis: the bounded source read, the authoring-tree
//! parse, multi-run/plot/adaptive-search decode and the sweep classification
//! `config validate` and `profile` share.

use crate::resolve::config::document::{
    ConfigAdaptiveSearch, ConfigMultiRun, ConfigMultiRunCapture, ConfigSweep,
};
use crate::resolve::config::materialize::{
    materialize_config_v2_partial_with_presence, materialize_config_v2_resolved_source,
    materialize_config_v2_resolved_static_coordinates_with_design,
};
use crate::resolve::config::render::{
    parse_config_v2_resolved_source_at_coordinate, render_config_v2_templates_at_coordinate,
    substitute_config_v2_environment,
};
use crate::resolve::config::sampling::{
    is_scalar_json, parse_sampling_sweep, parse_static_sweep_controls,
};
use crate::resolve::config::sweep::{adaptive_search_init_request, derive_sha256_seed_63bit};
use crate::resolve::config::yaml_guard::guard_config_v2_yaml_source;
use crate::resolve::options::config::values::read_bounded_regular_file;
use crate::resolve::options::config::yaml_value::{ConfigYamlValue, TreeDeserializer, lax_bool};
use crate::resolve::options::producer_records::{is_producing, observe_inline_records};
use aiperf_core::config::model::phase::SlaFilter;
use aiperf_core::planner_protocol::{Dimension, InitRequest, ObservationSchema};
use aiperf_core::protocol::runner_v2::RunRequestV2;
use anyhow::Context;
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub fn parse_config_v2_tree(text: &str) -> Result<ConfigYamlValue> {
    let text = guard_config_v2_yaml_source(text)?;
    let document =
        serde_yaml::from_str::<ConfigYamlValue>(text).context("parse Config-v2 YAML source")?;
    observe_producer_authoring(&document);
    document.normalize(&mut Vec::new())
}

/// The authored Config-v2 tree, or `None` when its guard or decode fails.
///
/// [`parse_config_v2_tree`] collapses guard, deserialization and normalization
/// failures into one `Err`. This structural-preflight variant skips guard and
/// deserialization failures, including malformed YAML, duplicate mapping keys
/// and non-finite numbers. The caller applies the generation-time YAML and
/// empty-document guards separately; any remaining decode failure retains the
/// launch step's typed diagnostic. A normalization failure from the 64-bit
/// value-domain rule propagates so it cannot silently disable every structural
/// check.
pub fn parse_config_v2_tree_if_yaml(text: &str) -> Result<Option<ConfigYamlValue>> {
    let Ok(text) = guard_config_v2_yaml_source(text) else {
        return Ok(None);
    };
    let Ok(document) = serde_yaml::from_str::<ConfigYamlValue>(text) else {
        return Ok(None);
    };
    observe_producer_authoring(&document);
    document.normalize(&mut Vec::new()).map(Some)
}

/// Parse Config-v2 YAML this process re-emitted after rendering.
///
/// The merge/value tag check is skipped: `serde_yaml::to_string` writes a
/// `"="` or `"<<"` string in plain style, which libyaml re-tags as the YAML 1.1
/// value/merge tag, so the authored-source check would refuse a value the
/// authored source quoted. The anchor policy still applies.
pub fn parse_config_v2_rendered_tree(text: &str) -> Result<ConfigYamlValue> {
    let text = crate::resolve::config::yaml_guard::guard_config_v2_rendered_yaml_source(text)?;
    let document = serde_yaml::from_str::<ConfigYamlValue>(text)
        .context("parse rendered Config-v2 YAML source")?;
    observe_producer_authoring(&document);
    document.normalize(&mut Vec::new())
}

/// Observe the actual parsed tree before normalization, rendering or decoding
/// can report a records-derived key/value. Local profile and sweeps do not opt
/// into this guard; no filename-only peek or inspection Value owns these bytes.
pub fn observe_producer_authoring(tree: &ConfigYamlValue) {
    if !is_producing() {
        return;
    }
    let envelope = match tree.get("kind").and_then(ConfigYamlValue::as_str) {
        Some("AIPerfJob") => tree.get("spec"),
        Some(_) => None,
        None => Some(tree),
    };
    let Some(envelope) = envelope else {
        return;
    };
    if envelope.get("sweep").is_some_and(|sweep| !sweep.is_null()) {
        return;
    }
    let inline = envelope.get("benchmark").is_some_and(|benchmark| {
        let has_records = |dataset: &ConfigYamlValue| {
            dataset
                .get("records")
                .is_some_and(|records| !records.is_null())
        };
        benchmark.get("dataset").is_some_and(has_records)
            || benchmark
                .get("datasets")
                .and_then(ConfigYamlValue::as_sequence)
                .is_some_and(|datasets| datasets.iter().any(has_records))
    });
    observe_inline_records(envelope.get("inlineRecords").is_some() || inline);
}

/// Decode the envelope `multiRun` section from the same fully-rendered source
/// the benchmark tree is decoded from (environment and jinja expansion at the
/// root coordinate), so profile compilation can merge it with the CLI
/// multi-run flags. The typed envelope decode already validates the section;
/// this surfaces it.
pub fn decode_config_v2_multi_run_tree(
    document: &ConfigYamlValue,
) -> Result<Option<ConfigMultiRun>> {
    let Some(value) = document
        .get("multiRun")
        .or_else(|| document.get("multi_run"))
    else {
        return Ok(None);
    };
    let capture: ConfigMultiRunCapture =
        ConfigMultiRunCapture::deserialize(TreeDeserializer::new(value))
            .context("decode Config-v2 multiRun")?;
    Ok(Some(capture.into_multi_run("multiRun")?))
}

/// The envelope `plot:` decode outcome: the resolved envelope plus the
/// `benchmark.artifacts.autoPlot` tri-state the plot-implies-auto-plot rule
/// consults (oracle `_plot_implies_auto_plot`). The tri-state is a document
/// peek because the canonical `Artifacts.auto_plot` is a plain bool with no
/// "unset" state.
pub struct ConfigV2PlotDecision {
    pub envelope: Option<crate::resolve::config::plot::ConfigPlotEnvelope>,
    pub authored_auto_plot: Option<bool>,
}

/// Decode the envelope `plot:` section from the same fully-rendered source
/// the benchmark tree is decoded from (see [`decode_config_v2_multi_run_tree`]).
/// Form A (a path string) resolves against the authoring config's directory;
/// Form B (an inline mapping) decodes typed. `noSweepTable` needs no decode:
/// the document schema admits it for Kubernetes CR parity and the native CLI
/// has no sweep table for it to suppress.
pub fn decode_config_v2_plot(
    text: &str,
    source_dir: Option<&std::path::Path>,
) -> Result<ConfigV2PlotDecision> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let text = guard_config_v2_yaml_source(text)?;
        let rendered = render_config_v2_templates_at_coordinate(text, None)?;
        let document =
            parse_config_v2_rendered_tree(&rendered).context("normalize Config-v2 YAML source")?;
        decode_config_v2_plot_tree(&document, source_dir)
    })
}

pub fn decode_config_v2_plot_tree(
    document: &ConfigYamlValue,
    source_dir: Option<&std::path::Path>,
) -> Result<ConfigV2PlotDecision> {
    // The authored tri-state and the typed `benchmark.artifacts` decode must
    // use the same pydantic-lax bool coercion, regardless of which side runs
    // first. Then every authored false accepted by the typed bool also
    // suppresses the plot implication. An invalid value still yields `None`
    // at this peek, indistinguishable from an omitted value until the typed
    // decode rejects it with the leaf-precise diagnostic. The shared helper
    // keeps this hand read aligned with that typed rule instead of adding a
    // second boolean vocabulary.
    let authored_auto_plot = document
        .get("benchmark")
        .and_then(|benchmark| benchmark.get("artifacts"))
        .and_then(|artifacts| {
            artifacts
                .get("autoPlot")
                .or_else(|| artifacts.get("auto_plot"))
        })
        .and_then(lax_bool);
    let envelope = match document.get("plot") {
        None | Some(ConfigYamlValue::Json(Value::Null)) => None,
        Some(ConfigYamlValue::Json(Value::String(path))) => Some(
            crate::resolve::config::plot::load_plot_envelope_from_path(path, source_dir)?,
        ),
        Some(mapping @ ConfigYamlValue::Mapping(_)) => Some(
            crate::resolve::config::plot::ConfigPlotEnvelope::from_tree(mapping)
                .context("decode Config-v2 plot")?,
        ),
        Some(other) => bail!(
            "plot: must be null, a path string, or an inline mapping; got {}",
            crate::resolve::config::plot::yaml_tree_kind(other)
        ),
    };
    Ok(ConfigV2PlotDecision {
        envelope,
        authored_auto_plot,
    })
}

pub fn decode_adaptive_search(sweep: Option<&Value>) -> Result<Option<ConfigAdaptiveSearch>> {
    let Some(sweep) = sweep else {
        return Ok(None);
    };
    if sweep.get("type").and_then(Value::as_str) != Some("adaptive_search") {
        validate_and_classify_config_v2_sweep(sweep)?;
        return Ok(None);
    }
    let mut node = crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
        sweep.clone(),
    );
    // Decode the payload directly: serde's internally-tagged enum derive
    // would buffer the section through `Content`, whose typed reads stay
    // strict — the tree decode keeps the envelope's scalar leaves
    // pydantic-lax like every other Config-v2 leaf. The tag key is stripped
    // exactly as the internally-tagged machinery strips it before the
    // payload decode.
    let _tag = node.mapping_remove("type");
    let search: ConfigAdaptiveSearch =
        crate::resolve::options::config::yaml_value::decode_tree(&node)
            .context("decode Config-v2 adaptive_search sweep")?;
    ConfigSweep::AdaptiveSearch(search.clone()).validate()?;
    Ok(Some(search))
}

/// The result of one bounded Config-v2 read.  Public command owners must use
/// this rather than reopening a path for sweep classification after the
/// benchmark has already been materialized.
pub struct ConfigV2Analysis {
    pub request: RunRequestV2,
    pub has_sweep: bool,
    pub requests_adaptive_search: bool,
    pub resolved_source: String,
}

impl ConfigV2Analysis {
    /// Materialize finite coordinates from the same environment-expanded read.
    pub fn static_coordinates(&self) -> Result<Vec<RunRequestV2>> {
        materialize_config_v2_resolved_static_coordinates_with_design(
            &self.resolved_source,
            false,
            None,
        )
        .map(|materialization| materialization.requests)
    }
}

/// The native adaptive-search control-plane contract derived from one
/// Config-v2 source. Kubernetes consumers receive only this typed protocol
/// description, never a second YAML interpretation of the sweep declaration.
pub struct AdaptiveSearchDescriptor {
    /// Validated authoring that produced the helper contract. Proposal
    /// materialization consumes the SLA knobs from this same declaration.
    pub search: ConfigAdaptiveSearch,
    pub init: InitRequest,
    pub max_iterations: u32,
    pub seed_was_explicit: bool,
    /// The authored planner name, before the tier count resolves it to a wire
    /// planner. Retained so a run-level diagnostic can name what the user
    /// wrote, and so the Kubernetes controller can warn once per sweep without
    /// re-deriving it from the artifact projection.
    pub authored_planner: String,
    /// The declared `slaTiers` count. Two or more select the multi-tier planner.
    pub tier_count: usize,
    /// Oracle-shaped `search_history.json` `config` projection of the authored
    /// sweep (mirroring `_build_config_block` in the pinned oracle's
    /// `aiperf.exporters.search_history`).
    pub search_history_config: serde_json::Value,
    /// The authored recipe name the oracle records at the payload's top level.
    pub recipe_name: Option<String>,
}

/// Project the authored adaptive-search sweep into the `search_history.json`
/// `config` shape, mirroring the oracle exporter's `_build_config_block` (pinned ai-dynamo/aiperf @ 62510dc2b):
/// the config-level
/// planner name, objectives with the UPPERCASE `OptimizationDirection.name`,
/// outcome constraints, budget/patience knobs, search-space dimensions, and
/// SLA filters. A multi-tier search adds the `tiers` extension exactly as the
/// oracle does; the sibling `tier_results`/`tier_metadata` blocks are planner
/// state the exporter replays from the recorded trajectory
/// (`aiperf::sweep::search_history_tiers`), not config.
pub fn search_history_config_block(search: &ConfigAdaptiveSearch) -> serde_json::Value {
    let sla_filter_json = |filter: &SlaFilter| {
        serde_json::json!({
            "metric_tag": filter.metric_tag,
            "stat": filter.stat,
            "op": filter.op,
            "threshold": filter.threshold,
        })
    };
    let mut config = serde_json::json!({
        "planner": search.planner,
        "objectives": search
            .objectives
            .iter()
            .map(|objective| serde_json::json!({
                "metric": objective.metric,
                "stat": objective.stat,
                "direction": objective.direction.to_uppercase(),
                "threshold": objective.threshold,
            }))
            .collect::<Vec<_>>(),
        "outcome_constraints": search
            .outcome_constraints
            .iter()
            .map(|constraint| serde_json::json!({
                "metric": constraint.metric,
                "op": constraint.op,
                "bound": constraint.bound,
            }))
            .collect::<Vec<_>>(),
        "max_iterations": search.max_iterations,
        "n_initial_points": search.n_initial_points,
        "random_seed": search.random_seed,
        "improvement_patience": search.improvement_patience,
        "plateau_window": search.plateau_window,
        "plateau_threshold": search.plateau_threshold,
        "search_space": search
            .search_space
            .iter()
            .map(|dimension| serde_json::json!({
                "path": dimension.path,
                "lo": dimension.lo,
                "hi": dimension.hi,
                "kind": dimension.kind,
            }))
            .collect::<Vec<_>>(),
        "sla_filters": search
            .sla_filters
            .iter()
            .map(&sla_filter_json)
            .collect::<Vec<_>>(),
    });
    // The oracle gates the `tiers` extension on the *resolved* planner
    // (`_is_multi_tier(planner)` in its `search_history` exporter), not on the
    // authored name, while `config.planner` above stays the authored name
    // (`_build_config_block` emits `str(cfg.planner)`). Two or more `slaTiers`
    // are what select the multi-tier planner, so the tier count is what gates
    // the extension.
    if !search.sla_tiers.is_empty() {
        config["tiers"] = serde_json::json!(
            search
                .sla_tiers
                .iter()
                .map(|tier| serde_json::json!({
                    "label": tier.label,
                    "filters": tier.filters.iter().map(&sla_filter_json).collect::<Vec<_>>(),
                }))
                .collect::<Vec<_>>()
        );
    }
    config
}

/// Resolve the native adaptive planner descriptor through the same canonical
/// Config-v2 materializer as local profile. Environment expansion happens once
/// before both the benchmark and the planner declaration are decoded.
pub fn adaptive_search_descriptor(text: &str) -> Result<AdaptiveSearchDescriptor> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let source = substitute_config_v2_environment(text)?;
        adaptive_search_descriptor_from_resolved_source(&source)
    })
}

/// Domain separation for [`derived_adaptive_planner_seed`]'s digest.
const ADAPTIVE_PLANNER_SEED_DOMAIN: &str = "aiperf.adaptive-planner-seed.v1";

/// The planner seed of an adaptive search that authors no `randomSeed`.
///
/// It is derived, never drawn: [`derive_sha256_seed_63bit`] over a domain
/// label and the canonical JSON of the search's seedless planner contract —
/// the resolved wire planner, its policy values, the search-space dimensions
/// and the observation schema, which is the contract a local journal persists
/// and a resume compares. The same declared search therefore explores the same
/// proposal stream on every invocation, and changing anything the planner sees
/// selects a different one; budget, cooldown and presentation fields do not
/// participate. An authored `randomSeed` always wins, a resumed local search
/// keeps the seed its journal persisted, and a Kubernetes controller replaces
/// this value with its sweep-UID seed.
///
/// # Errors
///
/// Fails when the declaration does not lower into the planner protocol.
pub fn derived_adaptive_planner_seed(search: &ConfigAdaptiveSearch) -> Result<u64> {
    #[derive(Serialize)]
    struct SeedlessPlannerContract<'a> {
        planner: &'a str,
        planner_config: &'a BTreeMap<String, Value>,
        dimensions: &'a [Dimension],
        observation_schema: &'a ObservationSchema,
    }

    // The placeholder seed is not part of the hashed contract.
    let init = adaptive_search_init_request(search, 0)?;
    let contract = serde_json::to_string(&SeedlessPlannerContract {
        planner: &init.planner,
        planner_config: &init.planner_config,
        dimensions: &init.dimensions,
        observation_schema: &init.observation_schema,
    })
    .context("encode the adaptive planner contract for its derived seed")?;
    Ok(derive_sha256_seed_63bit(&format!(
        "{ADAPTIVE_PLANNER_SEED_DOMAIN}:{contract}"
    )))
}

pub fn adaptive_search_descriptor_from_resolved_source(
    source: &str,
) -> Result<AdaptiveSearchDescriptor> {
    let document = parse_config_v2_tree(source)?;
    let search = decode_adaptive_search(
        document
            .get("sweep")
            .map(ConfigYamlValue::to_plain_value)
            .transpose()?
            .as_ref(),
    )?
    .context("Config-v2 source does not declare an adaptive_search sweep")?;
    let seed_was_explicit = search.random_seed.is_some();
    // An unauthored seed is a pure function of the declared search; a
    // Kubernetes controller that keys the seed on its own authority replaces
    // it (`seed_was_explicit` is false).
    let seed = match search.random_seed {
        Some(seed) => seed,
        None => derived_adaptive_planner_seed(&search)?,
    };
    Ok(AdaptiveSearchDescriptor {
        init: adaptive_search_init_request(&search, seed)?,
        max_iterations: search.max_iterations,
        seed_was_explicit,
        authored_planner: search.planner.clone(),
        tier_count: search.sla_tiers.len(),
        search_history_config: search_history_config_block(&search),
        recipe_name: search.recipe_name.clone(),
        search,
    })
}

/// Read a Config-v2 document once, materialize its benchmark through the
/// canonical plan, and classify its sweep declaration from those same bytes.
pub fn analyze_config_v2_path(path: &std::path::Path) -> Result<ConfigV2Analysis> {
    let text = read_config_v2_bounded(path)?;
    decode_config_v2_plot(&text, path.parent())
        .with_context(|| format!("parse Config-v2 YAML {}", path.display()))?;
    analyze_config_v2_source(&text)
        .with_context(|| format!("analyze Config-v2 YAML {}", path.display()))
}

/// The `--show-env` composition result.
///
/// [`render_show_env`](crate::resolve::options::config::env::render_show_env) prints
/// the *resolved* value of every overlay field, so a credential-named
/// environment reference reaches it as its secret. The scope that records
/// those credentials closes when this composition returns, so the snapshot
/// travels with the result and the renderer scrubs its output with it.
pub struct ConfigV2ShowEnvAnalysis {
    pub request: RunRequestV2,
    pub presence: crate::resolve::options::config::env::ConfigEnvPresence,
    pub document: ConfigYamlValue,
    /// The fallback variables whose field the rendered base coordinate's own
    /// YAML authors; see
    /// [`PartialCanonicalPlan::yaml_authored_environment_fallbacks`](crate::resolve::options::canonical_plan::PartialCanonicalPlan::yaml_authored_environment_fallbacks).
    pub yaml_authored_fallbacks: BTreeSet<&'static str>,
    /// Credentials recorded while substituting this source's environment
    /// references and credential-keyed document leaves.
    pub secrets: crate::resolve::options::config::template::SecretSnapshot,
}

/// `--show-env` support: materializes the base coordinate the same way
/// [`analyze_config_v2_path`] does, but also returns the Config-v2 env
/// overlay presence records and the parsed YAML document so the caller can
/// render per-field precedence (`cli|env:VAR|yaml:file|default`).
pub fn analyze_config_v2_path_for_show_env(
    path: &std::path::Path,
) -> Result<ConfigV2ShowEnvAnalysis> {
    let text = read_config_v2_bounded(path)?;
    decode_config_v2_plot(&text, path.parent())
        .with_context(|| format!("parse Config-v2 YAML {}", path.display()))?;
    analyze_config_v2_source_for_show_env(&text)
}

/// `--show-env` support for an already-read Config-v2 YAML text.
///
/// [`resolved_source_for_show_env`] requires an *already-substituted* source, so
/// every `--show-env` caller must run exactly this composition: substitute the
/// environment placeholders, parse the substituted text, then resolve it. It
/// lives here rather than at each call site because a caller that skipped the
/// substitution still compiled and silently rejected documents that
/// `config validate --show-env` accepted.
pub fn analyze_config_v2_source_for_show_env(text: &str) -> Result<ConfigV2ShowEnvAnalysis> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let source = substitute_config_v2_environment(text)?;
        let document = parse_config_v2_tree(&source)?;
        let (request, presence) = resolved_source_for_show_env(&source)?;
        // The YAML layer the replay judges comes from the rendered partial, not
        // from `document`, whose templates are still unrendered.
        let yaml_authored_fallbacks =
            crate::resolve::options::canonical_plan::PartialCanonicalPlan::from_config_v2(
                parse_config_v2_resolved_source_at_coordinate(&source, None)?,
            )
            .yaml_authored_environment_fallbacks();
        Ok(ConfigV2ShowEnvAnalysis {
            request,
            presence,
            document,
            yaml_authored_fallbacks,
            // Captured inside the scope: `with_secret_scrubbing` discards the
            // record on drop and only scrubs the returned *error*. Recording
            // itself is the shared error-scrub policy, so it keeps that
            // policy's floor: a credential shorter than
            // `MIN_SCRUBBED_SECRET_CHARS` (4) is never recorded and therefore
            // renders verbatim here, exactly as it would in an error message.
            secrets: crate::resolve::options::config::template::SecretSnapshot::capture(),
        })
    })
}

/// `--show-env` support shared by [`analyze_config_v2_path_for_show_env`] and
/// `aiperf config expand --show-env`: materializes one already-substituted
/// Config-v2 YAML source through the same plan construction and
/// [`crate::resolve::options::config::env::apply_config_env_overlays`] injection site as
/// [`materialize_config_v2_resolved_source`], but returns the overlay
/// presence records alongside the resolved request instead of discarding
/// them.
pub fn resolved_source_for_show_env(
    source: &str,
) -> Result<(
    RunRequestV2,
    crate::resolve::options::config::env::ConfigEnvPresence,
)> {
    let partial = parse_config_v2_resolved_source_at_coordinate(source, None)?;
    materialize_config_v2_partial_with_presence(partial)
}

pub fn analyze_config_v2_source(text: &str) -> Result<ConfigV2Analysis> {
    // Capture environment expansion once so benchmark materialization and
    // sweep classification cannot observe different ambient process state.
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let source = substitute_config_v2_environment(text)?;
        let request = materialize_config_v2_resolved_source(&source)?;
        // Archive provenance must describe the run the execution child receives,
        // not the pre-wire plan: protocol v2 materializes an absent datasets field
        // as [] for dataset_streams-only runs before the child checks provenance.
        let wire = serde_json::to_vec(&request).context("encode canonical Config-v2 request")?;
        let request = aiperf_core::protocol::runner_v2::decode_run_request_v2(&wire)
            .context("decode canonical Config-v2 request")?;
        let value = parse_config_v2_tree(&source)?;
        let Some(sweep) = value.get("sweep") else {
            return Ok(ConfigV2Analysis {
                request,
                has_sweep: false,
                requests_adaptive_search: false,
                resolved_source: source,
            });
        };
        Ok(ConfigV2Analysis {
            request,
            has_sweep: true,
            requests_adaptive_search: validate_and_classify_config_v2_sweep(
                &sweep.to_plain_value()?,
            )?,
            resolved_source: source,
        })
    })
}

pub fn validate_and_classify_config_v2_sweep(authored: &Value) -> Result<bool> {
    let sweep = authored.as_object().context("sweep: must be a mapping")?;
    let type_name = sweep
        .get("type")
        .and_then(Value::as_str)
        .context("sweep.type: must be a string")?;
    if type_name != "adaptive_search" {
        ensure!(
            matches!(
                type_name,
                "grid" | "zip" | "scenarios" | "sobol" | "latin_hypercube"
            ),
            "unknown sweep type {type_name:?}"
        );
        // The oracle's sweep models are `extra="forbid"`: `_SweepBase` plus
        // `_GridSweepBase` in the oracle's sweep config module declare
        // exactly these keys, and `GridSweep`/`ZipSweep`/`ScenarioSweep` add
        // `parameters` or `runs`. Without the allow-list a misspelled control
        // (`slaFilter`, `iterationOrderr`) is silently accepted and ignored —
        // the same silent-drop failure this row exists to close.
        let allowed = match type_name {
            "scenarios" => Some(
                &[
                    "type",
                    "runs",
                    "cooldown_seconds",
                    "cooldownSeconds",
                    "sla_filters",
                    "slaFilters",
                    "post_process",
                    "postProcess",
                    "recipe_name",
                    "recipeName",
                    "iteration_order",
                    "iterationOrder",
                    "same_seed",
                    "sameSeed",
                ][..],
            ),
            "grid" | "zip" => Some(
                &[
                    "type",
                    "parameters",
                    "cooldown_seconds",
                    "cooldownSeconds",
                    "sla_filters",
                    "slaFilters",
                    "post_process",
                    "postProcess",
                    "recipe_name",
                    "recipeName",
                    "iteration_order",
                    "iterationOrder",
                    "same_seed",
                    "sameSeed",
                ][..],
            ),
            // The QMC sweeps keep their own allow-list in
            // `parse_sampling_sweep`, which also admits the sampling fields.
            _ => None,
        };
        if let Some(allowed) = allowed {
            for key in sweep.keys() {
                ensure!(
                    allowed.contains(&key.as_str()),
                    "{type_name} sweep: unknown field {key:?}"
                );
            }
        }
        if type_name == "scenarios" {
            let runs = sweep
                .get("runs")
                .and_then(Value::as_array)
                .context("scenario sweep requires runs")?;
            ensure!(!runs.is_empty(), "scenario sweep runs must not be empty");
            let mut names = BTreeSet::new();
            for (index, run) in runs.iter().enumerate() {
                let run = run
                    .as_object()
                    .with_context(|| format!("scenario sweep run {index}: must be a mapping"))?;
                for key in run.keys() {
                    ensure!(
                        matches!(key.as_str(), "name" | "variables" | "benchmark" | "values"),
                        "scenario sweep run {index}: unknown field {key:?}"
                    );
                }
                if let Some(name) = run.get("name") {
                    let name = name.as_str().with_context(|| {
                        format!("scenario sweep run {index}: name must be a string")
                    })?;
                    ensure!(
                        !name.contains('/')
                            && !name.contains('\\')
                            && !name.contains("..")
                            && !name.chars().all(|character| character == '.'),
                        "scenario sweep run name {name:?} is path-unsafe"
                    );
                    ensure!(
                        names.insert(name.to_owned()),
                        "scenario sweep runs must have unique names; duplicate {name:?}"
                    );
                }
                // A present-but-null `values:` is absent, as the oracle's
                // `scenario.get("values")` reads it; only a real mapping is
                // validated.
                if let Some(values) = run.get("values").filter(|values| !values.is_null()) {
                    let values = values.as_object().with_context(|| {
                        format!("scenario sweep run {index}: values must be a mapping")
                    })?;
                    for (path, value) in values {
                        ensure!(
                            is_scalar_json(value),
                            "scenario sweep run {index}: value {path:?} must be a scalar"
                        );
                    }
                }
            }
            // Scenario sweeps inherit the same `_SweepBase` control block as
            // grid and zip, including the aggregation-time `slaFilters`.
            parse_static_sweep_controls(authored, "sweep")?;
            return Ok(false);
        }
        if matches!(type_name, "sobol" | "latin_hypercube") {
            parse_sampling_sweep(authored)?;
            return Ok(false);
        }
        // Grid and zip inherit the oracle's `_SweepBase` control block, so
        // validate it here too: `aiperf config validate` must reject the same
        // malformed `slaFilters`/`cooldownSeconds`/`iterationOrder` that
        // `aiperf profile` will refuse, instead of accepting the block and
        // dropping it at aggregation time.
        parse_static_sweep_controls(authored, "sweep")?;
        let parameters = sweep
            .get("parameters")
            .context("static sweep requires parameters")?
            .as_object()
            .context("static sweep parameters: must be a mapping")?;
        ensure!(
            !parameters.is_empty(),
            "static sweep parameters must not be empty"
        );
        for (path, values) in parameters {
            ensure!(
                values.is_array(),
                "static sweep parameter {path:?}: must be an array"
            );
            ensure!(
                values.as_array().is_some_and(|values| !values.is_empty()),
                "static sweep parameter {path:?}: must not be empty"
            );
        }
        return Ok(false);
    }
    let unknown = sweep
        .keys()
        .filter(|key| {
            !matches!(
                key.as_str(),
                "type"
                    | "planner"
                    | "search_space"
                    | "searchSpace"
                    | "objectives"
                    | "max_iterations"
                    | "maxIterations"
                    | "n_initial_points"
                    | "nInitialPoints"
                    | "random_seed"
                    | "randomSeed"
                    | "plateau_window"
                    | "plateauWindow"
                    | "plateau_threshold"
                    | "plateauThreshold"
                    | "improvement_patience"
                    | "improvementPatience"
                    | "optuna_sampler"
                    | "optunaSampler"
                    | "optuna_acquisition"
                    | "optunaAcquisition"
                    | "optuna_terminator"
                    | "optunaTerminator"
                    | "cooldown_seconds"
                    | "cooldownSeconds"
                    | "post_process"
                    | "postProcess"
                    | "recipe_name"
                    | "recipeName"
                    | "monotonic_stability_trials"
                    | "monotonicStabilityTrials"
                    | "sla_replicates"
                    | "slaReplicates"
                    | "sla_precision"
                    | "slaPrecision"
                    | "sla_warmup_seconds"
                    | "slaWarmupSeconds"
                    | "outcome_constraints"
                    | "outcomeConstraints"
                    | "sla_filters"
                    | "slaFilters"
                    | "sla_tiers"
                    | "slaTiers"
                    | "objective_pooling"
                    | "objectivePooling"
                    | "constraint_mode"
                    | "constraintMode"
            )
        })
        .collect::<Vec<_>>();
    let mut errors = Vec::new();
    if !unknown.is_empty() {
        errors.push(format!("adaptive_search unknown field(s): {unknown:?}"));
    }
    if !sweep.contains_key("search_space") && !sweep.contains_key("searchSpace") {
        errors.push("adaptive_search requires searchSpace".to_owned());
    }
    if !sweep.contains_key("max_iterations") && !sweep.contains_key("maxIterations") {
        errors.push("adaptive_search requires max_iterations".to_owned());
    }
    let max_iterations = sweep
        .get("max_iterations")
        .or_else(|| sweep.get("maxIterations"))
        .and_then(Value::as_i64);
    let n_initial_points = sweep
        .get("n_initial_points")
        .or_else(|| sweep.get("nInitialPoints"))
        .and_then(Value::as_i64)
        .unwrap_or(5);
    if let Some(max_iterations) = max_iterations
        && n_initial_points > max_iterations
    {
        errors.push(format!(
            "adaptive_search n_initial_points ({n_initial_points}) exceeds max_iterations ({max_iterations})"
        ));
    }
    ensure!(errors.is_empty(), "{}", errors.join("\n"));
    // Decode the payload directly (tag stripped, as the internally-tagged
    // machinery would): the enum derive's `Content` buffering would keep the
    // payload's scalar reads strict instead of pydantic-lax.
    let mut node = crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
        authored.clone(),
    );
    let _tag = node.mapping_remove("type");
    let search: ConfigAdaptiveSearch =
        crate::resolve::options::config::yaml_value::decode_tree(&node)
            .context("decode Config-v2 adaptive_search sweep")?;
    ConfigSweep::AdaptiveSearch(search).validate()?;
    Ok(true)
}

pub fn read_config_v2_bounded(path: &std::path::Path) -> Result<String> {
    read_bounded_regular_file(path, "Config-v2")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_v2_scalar_aliases_resolve_to_the_anchored_value() {
        // Oracle: `_load_yaml_strict` resolves scalar anchors/aliases and
        // `_detect_cycles_or_depth` only rejects repeated container identity,
        // so a scalar alias reaches the config with the anchored value.
        let tree =
            parse_config_v2_tree("benchmark:\n  model: &m gpt-4\n  endpoint:\n    model: *m\n")
                .expect("a scalar alias resolves");
        assert_eq!(tree["benchmark"]["model"], "gpt-4");
        assert_eq!(tree["benchmark"]["endpoint"]["model"], "gpt-4");

        let sequence = parse_config_v2_tree("phases: [&p 1, *p]\n")
            .expect("a scalar alias in a sequence resolves");
        assert_eq!(sequence["phases"][0], 1);
        assert_eq!(sequence["phases"][1], 1);
    }

    #[test]
    fn config_v2_container_aliases_and_merge_keys_are_refused() {
        for source in [
            "a: &c [1, 2]\nb: *c\n",
            "a: &c {x: 1}\nb: [*c]\n",
            "benchmark:\n  <<: {model: gpt-4}\n",
        ] {
            let error = parse_config_v2_tree(source).expect_err("reject the container graph");
            assert!(
                format!("{error:#}").contains("Config-v2 YAML"),
                "{source:?}: {error:#}"
            );
        }
    }

    #[test]
    fn a_quoted_value_or_merge_tag_survives_the_render_round_trip() {
        // serde_yaml re-emits a "=" or "<<" string in plain style, which
        // libyaml then re-tags as the YAML 1.1 value/merge tag. The rendered
        // re-parse must not re-apply the authored-source check, or a config
        // that quoted these strings is refused as soon as a template or sweep
        // renders it.
        let source = concat!(
            "schemaVersion: \"2.0\"\n",
            "variables:\n  sep: \"=\"\n",
            "benchmark:\n  model: \"m{{ sep }}\"\n",
            "  endpoint:\n    url: http://localhost:8000\n",
            "    headers: {x-sep: \"=\", x-merge: \"<<\"}\n",
        );
        let rendered =
            crate::resolve::config::render::render_config_v2_templates_at_coordinate(source, None)
                .expect("render a quoted value tag");
        assert!(
            crate::resolve::config::yaml_guard::guard_config_v2_yaml_source(&rendered).is_err(),
            "serde_yaml must re-emit these strings in plain style for the test to bite: {rendered}"
        );
        parse_config_v2_rendered_tree(&rendered).expect("the rendered round trip is accepted");

        // The authored source still refuses an unquoted tag.
        assert!(parse_config_v2_tree("variables:\n  sep: =\n").is_err());
        assert!(parse_config_v2_tree("variables:\n  merge: <<\n").is_err());
    }

    #[test]
    fn a_multi_document_source_resets_anchors_between_documents() {
        // PyYAML's composer resets its anchor map at each document boundary, so
        // a name reused by a later document is not a duplicate. Only the
        // parser's single-document error should surface.
        let error = parse_config_v2_tree("a: &x 1\n---\nb: &x 2\n")
            .expect_err("a multi-document source is refused");
        assert!(
            !format!("{error:#}").contains("defined more than once"),
            "the anchor map must reset per document: {error:#}"
        );
    }

    use super::validate_and_classify_config_v2_sweep;
    use aiperf_core::planner_protocol::Dimension;
    use serde_json::json;

    fn adaptive_search_with_bounds(
        path: &str,
        lo: f64,
        hi: f64,
        kind: &str,
    ) -> Result<ConfigAdaptiveSearch> {
        decode_adaptive_search(Some(&json!({
            "type": "adaptive_search",
            "maxIterations": 6,
            "searchSpace": [{"path": path, "lo": lo, "hi": hi, "kind": kind}],
            "objectives": [{"metric": "output_token_throughput", "direction": "maximize"}],
        })))?
        .context("adaptive_search sweep decodes")
    }

    /// The static-sweep key allow-list mirrors the oracle's `extra="forbid"`
    /// sweep models, and must not reach the QMC sweeps, whose own allow-list
    /// lives in `parse_sampling_sweep` and admits the sampling fields.
    #[test]
    fn static_sweep_allow_list_rejects_unknown_keys_but_exempts_qmc() {
        let grid = json!({
            "type": "grid",
            "parameters": {"concurrency": [1, 2]},
            "slaFilter": [],
        });
        let error = validate_and_classify_config_v2_sweep(&grid)
            .expect_err("a misspelled control key must be refused");
        assert!(
            error.to_string().contains("unknown field \"slaFilter\""),
            "{error}"
        );

        let grid = json!({
            "type": "grid",
            "parameters": {"concurrency": [1, 2]},
            "slaFilters": [{
                "metric_tag": "request_latency", "stat": "p99", "op": "lt", "threshold": 1.0,
            }],
            "iterationOrder": "independent",
            "sameSeed": true,
            "cooldownSeconds": 1.5,
        });
        assert!(!validate_and_classify_config_v2_sweep(&grid).unwrap());

        let sobol = json!({
            "type": "sobol",
            "samples": 2,
            "seed": 7,
            "dimensions": [{"path": "concurrency", "lo": 1, "hi": 2, "kind": "int"}],
        });
        assert!(!validate_and_classify_config_v2_sweep(&sobol).unwrap());
    }

    #[test]
    fn adaptive_integer_bounds_outside_the_i64_domain_are_refused() {
        const UPPER_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0;
        for (path, lo, hi) in [
            // A single-ended overflow.
            ("phases.profiling.duration", 0.0, 1e20),
            // Both endpoints must not collapse onto each saturated endpoint.
            ("variables.integer", 1e20, 1e21),
            ("variables.integer", -1e21, -1e20),
            // 2^63 is not in the i64 domain even though i64::MAX as f64 equals it.
            ("variables.integer", 0.0, UPPER_EXCLUSIVE),
            (
                "variables.integer",
                UPPER_EXCLUSIVE,
                UPPER_EXCLUSIVE + 2048.0,
            ),
            (
                "variables.integer",
                -UPPER_EXCLUSIVE - 4096.0,
                -UPPER_EXCLUSIVE - 2048.0,
            ),
        ] {
            let error = adaptive_search_with_bounds(path, lo, hi, "int")
                .expect_err("an out-of-domain integer bound must fail validation");
            assert!(
                error
                    .to_string()
                    .contains("integer bounds must fit the signed 64-bit Config-v2 value domain"),
                "{path} ({lo}, {hi}): {error:#}"
            );
        }
    }

    #[test]
    fn adaptive_integer_i64_boundaries_survive_validation_and_lowering() {
        const UPPER_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0;
        for (lo, hi) in [
            (i64::MIN as f64, i64::MIN as f64 + 1024.0),
            (UPPER_EXCLUSIVE - 2048.0, UPPER_EXCLUSIVE - 1024.0),
            (0.0, 1.0),
        ] {
            let search = adaptive_search_with_bounds("variables.integer", lo, hi, "int")
                .expect("representable integer bounds remain accepted");
            let request = adaptive_search_init_request(&search, 7)
                .expect("validated integer bounds lower to the planner");
            assert_eq!(
                request.dimensions,
                vec![Dimension::Int {
                    path: "variables.integer".to_owned(),
                    lo: lo as i64,
                    hi: hi as i64,
                    log: false,
                }]
            );
        }

        // The signed-64-bit restriction belongs to integer dimensions only.
        let search = adaptive_search_with_bounds("variables.real", 0.0, 1e20, "real")
            .expect("real dimensions retain their finite f64 domain");
        let request = adaptive_search_init_request(&search, 7)
            .expect("validated real bounds lower to the planner");
        assert_eq!(
            request.dimensions,
            vec![Dimension::Float {
                path: "variables.real".to_owned(),
                lo: 0.0,
                hi: 1e20,
                log: false,
            }]
        );
    }

    fn adaptive_source(sweep_extra: &str) -> String {
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: adaptive_search\n  planner: optuna\n  maxIterations: 6\n  nInitialPoints: 1\n  searchSpace:\n    - {{path: phases.profiling.concurrency, lo: 1, hi: 512, kind: int}}\n  objectives:\n    - {{metric: output_token_throughput, direction: maximize}}\n{sweep_extra}"
        )
    }

    /// An unauthored planner seed is derived from the declared planner
    /// contract, never drawn: two resolutions of one declaration agree, a
    /// changed contract selects a different stream, a field the planner never
    /// sees does not, and the value stays in the signed 63-bit range every
    /// seed consumer accepts. An authored seed is carried verbatim.
    #[test]
    fn an_unauthored_adaptive_planner_seed_is_a_function_of_the_planner_contract() {
        let descriptor = |extra: &str| {
            adaptive_search_descriptor_from_resolved_source(&adaptive_source(extra))
                .expect("adaptive descriptor")
        };
        let first = descriptor("");
        let again = descriptor("");
        assert!(!first.seed_was_explicit);
        assert_eq!(first.init.seed, again.init.seed, "the derivation is stable");
        assert!(first.init.seed < 1_u64 << 63, "{}", first.init.seed);
        let search = decode_adaptive_search(
            parse_config_v2_tree(&adaptive_source(""))
                .expect("adaptive source parses")
                .get("sweep")
                .map(ConfigYamlValue::to_plain_value)
                .transpose()
                .expect("plain sweep value")
                .as_ref(),
        )
        .expect("adaptive search decodes")
        .expect("adaptive search present");
        assert_eq!(
            derived_adaptive_planner_seed(&search).expect("derived seed"),
            first.init.seed,
            "the descriptor and a local search derive the same seed"
        );

        let budget_only = descriptor("  cooldownSeconds: 3.0\n");
        assert_eq!(
            budget_only.init.seed, first.init.seed,
            "a field outside the planner contract does not move the seed"
        );
        let wider_space = adaptive_search_descriptor_from_resolved_source(
            &adaptive_source("").replace("hi: 512", "hi: 1024"),
        )
        .expect("adaptive descriptor");
        assert_ne!(
            wider_space.init.seed, first.init.seed,
            "a different search space selects a different stream"
        );
        let other_objective = adaptive_search_descriptor_from_resolved_source(
            &adaptive_source("").replace("direction: maximize", "direction: minimize"),
        )
        .expect("adaptive descriptor");
        assert_ne!(other_objective.init.seed, first.init.seed);

        let authored = descriptor("  randomSeed: 23\n");
        assert!(authored.seed_was_explicit);
        assert_eq!(
            authored.init.seed, 23,
            "an authored seed is carried verbatim"
        );
    }
}
