// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 materialization: resolved source, static coordinates, scenario
//! sweeps and adaptive suggestions into closed `RunRequestV2`s.

use crate::resolve::config::analysis::{
    adaptive_search_descriptor_from_resolved_source, decode_config_v2_multi_run_tree,
    parse_config_v2_rendered_tree, parse_config_v2_tree, validate_and_classify_config_v2_sweep,
};
use crate::resolve::config::render::{
    parse_config_v2_partial_source, parse_config_v2_partial_source_scoped_with,
    render_config_v2_template_text, substitute_config_v2_environment,
};
use crate::resolve::config::sampling::{
    JsonDecimal, MaterializedSamplingSweep, SamplingDesign, SamplingDesignProvenance,
    SamplingDimension, SamplingEngine, SamplingSweep, is_finite_json_number, is_scalar_json,
    parse_sampling_sweep, resolve_static_sweep_parameter_path,
};
use crate::resolve::config::sweep::{
    StaticCoordinate, derive_static_variation_seed, derive_trial_seed,
};
use crate::resolve::config::yaml_guard::guard_config_v2_yaml_source;
use crate::resolve::options::canonical_plan::{
    CanonicalOverlay, EndpointOverlay, MetricsOverlay, PartialCanonicalPlan, PartialCanonicalRun,
    PreparedCanonicalRun,
};
use crate::resolve::options::config::values::normalize_http_url;
use crate::resolve::options::config::yaml_value::ConfigYamlValue;
use crate::resolve::planner::{QmcMaterialization, QmcMaterializationRequest, materialize_qmc};
use aiperf_core::config::authoring::value::AuthoredValue;
use aiperf_core::config::model::config::BenchmarkConfig;
use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::config::model::metrics::Metrics;
use aiperf_core::config::model::models::ModelItem;
use aiperf_core::config::model::run::VariationSpec;
use aiperf_core::config::model::speed_bench::moved_custom_format_message;
use aiperf_core::planner_protocol::Dimension;
#[cfg(any(test, feature = "test-util"))]
use aiperf_core::planner_protocol::qmc::{QmcGenerationMode, digest_rows};
use aiperf_core::planner_protocol::qmc::{QmcOptimization, QmcSampler};
use aiperf_core::protocol::runner_v2::RunRequestV2;
use anyhow::Context;
use anyhow::{Result, bail, ensure};
use serde_json::Value;
#[cfg(any(test, feature = "test-util"))]
use std::cell::RefCell;
#[cfg(any(test, feature = "test-util"))]
use std::collections::VecDeque;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Materialize Config-v2 source through the exact typed plan used by native
/// local profile. Kubernetes callers consume the resulting closed run only at
/// their private execution/config-map boundary; they never implement a second
/// resolver or default policy.
pub fn materialize_config_v2_source(text: &str) -> Result<RunRequestV2> {
    materialize_config_v2_source_with_cli_overlays(text, None, None, None)
}

/// Where an already-admitted records carrier re-enters the lossless tree.
/// The two points exist so the one canonical pipeline treats each carrier
/// phase exactly like the equivalent source: authored text renders exactly
/// once; resolved text is never re-rendered.
pub enum RecordsRestore<'a> {
    /// Restore into the parsed tree before template/environment rendering;
    /// the re-emitted source then crosses the normal pipeline, rendering the
    /// restored text exactly once. The input at this point is always
    /// machine-emitted authoring (templates are quoted scalars), so the
    /// pre-render parse cannot misread flow-position template syntax.
    BeforeRender {
        /// Restore authored records before rendering.
        restore: &'a dyn Fn(&mut ConfigYamlValue) -> Result<()>,
        /// Prove the rendered source association before canonical decoding.
        validate_rendered: &'a dyn Fn(&mut ConfigYamlValue) -> Result<()>,
    },
    /// Restore into the parsed tree after rendering, before provenance and
    /// the typed decode; the restored text is final data, never re-rendered.
    AfterRender(&'a dyn Fn(&mut ConfigYamlValue) -> Result<()>),
}

/// A boundary-owned transform of rendered authoring, before provenance and
/// typed decoding. It runs after records restoration under the same secret scope;
/// callers must confine their transformations to the fields they own.
pub type RenderedAuthoringTransform<'a> = dyn Fn(&mut ConfigYamlValue) -> Result<()> + 'a;

/// A deployment-owned derivation of a prepared run's effective worker-group
/// count.
///
/// The SLA probe mutation decides whether a run is controller-owned from its
/// worker-group count. A deployment that derives more groups than the run
/// authors — Kubernetes packs its worker total into pods and stamps that count
/// back after materialization — supplies this so the decision is made on the
/// topology the run will actually execute with, not only the authored one.
pub type EffectiveWorkerGroups<'a> =
    dyn Fn(&aiperf_core::config::model::BenchmarkRun) -> Result<u32> + 'a;

/// Render only global multi-run mechanics in the canonical source context.
/// Benchmark records and coordinate-dependent expressions remain traversal-free
/// context data; they still render at their own execution/materialization phase.
/// Set `expand_environment` only for authored input, never an already-resolved
/// envelope whose literal values may contain reference-looking text.
pub fn render_config_v2_multi_run_source(
    text: &str,
    expand_environment: bool,
) -> Result<ConfigYamlValue> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let text = guard_config_v2_yaml_source(text)?;
        let source = if expand_environment {
            substitute_config_v2_environment(text)?
        } else {
            text.to_owned()
        };
        let rendered = render_config_v2_template_text(source, None, None, true)?;
        parse_config_v2_rendered_tree(&rendered)
    })
}

/// Validate resolved multi-run mechanics with the canonical typed owner without
/// materializing an unrelated benchmark or adding resolved defaults to authoring.
pub fn validate_config_v2_multi_run_tree(document: &ConfigYamlValue) -> Result<()> {
    decode_config_v2_multi_run_tree(document).map(|_| ())
}

/// The single canonical source materializer with an optional phase-pinned
/// records restore, boundary-owned resolved normalization and ordinary explicit
/// CLI/artifact overlays. Authored expressions always render before normalization.
pub fn materialize_config_v2_source_with_records_and_cli_overlays(
    text: &str,
    restore: Option<&RecordsRestore>,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<RunRequestV2> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let partial =
            parse_config_v2_partial_source_scoped_with(text, None, true, restore, after_render)?;
        materialize_config_v2_partial_with_cli_overlays(partial, model, url, artifact_dir)
    })
}

/// [`materialize_config_v2_source_with_records_and_cli_overlays`] for source
/// whose Config-v2 environment references the caller already resolved.
///
/// The canonical renderer must not substitute a second time. A resolved value
/// is data: an environment value that legitimately contains `${...}` (for
/// example `MODEL='literal-${UNSET}'`) reaches the typed decode literally
/// instead of being reinterpreted as a template and refused, or silently
/// replaced with a different value. Exactly one resolution pass happens for
/// this source — the caller's.
pub fn materialize_config_v2_resolved_source_with_records_and_cli_overlays(
    text: &str,
    restore: Option<&RecordsRestore>,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<RunRequestV2> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let partial =
            parse_config_v2_partial_source_scoped_with(text, None, false, restore, after_render)?;
        materialize_config_v2_partial_with_cli_overlays(partial, model, url, artifact_dir)
    })
}

pub fn materialize_config_v2_resolved_source(text: &str) -> Result<RunRequestV2> {
    materialize_config_v2_resolved_source_with_cli_overlays(text, None, None, None, None)
}

/// One finite Config-v2 materialization and its optional QMC audit artifacts.
///
/// Kubernetes consumes this object as one immutable unit so an unseeded QMC
/// sweep cannot redraw coordinates between child construction and provenance
/// publication.
pub struct ConfigV2StaticMaterialization {
    pub requests: Vec<RunRequestV2>,
    pub sampling_design_json: Option<Vec<u8>>,
    pub provenance_json: Option<Vec<u8>>,
    pub design_digest: Option<String>,
    pub helper_identity: Option<String>,
}

/// Materialize every finite static coordinate and, for QMC, serialize the
/// canonical design and separate helper provenance from the same one-time draw.
pub fn materialize_config_v2_static_coordinates_with_design(
    text: &str,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<ConfigV2StaticMaterialization> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let source = substitute_config_v2_environment(text)?;
        materialize_config_v2_resolved_static_coordinates_with_design(&source, true, after_render)
    })
}

pub fn with_coordinate_warnings<T>(emit_warnings: bool, materialize: impl FnOnce() -> T) -> T {
    if emit_warnings {
        materialize()
    } else {
        // Admission diagnostics describe the base; sampling-design warnings
        // outside coordinate planning still describe the authored sweep.
        tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), materialize)
    }
}

#[derive(Clone, Default)]
struct BufferedWarnings(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

impl tracing::Subscriber for BufferedWarnings {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.level() == &tracing::Level::WARN
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        #[derive(Default)]
        struct Visitor(String);
        impl tracing::field::Visit for Visitor {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if !self.0.is_empty() {
                    self.0.push(' ');
                }
                let _ = write!(self.0, "{}={:?}", field.name(), value);
            }

            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                if !self.0.is_empty() {
                    self.0.push(' ');
                }
                let _ = write!(self.0, "{}={}", field.name(), value);
            }
        }
        let mut visitor = Visitor::default();
        event.record(&mut visitor);
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(visitor.0);
    }
}

/// Capture prepare-time warnings without displaying them. A refused preview
/// drops the buffer; a successful preview replays it after admission.
pub fn capture_coordinate_warnings<T>(materialize: impl FnOnce() -> T) -> (T, Vec<String>) {
    let warnings = BufferedWarnings::default();
    let result = tracing::subscriber::with_default(warnings.clone(), materialize);
    let messages = warnings
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .drain(..)
        .collect();
    (result, messages)
}

/// Replay captured warnings after the complete admission schedule succeeds.
pub fn emit_coordinate_warnings(warnings: Vec<String>) {
    for message in warnings {
        tracing::warn!("{message}");
    }
}

pub fn materialize_config_v2_resolved_static_coordinates_with_design(
    source: &str,
    emit_coordinate_warnings: bool,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<ConfigV2StaticMaterialization> {
    let document = parse_config_v2_tree(source)?;
    let Some(sweep) = document.get("sweep") else {
        return Ok(ConfigV2StaticMaterialization {
            requests: vec![materialize_config_v2_resolved_source_with_cli_overlays(
                source,
                None,
                None,
                None,
                after_render,
            )?],
            sampling_design_json: None,
            provenance_json: None,
            design_digest: None,
            helper_identity: None,
        });
    };
    let sweep_value = sweep.to_plain_value()?;
    ensure!(
        !validate_and_classify_config_v2_sweep(&sweep_value)?,
        "adaptive_search sweep coordinates require the native planner"
    );
    if sweep.get("type").and_then(ConfigYamlValue::as_str) == Some("scenarios") {
        // Scenario expansion removes the `sweep` envelope from each coordinate
        // document, so the coordinate cannot re-derive that it belongs to a
        // grouped run. Only that membership fact is known here: this document
        // is still unrendered, so `multiRun` mechanics — including
        // `setConsistentSeed` — must be resolved by the coordinate's own
        // render/transform/decode pipeline, never decoded from this tree.
        let sweep = sweep.clone();
        let requests = scenario_sweep_expansion(document, &sweep)?
            .into_iter()
            .enumerate()
            .map(|(index, coordinate)| {
                let source = serde_yaml::to_string(&coordinate.document)
                    .context("encode scenario Config-v2 document")?;
                let request = with_coordinate_warnings(emit_coordinate_warnings, || {
                    materialize_config_v2_resolved_source_with_cli_overlays_and_grouped_run(
                        &source,
                        None,
                        None,
                        None,
                        after_render,
                        true,
                    )
                })
                .with_context(|| {
                    format!(
                        "materialize sweep coordinate {index} ({})",
                        coordinate.label
                    )
                })?;
                attach_static_variation(request, index, coordinate.label, coordinate.values)
            })
            .collect::<Result<Vec<_>>>()?;
        return Ok(ConfigV2StaticMaterialization {
            requests,
            sampling_design_json: None,
            provenance_json: None,
            design_digest: None,
            helper_identity: None,
        });
    }
    let (coordinates, design) = if matches!(
        sweep.get("type").and_then(ConfigYamlValue::as_str),
        Some("sobol" | "latin_hypercube")
    ) {
        let materialization = sampling_sweep_materialization(&sweep_value)?;
        (materialization.coordinates, Some(materialization.design))
    } else {
        (static_sweep_coordinates(&sweep_value)?, None)
    };
    let requests = coordinates
        .iter()
        .enumerate()
        .map(|(index, coordinate)| {
            let request = with_coordinate_warnings(emit_coordinate_warnings, || {
                materialize_config_v2_resolved_source_at_coordinate(
                    source,
                    &coordinate.values,
                    after_render,
                )
            })
            .with_context(|| {
                format!(
                    "materialize sweep coordinate {index} ({})",
                    coordinate.label
                )
            })?;
            attach_static_variation(
                request,
                index,
                coordinate.label.clone(),
                coordinate.values.clone(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let sampling_design_json = design
        .as_ref()
        .map(serde_json::to_vec_pretty)
        .transpose()
        .context("encode QMC sampling design")?;
    let provenance_json = design
        .as_ref()
        .map(|design| serde_json::to_vec_pretty(&design.provenance))
        .transpose()
        .context("encode QMC sampling design provenance")?;
    Ok(ConfigV2StaticMaterialization {
        requests,
        sampling_design_json,
        provenance_json,
        design_digest: design
            .as_ref()
            .map(|design| design.provenance.digest.clone()),
        helper_identity: design.map(|design| design.provenance.build_identity),
    })
}

/// Re-materialize one coordinate an earlier
/// [`materialize_config_v2_static_coordinates_with_design`] call already
/// expanded, identified by the [`VariationSpec`] that call attached, without
/// expanding the sweep again.
///
/// `text` may differ from the source the coordinate was drawn from (a
/// re-encoded document, or the same document under a different environment
/// overlay policy), but it must declare the same sweep. Grid, zip, and QMC
/// coordinates are re-applied from the recorded `values`, so an unseeded
/// `sobol`/`latin_hypercube` sweep is never redrawn — a second draw would
/// pick a different cell — and the QMC helper is not spawned. Scenario
/// expansion is deterministic and document-only, so the scenario at the
/// recorded index is re-expanded. Coordinate warnings are suppressed: the
/// original expansion already emitted them.
pub fn rematerialize_config_v2_static_coordinate(
    text: &str,
    variation: &VariationSpec,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<RunRequestV2> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let source = substitute_config_v2_environment(text)?;
        rematerialize_config_v2_resolved_static_coordinate(&source, variation, after_render)
    })
}

/// Re-materialize a coordinate from a source whose Config-v2 environment
/// references the receiver already resolved. Literal reference-looking values
/// are data at this boundary and must not be expanded a second time.
pub fn rematerialize_config_v2_resolved_static_coordinate(
    text: &str,
    variation: &VariationSpec,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<RunRequestV2> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let document = parse_config_v2_tree(text)?;
        let sweep = document
            .get("sweep")
            .context("re-materializing a sweep coordinate requires a sweep declaration")?;
        let index = usize::try_from(variation.index)
            .context("sweep coordinate index exceeds the platform word size")?;
        let scenarios = sweep.get("type").and_then(ConfigYamlValue::as_str) == Some("scenarios");
        let materialized = if scenarios {
            let sweep = sweep.clone();
            let coordinate = scenario_sweep_expansion(document, &sweep)?
                .into_iter()
                .nth(index)
                .with_context(|| format!("scenario sweep has no coordinate {index}"))?;
            let source = serde_yaml::to_string(&coordinate.document)
                .context("encode scenario Config-v2 document")?;
            with_coordinate_warnings(false, || {
                materialize_config_v2_resolved_source_with_cli_overlays_and_grouped_run(
                    &source,
                    None,
                    None,
                    None,
                    after_render,
                    true,
                )
            })
        } else {
            with_coordinate_warnings(false, || {
                materialize_config_v2_resolved_source_at_coordinate(
                    text,
                    &variation.values,
                    after_render,
                )
            })
        };
        let request = materialized.with_context(|| {
            format!("materialize sweep coordinate {index} ({})", variation.label)
        })?;
        attach_static_variation(
            request,
            index,
            variation.label.clone(),
            variation.values.clone(),
        )
    })
}

/// Convenience for consumers that do not need QMC audit artifacts. The richer
/// materializer remains the single source of coordinates.
pub fn materialize_config_v2_static_coordinates(text: &str) -> Result<Vec<RunRequestV2>> {
    materialize_config_v2_static_coordinates_with_design(text, None)
        .map(|materialization| materialization.requests)
}

/// One Config-v2 preview variation paired with the exact runtime directory
/// identity used by static profile execution.
pub struct ConfigV2PreviewVariation {
    pub request: RunRequestV2,
    pub dir_name: String,
}

/// Pair already-materialized requests with runtime directory names without
/// preparing or sampling their source again.
pub fn config_v2_preview_from_requests(
    requests: Vec<RunRequestV2>,
) -> Vec<ConfigV2PreviewVariation> {
    config_v2_preview_with_directory_names(requests)
}

/// Materialize preview entries and retain runtime-owned directory naming,
/// including collision disambiguation for bool/string and sanitized values.
///
/// Per-coordinate warnings are silenced, matching `config validate`: that
/// surface materializes its coordinates through
/// `ConfigV2Analysis::static_coordinates`, which passes `false` for the same
/// reason. Admission diagnostics describe the base, so a preview must not
/// repeat a placeholder-model or proxy notice once per coordinate. `config
/// expand` still reports the base's own warnings from its base analysis, and a
/// document without a sweep materializes its sole base outside the coordinate
/// loop, so it keeps them.
pub fn materialize_config_v2_preview(text: &str) -> Result<Vec<ConfigV2PreviewVariation>> {
    let requests = crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let source = substitute_config_v2_environment(text)?;
        materialize_config_v2_resolved_static_coordinates_with_design(&source, false, None)
            .map(|materialization| materialization.requests)
    })?;
    Ok(config_v2_preview_from_requests(requests))
}

fn config_v2_preview_with_directory_names(
    requests: Vec<RunRequestV2>,
) -> Vec<ConfigV2PreviewVariation> {
    let coordinates = requests
        .iter()
        .enumerate()
        .map(|(index, request)| {
            let variation = request.run.variation.as_ref();
            (
                variation.map_or_else(|| "base".to_owned(), |variation| variation.label.clone()),
                variation.map_or_else(BTreeMap::new, |variation| variation.values.clone()),
                index,
            )
        })
        .collect::<Vec<_>>();
    let dir_names = static_coordinate_directory_names(&coordinates);
    requests
        .into_iter()
        .zip(dir_names)
        .map(|(request, dir_name)| ConfigV2PreviewVariation { request, dir_name })
        .collect()
}

pub fn static_coordinate_directory_names(
    coordinates: &[(String, BTreeMap<String, Value>, usize)],
) -> Vec<String> {
    let mut coordinates = coordinates
        .iter()
        .map(|(label, variation_values, index)| StaticCoordinate {
            index: *index as u32,
            label: label.clone(),
            dir_name: static_coordinate_directory_name(label, variation_values, *index, false),
            effective_concurrency: 0,
            values: Vec::new(),
            variation_values: variation_values.clone(),
            base_partial: None,
        })
        .collect::<Vec<_>>();
    disambiguate_static_coordinate_directories(&mut coordinates);
    coordinates
        .into_iter()
        .map(|coordinate| coordinate.dir_name)
        .collect()
}

/// Retire warmup for a later trial of an adaptive cell.
///
/// Both adaptive paths must apply this *after* the planner's SLA probe mutation,
/// because that mutation injects a warmup phase of its own and would otherwise
/// undo a retirement applied before materialization. Shared so the local and
/// Kubernetes paths cannot drift, and so the decision is covered by one test
/// rather than inferred from two call sites.
pub fn retire_warmup_for_adaptive_trial(
    cfg: &mut BenchmarkConfig,
    trial: u32,
    disable_warmup_after_first: bool,
) {
    if trial > 0
        && disable_warmup_after_first
        && let Some(phases) = cfg.phases.as_mut()
    {
        crate::resolve::options::canonical_plan::retire_warmup(phases);
    }
}

/// Apply the static sweep's envelope seed and warmup policies to one trial.
pub fn assign_static_sweep_trial(
    request: &mut RunRequestV2,
    trial: u32,
    base_seed: Option<u64>,
    same_seed: bool,
    vary_seed_per_trial: bool,
    disable_warmup_after_first: bool,
) -> Result<()> {
    if trial > 0
        && disable_warmup_after_first
        && let Some(phases) = request.run.cfg.phases.as_mut()
    {
        crate::resolve::options::canonical_plan::retire_warmup(phases);
    }
    let variation = request
        .run
        .variation
        .as_ref()
        .context("static sweep missing variation")?;
    request.run.trial = trial;
    request.run.random_seed = base_seed
        .map(|root| {
            if vary_seed_per_trial {
                Ok(derive_trial_seed(root, &variation.label, trial))
            } else if same_seed {
                Ok(root)
            } else {
                derive_static_variation_seed(root, variation.index)
            }
        })
        .transpose()?;
    Ok(())
}

/// Attach coordinate metadata without inventing an outer execution identity.
/// The execution owner binds `sweep_id`; preserve an already-bound value.
pub fn attach_static_variation(
    mut request: RunRequestV2,
    index: usize,
    label: String,
    values: BTreeMap<String, Value>,
) -> Result<RunRequestV2> {
    request.run.variation = Some(VariationSpec {
        index: u32::try_from(index).context("too many Config-v2 static sweep coordinates")?,
        label,
        values,
    });
    Ok(request)
}

/// Whole-coordinate aggregate identity for one static sweep coordinate. The
/// plain spelling joins `{path}={value}` fragments with `", "` — the oracle's
/// `", ".join(...)` spelling (`_expand_grid_sweep` / `_expand_zip_sweep`). The separator is load-bearing, not
/// cosmetic: the label is the `{label}` input of the
/// `{root}:variation:{label}:trial:{trial}` trial-seed material, so a different
/// separator derives different seeds under `multi_run.varySeedPerTrial` (pinned ai-dynamo/aiperf @ 62510dc2b).
/// Coordinates whose whole label collides re-render with the shared scalar
/// type tags so distinct JSON scalars cannot alias — the same collision
/// semantics as [`disambiguate_static_coordinate_directories`].
pub fn static_coordinate_label(values: &BTreeMap<String, Value>, type_tagged: bool) -> String {
    static_coordinate_label_in_order(values, values.keys(), type_tagged)
}

fn static_coordinate_label_in_order<'a>(
    values: &BTreeMap<String, Value>,
    paths: impl IntoIterator<Item = &'a String>,
    type_tagged: bool,
) -> String {
    paths
        .into_iter()
        .map(|path| {
            format!(
                "{path}={}",
                static_scalar_identity(&values[path], type_tagged)
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Opt colliding coordinate labels into scalar type tags only when their JSON
/// values differ. Value-identical duplicate groups keep their original plain
/// labels and fail closed at the aggregate, exactly as before. Coordinates that
/// never collide are never re-rendered, so collision-free sweeps keep their
/// plain labels byte-identical.
pub fn disambiguate_static_coordinate_labels(coordinates: &mut [MaterializedStaticCoordinate]) {
    let mut type_tagged = vec![false; coordinates.len()];
    loop {
        let mut labels = BTreeMap::<String, Vec<usize>>::new();
        for (index, coordinate) in coordinates.iter().enumerate() {
            labels
                .entry(coordinate.label.clone())
                .or_default()
                .push(index);
        }
        let mut changed = false;
        for indices in labels.values().filter(|indices| indices.len() > 1) {
            let first_values = &coordinates[indices[0]].values;
            let has_distinct_values = indices
                .iter()
                .skip(1)
                .any(|&index| &coordinates[index].values != first_values);
            if !has_distinct_values {
                continue;
            }
            for &index in indices {
                changed |= !type_tagged[index];
                type_tagged[index] = true;
            }
        }
        if !changed {
            break;
        }
        for (index, coordinate) in coordinates.iter_mut().enumerate() {
            if type_tagged[index] {
                coordinate.label = static_coordinate_label_in_order(
                    &coordinate.values,
                    &coordinate.label_paths,
                    true,
                );
            }
        }
    }
}

/// Materialize one already validated adaptive-planner proposal.
///
/// The document and proposal resolve through the same typed plan as native CLI
/// trials. Declared axes bind their typed operation at the adaptive layer;
/// generic paths use the oracle's `_set_nested_value` traversal
/// (ai-dynamo/aiperf @ 62510dc2b, `src/aiperf/config/sweep/expand.py:486-534`)
/// on the resolved typed config. Both forms
/// complete canonical preparation, including registry and plan-time validation,
/// before protocol framing. The caller persists the proposal before invoking
/// this function; this function owns only source-neutral canonical benchmark
/// resolution. Local-only adaptive artifact export overrides are refused here;
/// local profile applies them during canonical plan preparation before its own
/// convergence validation.
pub fn materialize_config_v2_dynamic_suggestion(
    text: &str,
    parameters: &BTreeMap<String, Value>,
    is_first_sla_probe: bool,
    effective_worker_groups: Option<&EffectiveWorkerGroups<'_>>,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<RunRequestV2> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let source = substitute_config_v2_environment(text)?;
        let descriptor = adaptive_search_descriptor_from_resolved_source(&source)?;
        let allowed = descriptor
            .init
            .dimensions
            .iter()
            .map(|dimension| match dimension {
                Dimension::Int { path, .. }
                | Dimension::Float { path, .. }
                | Dimension::Categorical { path, .. } => path.as_str(),
            })
            .collect::<std::collections::BTreeSet<_>>();
        anyhow::ensure!(
            !parameters.is_empty()
                && parameters
                    .keys()
                    .all(|path| allowed.contains(path.as_str())),
            "adaptive planner proposal contains an undeclared parameter"
        );
        let samples_phase_rate = parameters.keys().any(|path| {
            let mut segments = path.split('.');
            matches!(
                (
                    segments.next(),
                    segments.next(),
                    segments.next(),
                    segments.next()
                ),
                (Some("phases"), Some(_), Some("rate"), None)
            )
        });
        if samples_phase_rate {
            // Inspect a series-only base before coordinate writes so the
            // adaptive exclusion owns this invalid combination even when the
            // authored scalar rate field is absent.
            let base = parse_config_v2_partial_source_scoped_with(
                &source,
                None,
                false,
                None,
                after_render,
            )?;
            let base = BenchmarkConfig {
                phases: base.yaml_phases()?,
                ..BenchmarkConfig::default()
            };
            crate::resolve::options::canonical_plan::validate_adaptive_rate_series_exclusion(
                &base,
                parameters.keys().map(String::as_str),
            )?;
        }
        if let Some(path) = parameters
            .keys()
            .find(|path| matches!(path.as_str(), "artifacts.raw" | "artifacts.records"))
        {
            bail!(
                "adaptive artifact export override `{path}` is supported only by local `aiperf profile`; Kubernetes adaptive suggestions do not support artifacts.raw or artifacts.records"
            );
        }
        let partial =
            parse_config_v2_partial_source_scoped_with(&source, None, false, None, after_render)?;
        let prepared = resolve_config_v2_partial(
            partial,
            |plan| {
                crate::resolve::options::config::env::apply_config_env_overlays(plan)?;
                for operation in
                    crate::resolve::options::canonical_options::sweep::adaptive_operations(
                        parameters,
                    )?
                {
                    plan.apply_dynamic_suggestion(operation);
                }
                Ok(())
            },
            |plan, primary_model| {
                (crate::resolve::config::host::materialization_host()?.prepare)(plan, primary_model)
            },
        )?;
        crate::resolve::options::canonical_plan::validate_adaptive_rate_series_exclusion(
            &prepared.request().run.cfg,
            parameters.keys().map(String::as_str),
        )?;
        let mut request = prepared.into_request();
        // Derived before the mutation, on the prepared run. The count only
        // decides controller-ownership for an agent run, and an agent run takes
        // no warmup phase (`validate_agent` refuses every warmup-role phase), so
        // there the preset changes no input of the derivation and this is the
        // count the deployment will stamp. On a non-agent run the preset can add
        // a warmup phase whose concurrency is a derivation input, and the count
        // is correspondingly not consulted. `None` keeps the authored topology
        // as the effective one.
        let effective_worker_groups = effective_worker_groups
            .map(|derive| derive(&request.run))
            .transpose()
            .context("derive the adaptive proposal's effective worker topology")?;
        crate::resolve::config::sweep::apply_adaptive_sla_probe_mutations(
            &mut request.run.cfg,
            &descriptor.search,
            parameters,
            is_first_sla_probe,
            effective_worker_groups,
        )?;
        Ok(request)
    })
}

/// One expanded scenario-sweep coordinate: the merged Config-v2 document the
/// typed materializer decodes, its variation label, and its variation values.
pub struct ScenarioSweepCoordinate {
    pub document: ConfigYamlValue,
    pub label: String,
    pub values: BTreeMap<String, Value>,
}

/// Expand a `sweep: {type: scenarios}` block into one coordinate per run.
///
/// Each run is a partial envelope: only `variables` and `benchmark` are
/// authoring, so only those merge. `name` and the presentation-only `values`
/// are deliberately excluded — neither may become a hidden defaulting input.
/// A run's singular `benchmark.dataset:` is rewritten onto the plural
/// `datasets:` form before the merge (oracle `_normalize_scenario_dataset_form`),
/// because the post-merge document may not carry both keys.
pub fn scenario_sweep_expansion(
    document: ConfigYamlValue,
    sweep: &ConfigYamlValue,
) -> Result<Vec<ScenarioSweepCoordinate>> {
    let runs = sweep
        .get("runs")
        .and_then(ConfigYamlValue::as_sequence)
        .context("scenario sweep requires runs")?;
    let coordinates = runs
        .iter()
        .enumerate()
        .map(|(index, run)| {
            let run = run
                .as_mapping()
                .with_context(|| format!("scenario sweep run {index}: must be a mapping"))?;
            let mut variant = document.clone();
            variant
                .as_mapping_mut()
                .context("Config-v2 document must be a mapping")?;
            variant.mapping_remove("sweep");
            // The run's `benchmark` override, normalized against the base
            // before it is merged or recorded as the variation values.
            let mut scenario_benchmark = run
                .iter()
                .find(|(name, _)| name == "benchmark")
                .map(|(_, value)| value.clone());
            if let Some(benchmark) = scenario_benchmark.as_mut() {
                normalize_scenario_dataset_form(benchmark, variant.get_mut("benchmark"), index)?;
            }
            // Oracle `_expand_scenario_sweep`: `scenario.get("name", f"scenario_{idx}")`
            // — the positional fallback is unpadded, and it is the variation
            // label *and* the artifact directory name for a run whose
            // overrides are nested (pinned ai-dynamo/aiperf @ 62510dc2b).
            let label = run
                .iter()
                .find(|(name, _)| name == "name")
                .and_then(|(_, value)| ConfigYamlValue::as_str(value))
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("scenario_{index}"));
            // `values` defaults to the run's whole override subtree (minus
            // `name`/`values`), post-normalization; an explicit `values:`
            // replaces it verbatim.
            let values: BTreeMap<String, Value> = match run
                .iter()
                .find(|(name, value)| name == "values" && !value.is_null())
            {
                Some((_, explicit)) => explicit
                    .to_plain_value()?
                    .as_object()
                    .cloned()
                    .with_context(|| {
                        format!("scenario sweep run {index}: values must be a mapping")
                    })?
                    .into_iter()
                    .collect(),
                None => {
                    let mut scenario_data = run
                        .iter()
                        .filter(|(name, _)| !matches!(name.as_str(), "name" | "values"))
                        .cloned()
                        .collect::<Vec<_>>();
                    if let Some(benchmark) = scenario_benchmark.clone() {
                        match scenario_data
                            .iter_mut()
                            .find(|(name, _)| name == "benchmark")
                        {
                            Some((_, existing)) => *existing = benchmark,
                            None => scenario_data.push(("benchmark".to_owned(), benchmark)),
                        }
                    }
                    ConfigYamlValue::Mapping(scenario_data)
                        .to_plain_value()?
                        .as_object()
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .collect()
                }
            };
            let mut override_document = Vec::new();
            if let Some((_, value)) = run.iter().find(|(name, _)| name == "variables") {
                override_document.push(("variables".to_owned(), value.clone()));
            }
            if let Some(benchmark) = scenario_benchmark {
                override_document.push(("benchmark".to_owned(), benchmark));
            }
            deep_merge_tree(&mut variant, ConfigYamlValue::Mapping(override_document));
            Ok(ScenarioSweepCoordinate {
                document: variant,
                label,
                values,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // The label is the coordinate identity: it names the artifact directory
    // and it is the `{label}` of the trial-seed material. The authored-name
    // uniqueness gate runs before the positional defaults exist, so an
    // unnamed run at index N can still land on a name another run authored
    // (`scenario_0`). Two runs sharing a label would share per-trial seeds and,
    // when their overrides are nested, one artifact directory.
    let mut seen = BTreeMap::<&str, usize>::new();
    for (index, coordinate) in coordinates.iter().enumerate() {
        if let Some(first) = seen.insert(coordinate.label.as_str(), index) {
            bail!(
                "scenario sweep runs {first} and {index} both resolve to the variation label {:?}; give the unnamed run a distinct 'name:' (an unnamed run's positional label is `scenario_<index>`)",
                coordinate.label
            );
        }
    }
    Ok(coordinates)
}

/// The oracle's `DATASET_VS_DATASETS_MSG` (`aiperf.config.loader.normalizers`).
const DATASET_VS_DATASETS_MSG: &str = "'dataset' cannot be used with 'datasets'. Use 'dataset' for a single dataset or 'datasets' for multiple named datasets.";

/// Rewrite a scenario run's singular `benchmark.dataset:` onto the plural
/// `datasets: [...]` form so it deep-merges cleanly against a base that
/// authors `datasets:` (oracle `_normalize_scenario_dataset_form` at ai-dynamo/aiperf @ 62510dc2b).
///
/// The scenario entry inherits the base's single dataset name unless it
/// authors its own; a base with several datasets requires an explicit `name:`.
/// A base that used the singular shorthand is promoted to the plural form in
/// the same pass, because the merged variant may not carry both keys.
///
/// The name is carried as the authored value, not as a string: the oracle
/// accepts any non-`None` name, so a non-string spelling round-trips.
fn normalize_scenario_dataset_form(
    benchmark: &mut ConfigYamlValue,
    base_benchmark: Option<&mut ConfigYamlValue>,
    index: usize,
) -> Result<()> {
    if !benchmark.is_object() {
        return Ok(());
    }
    let Some(dataset) = benchmark.get("dataset").cloned() else {
        return Ok(());
    };
    ensure!(
        benchmark.get("datasets").is_none(),
        "sweep run [{index}]: {DATASET_VS_DATASETS_MSG}"
    );
    let Some(dataset_fields) = dataset.as_mapping().map(<[_]>::to_vec) else {
        bail!(
            "sweep run [{index}]: 'benchmark.dataset:' must be a mapping; got {}.",
            yaml_shape_name(&dataset)
        );
    };
    // The base's datasets, with the singular shorthand read as its one
    // auto-named `default` entry (the benchmark normalizer's eventual shape).
    let base_datasets = base_benchmark
        .as_deref()
        .and_then(|base| base.get("datasets"))
        .and_then(ConfigYamlValue::as_sequence)
        .map(<[_]>::to_vec)
        .filter(|datasets| !datasets.is_empty())
        .or_else(|| {
            let singular = base_benchmark
                .as_deref()
                .and_then(|base| base.get("dataset"))?;
            let fields = singular.as_mapping()?;
            // Oracle `{"name": "default", **base_bench["dataset"]}`: the
            // spread lets an authored base `name:` win, so the fallback name
            // is appended only when the base authors none.
            let mut entry = fields.to_vec();
            if !entry.iter().any(|(name, _)| name == "name") {
                entry.push((
                    "name".to_owned(),
                    ConfigYamlValue::from_plain_value(Value::String("default".to_owned())),
                ));
            }
            Some(vec![ConfigYamlValue::Mapping(entry)])
        })
        .unwrap_or_default();
    let resolved_name = match dataset.get("name").filter(|name| !name.is_null()) {
        Some(name) => name.clone(),
        None if base_datasets.len() == 1 => base_datasets[0]
            .get("name")
            .filter(|name| !name.is_null())
            .cloned()
            .with_context(|| {
                format!(
                    "sweep run [{index}]: base dataset has no 'name' to inherit; add 'name:' to the scenario's dataset."
                )
            })?,
        None => {
            // The oracle's `[d.get("name") for d in base_datasets if
            // isinstance(d, dict)]` rendered with Python `repr`.
            let names = base_datasets
                .iter()
                .filter_map(ConfigYamlValue::as_mapping)
                .map(|fields| {
                    python_repr(
                        fields
                            .iter()
                            .find(|(key, _)| key == "name")
                            .map(|(_, value)| value),
                    )
                })
                .collect::<Vec<_>>();
            bail!(
                "sweep run [{index}]: scenario uses singular 'benchmark.dataset:' against a base with multiple datasets ([{}]); add 'name:' to disambiguate.",
                names.join(", ")
            );
        }
    };
    // `{name: resolved, **dataset minus name}` — the oracle's entry shape.
    let named_entry = |resolved_name: &ConfigYamlValue, fields: &[(String, ConfigYamlValue)]| {
        let mut entry = vec![("name".to_owned(), resolved_name.clone())];
        entry.extend(fields.iter().filter(|(name, _)| name != "name").cloned());
        ConfigYamlValue::Mapping(entry)
    };
    benchmark.mapping_remove("dataset");
    benchmark.mapping_insert(
        "datasets".to_owned(),
        ConfigYamlValue::Sequence(vec![named_entry(&resolved_name, &dataset_fields)]),
    );
    if let Some(base) = base_benchmark
        && base.get("dataset").is_some()
        && base.get("datasets").is_none()
        && let Some(singular) = base.mapping_remove("dataset")
        && let Some(fields) = singular.as_mapping().map(<[_]>::to_vec)
    {
        base.mapping_insert(
            "datasets".to_owned(),
            ConfigYamlValue::Sequence(vec![named_entry(&resolved_name, &fields)]),
        );
    }
    Ok(())
}

/// The YAML shape name the oracle's `type(x).__name__` would report.
fn yaml_shape_name(value: &ConfigYamlValue) -> &'static str {
    match value {
        ConfigYamlValue::Sequence(_) => "list",
        ConfigYamlValue::Mapping(_) => "dict",
        ConfigYamlValue::Json(Value::String(_)) => "str",
        ConfigYamlValue::Json(Value::Bool(_)) => "bool",
        ConfigYamlValue::Json(Value::Null) => "NoneType",
        ConfigYamlValue::Json(Value::Number(number)) if number.is_f64() => "float",
        ConfigYamlValue::Json(Value::Number(_)) => "int",
        _ => "scalar",
    }
}

/// Python `repr()` of one authored scalar, for the refusal text the oracle
/// builds with `{names!r}`. An absent or non-scalar value renders as `None`,
/// matching the oracle's `d.get("name")` for a dataset with no name.
fn python_repr(value: Option<&ConfigYamlValue>) -> String {
    match value.and_then(|value| value.to_plain_value().ok()) {
        None | Some(Value::Null) => "None".to_owned(),
        Some(Value::Bool(true)) => "True".to_owned(),
        Some(Value::Bool(false)) => "False".to_owned(),
        Some(Value::String(text)) => {
            format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))
        }
        Some(Value::Number(number)) => number.to_string(),
        Some(other) => other.to_string(),
    }
}

/// Object fields merge recursively, with two oracle carve-outs
/// (`_deep_merge`):
///
/// - A distribution-shaped mapping is REPLACED when the overlay re-authors
///   the distribution kind (`_is_distribution_swap`): both sides carry at
///   least one discriminator key and the sets differ, so a scenario swapping
///   normal <-> lognormal <-> multimodal <-> empirical never leaves a hybrid
///   mapping (e.g. `{mean, stddev, median}`) the decoder rejects. Overlays
///   touching only shared modifiers (`mean`, `min`, `max`) merge as usual.
/// - A list of name-bearing mappings merges by `name`
///   (`_merge_named_dict_lists`): matching entries merge recursively, new
///   names append, and base entries the overlay does not mention are
///   inherited unchanged — the semantics scenario `phases:` overrides rely
///   on.
///
/// Every other array and scalar value is an explicit replacement.
pub fn deep_merge_tree(base: &mut ConfigYamlValue, overlay: ConfigYamlValue) {
    if let (ConfigYamlValue::Mapping(base_fields), ConfigYamlValue::Mapping(overlay_fields)) =
        (&*base, &overlay)
        && is_distribution_swap(base_fields, overlay_fields)
    {
        *base = overlay;
        return;
    }
    match (base, overlay) {
        (ConfigYamlValue::Mapping(base), ConfigYamlValue::Mapping(overlay)) => {
            for (key, value) in overlay {
                match base.iter_mut().find(|(name, _)| *name == key) {
                    Some((_, existing)) => deep_merge_tree(existing, value),
                    None => {
                        base.push((key, value));
                    }
                }
            }
        }
        (ConfigYamlValue::Sequence(base_items), ConfigYamlValue::Sequence(overlay_items))
            if is_named_dict_list(base_items) && is_named_dict_list(&overlay_items) =>
        {
            for item in overlay_items {
                let name = item.get("name").cloned();
                match base_items
                    .iter_mut()
                    .find(|existing| existing.get("name") == name.as_ref())
                {
                    Some(existing) => deep_merge_tree(existing, item),
                    None => base_items.push(item),
                }
            }
        }
        (base, overlay) => *base = overlay,
    }
}

/// The oracle's `_DIST_DISCRIMINATOR_KEYS`: the keys that pin a
/// distribution's kind. `mean`, `min`, and `max` are shared modifiers, not
/// discriminators.
pub const DIST_DISCRIMINATOR_KEYS: [&str; 5] = ["peaks", "points", "value", "median", "stddev"];

/// True when both mappings carry at least one distribution discriminator key
/// and the sets differ (oracle `_is_distribution_swap`).
pub fn is_distribution_swap(
    base: &[(String, ConfigYamlValue)],
    overlay: &[(String, ConfigYamlValue)],
) -> bool {
    // Both sides iterate the same fixed key order, so Vec equality is set
    // equality.
    let discriminators = |fields: &[(String, ConfigYamlValue)]| {
        DIST_DISCRIMINATOR_KEYS
            .iter()
            .copied()
            .filter(|key| fields.iter().any(|(name, _)| name == key))
            .collect::<Vec<_>>()
    };
    let base = discriminators(base);
    let overlay = discriminators(overlay);
    !base.is_empty() && !overlay.is_empty() && base != overlay
}

/// True for a non-empty list whose every entry is a mapping carrying a
/// string `name` (oracle `_is_named_dict_list`).
pub fn is_named_dict_list(items: &[ConfigYamlValue]) -> bool {
    !items.is_empty()
        && items
            .iter()
            .all(|item| item.get("name").is_some_and(ConfigYamlValue::is_string))
}

#[derive(Clone, Debug)]
pub struct MaterializedStaticCoordinate {
    pub label: String,
    pub values: BTreeMap<String, Value>,
    /// Dimension paths in the authored order used by the plain label.
    pub label_paths: Vec<String>,
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static TEST_QMC_UNIT_DESIGNS: RefCell<VecDeque<Vec<Vec<f64>>>> =
        const { RefCell::new(VecDeque::new()) };
}

#[cfg(any(test, feature = "test-util"))]
pub struct QmcDesignGuard;

#[cfg(any(test, feature = "test-util"))]
impl Drop for QmcDesignGuard {
    fn drop(&mut self) {
        TEST_QMC_UNIT_DESIGNS.with(|designs| designs.borrow_mut().clear());
    }
}

/// Inject one deterministic helper draw per QMC materialization under test.
#[cfg(any(test, feature = "test-util"))]
pub fn with_qmc_unit_designs<T>(
    designs: impl IntoIterator<Item = Vec<Vec<f64>>>,
    test: impl FnOnce() -> T,
) -> T {
    TEST_QMC_UNIT_DESIGNS.with(|queued| {
        let mut queued = queued.borrow_mut();
        assert!(queued.is_empty(), "nested QMC test design injection");
        queued.extend(designs);
    });
    let guard = QmcDesignGuard;
    let result = test();
    TEST_QMC_UNIT_DESIGNS.with(|designs| {
        assert!(
            designs.borrow().is_empty(),
            "test did not consume every injected QMC design"
        );
    });
    drop(guard);
    result
}

pub fn static_sweep_coordinates(sweep: &Value) -> Result<Vec<MaterializedStaticCoordinate>> {
    let fields = sweep.as_object().context("sweep: must be a mapping")?;
    let kind = fields
        .get("type")
        .and_then(Value::as_str)
        .context("sweep.type: must be a string")?;
    if matches!(kind, "sobol" | "latin_hypercube") {
        let mut coordinates = sampling_sweep_coordinates(sweep)?;
        disambiguate_static_coordinate_labels(&mut coordinates);
        return Ok(coordinates);
    }
    let parameters = fields
        .get("parameters")
        .and_then(Value::as_object)
        .context("static sweep parameters: must be a mapping")?;
    // Canonicalize each parameter path (bare phase-field aliases rewrite to
    // `phases.profiling.X`) so coordinates, labels, and audit artifacts always
    // carry the canonical spelling; an alias and its canonical form authored
    // together collide here rather than silently double-sweeping one field.
    let mut resolved_paths = BTreeSet::new();
    let mut axes = parameters
        .iter()
        .map(|(path, values)| {
            let values = values
                .as_array()
                .filter(|values| !values.is_empty())
                .context("static sweep parameters must be non-empty arrays")?;
            let resolved = resolve_static_sweep_parameter_path(path)?;
            ensure!(
                resolved_paths.insert(resolved.clone()),
                "static sweep parameter {path:?} resolves to {resolved:?}, which is already a parameter. Pick one spelling (the bare alias or the full dotted path) and remove the other"
            );
            Ok((resolved, values))
        })
        .collect::<Result<Vec<_>>>()?;
    // Oracle parity: the RESOLVED paths
    // sort lexically before expansion, so the grid product enumerates
    // row-major over sorted axes regardless of authored order — the
    // variation-index mapping is stable across writes (the K8s apiserver
    // alphabetizes map keys at storage, so submit/resume must agree). Zip
    // is order-immune (lockstep); sorting it is harmless.
    axes.sort_by(|(first, _), (second, _)| first.cmp(second));
    let mut coordinates: Vec<MaterializedStaticCoordinate> = match kind {
        "grid" => {
            let mut coordinates = vec![BTreeMap::new()];
            for (path, values) in axes {
                let mut expanded = Vec::with_capacity(coordinates.len() * values.len());
                for coordinate in coordinates {
                    for value in values {
                        let mut next = coordinate.clone();
                        next.insert(path.clone(), value.clone());
                        expanded.push(next);
                    }
                }
                coordinates = expanded;
            }
            coordinates
                .into_iter()
                .map(|values| {
                    let label_paths = values.keys().cloned().collect();
                    MaterializedStaticCoordinate {
                        label: static_coordinate_label(&values, false),
                        values,
                        label_paths,
                    }
                })
                .collect()
        }
        "zip" => {
            let length = axes.first().map_or(0, |(_, values)| values.len());
            ensure!(
                axes.iter().all(|(_, values)| values.len() == length),
                "zip sweep parameters must have equal lengths"
            );
            (0..length)
                .map(|index| {
                    let values = axes
                        .iter()
                        .map(|(path, values)| (path.clone(), values[index].clone()))
                        .collect::<BTreeMap<_, _>>();
                    MaterializedStaticCoordinate {
                        label: static_coordinate_label(&values, false),
                        label_paths: values.keys().cloned().collect(),
                        values,
                    }
                })
                .collect()
        }
        other => bail!("static coordinate expansion for sweep type {other:?} is not implemented"),
    };
    disambiguate_static_coordinate_labels(&mut coordinates);
    Ok(coordinates)
}

pub fn sampling_sweep_coordinates(sweep: &Value) -> Result<Vec<MaterializedStaticCoordinate>> {
    sampling_sweep_materialization(sweep).map(|materialization| materialization.coordinates)
}

pub fn sampling_sweep_materialization(sweep: &Value) -> Result<MaterializedSamplingSweep> {
    let sweep = parse_sampling_sweep(sweep)?;
    emit_sampling_sweep_warnings(&sweep);
    let materialization = materialize_sampling_unit(&sweep)?;
    let mut coordinates = map_sampling_sweep_coordinates(&sweep, materialization.rows.clone())?;
    disambiguate_static_coordinate_labels(&mut coordinates);
    let design = sampling_design_from_materialization(&sweep, &coordinates, materialization)?;
    Ok(MaterializedSamplingSweep {
        coordinates,
        design,
    })
}

pub fn materialize_sampling_unit(sweep: &SamplingSweep) -> Result<QmcMaterialization> {
    #[cfg(any(test, feature = "test-util"))]
    if let Some(rows) = TEST_QMC_UNIT_DESIGNS.with(|designs| designs.borrow_mut().pop_front()) {
        let mode = if matches!(sweep.engine, SamplingEngine::Sobol { .. })
            && sweep.samples.is_power_of_two()
        {
            QmcGenerationMode::RandomBase2
        } else {
            QmcGenerationMode::Random
        };
        return Ok(QmcMaterialization {
            digest: digest_rows(&rows),
            rows,
            build_identity: "test-qmc-helper".to_owned(),
            dependencies: BTreeMap::from([
                ("numpy".to_owned(), "test".to_owned()),
                ("scipy".to_owned(), "test".to_owned()),
            ]),
            mode,
        });
    }
    let request = qmc_materialization_request(sweep)?;
    std::thread::Builder::new()
        .name("aiperf-qmc-materializer".to_owned())
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .context("create QMC helper runtime")?
                .block_on(materialize_qmc(request))
                .context("materialize QMC coordinates with the installed SciPy helper")
        })
        .context("start QMC materializer thread")?
        .join()
        .map_err(|_| anyhow::anyhow!("QMC materializer thread panicked"))?
}

pub fn sampling_sweep_warning_messages(sweep: &SamplingSweep) -> Vec<String> {
    let mut warnings = Vec::new();
    if let SamplingEngine::Sobol { scramble } = sweep.engine {
        if !sweep.samples.is_power_of_two() {
            warnings.push(format!(
                "Sobol balance is best at powers of 2 (8, 16, 32, ...); got samples={}. Consider {}.",
                sweep.samples,
                sweep.samples.next_power_of_two()
            ));
        }
        if !scramble {
            warnings.push(
                "Sobol with scramble=False uses the raw scipy sequence whose first row is all-zeros - \
                 the first variant will be (lo, lo, ...) for every dimension and small samples \
                 produces degenerate corner-only coverage. Prefer scramble=True unless you have a \
                 specific reason to want raw Sobol points."
                    .to_owned(),
            );
        }
    }
    for dimension in &sweep.dimensions {
        if dimension.kind != "int" {
            continue;
        }
        let (Some(lo), Some(hi)) = (dimension.lo, dimension.hi) else {
            continue;
        };
        let too_narrow = if dimension.scale == "log" {
            hi.ln().floor() - lo.ln().ceil() < 1.0
        } else {
            hi - lo < 2.0
        };
        if too_narrow {
            warnings.push(format!(
                "dim {:?}: integer {}-scale range [{lo}, {hi}] is too narrow for sampling \
                 diversity; many samples will collapse to duplicates.",
                dimension.path, dimension.scale
            ));
        }
    }
    warnings
}

pub fn emit_sampling_sweep_warnings(sweep: &SamplingSweep) {
    for warning in sampling_sweep_warning_messages(sweep) {
        tracing::warn!("{warning}");
    }
}

pub fn sampling_design_from_materialization(
    sweep: &SamplingSweep,
    coordinates: &[MaterializedStaticCoordinate],
    materialization: QmcMaterialization,
) -> Result<SamplingDesign> {
    ensure!(
        coordinates.len() == sweep.samples,
        "sampling design does not contain the authored sample count"
    );
    let samples_mapped = coordinates
        .iter()
        .map(|coordinate| {
            sweep
                .dimensions
                .iter()
                .map(|dimension| {
                    let value = coordinate.values.get(&dimension.path).with_context(|| {
                        format!(
                            "sampling design coordinate is missing dimension {:?}",
                            dimension.path
                        )
                    })?;
                    ensure!(
                        is_scalar_json(value) && is_finite_json_number(value),
                        "sampling design dimension {:?} is not a finite scalar",
                        dimension.path
                    );
                    Ok(value.clone())
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let (scramble, optimization) = match &sweep.engine {
        SamplingEngine::Sobol { scramble } => (Some(*scramble), None),
        SamplingEngine::LatinHypercube { optimization } => (None, optimization.clone()),
    };
    Ok(SamplingDesign {
        type_name: sweep.type_name.clone(),
        samples: sweep.samples,
        seed: sweep.seed.clone().map(JsonDecimal),
        scramble,
        optimization,
        dimensions: sweep.dimensions.clone(),
        samples_mapped,
        provenance: SamplingDesignProvenance {
            build_identity: materialization.build_identity,
            dependencies: materialization.dependencies,
            digest: materialization.digest,
            mode: materialization.mode,
        },
    })
}

pub fn qmc_materialization_request(sweep: &SamplingSweep) -> Result<QmcMaterializationRequest> {
    let (sampler, scramble, optimization) = match &sweep.engine {
        SamplingEngine::Sobol { scramble } => (QmcSampler::Sobol, *scramble, None),
        SamplingEngine::LatinHypercube { optimization } => (
            QmcSampler::LatinHypercube,
            true,
            optimization
                .as_deref()
                .map(|value| match value {
                    "random-cd" => Ok(QmcOptimization::RandomCd),
                    "lloyd" => Ok(QmcOptimization::Lloyd),
                    _ => bail!("unsupported Latin-hypercube optimization {value:?}"),
                })
                .transpose()?,
        ),
    };
    Ok(QmcMaterializationRequest {
        sampler,
        samples: sweep.samples,
        dimensions: sweep.dimensions.len(),
        seed: sweep.seed.clone(),
        scramble,
        optimization,
    })
}

pub fn map_sampling_sweep_coordinates(
    sweep: &SamplingSweep,
    unit: Vec<Vec<f64>>,
) -> Result<Vec<MaterializedStaticCoordinate>> {
    ensure!(
        unit.len() == sweep.samples,
        "sampling engine returned the wrong number of coordinates"
    );
    let mut coordinates = Vec::with_capacity(sweep.samples);
    for (index, row) in unit.iter().enumerate() {
        ensure!(
            row.len() == sweep.dimensions.len(),
            "sampling engine returned the wrong coordinate dimension"
        );
        let values = sweep
            .dimensions
            .iter()
            .zip(row.iter().copied())
            .map(|(dimension, value)| {
                map_sampling_dimension(value, dimension)
                    .map(|mapped| (dimension.path.clone(), mapped))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let label = if sweep.label_format == "kv" {
            sweep
                .dimensions
                .iter()
                .map(|dimension| {
                    let path = &dimension.path;
                    let value = &values[path];
                    let value = static_scalar_identity(value, false);
                    format!("{path}={value}")
                })
                .collect::<Vec<_>>()
                .join(", ")
        } else {
            format!("{}_{index:04}", sweep.type_name)
        };
        coordinates.push(MaterializedStaticCoordinate {
            label,
            values,
            label_paths: sweep
                .dimensions
                .iter()
                .map(|dimension| dimension.path.clone())
                .collect(),
        });
    }
    Ok(coordinates)
}

pub fn map_sampling_dimension(value: f64, dimension: &SamplingDimension) -> Result<Value> {
    ensure!(
        value.is_finite() && (0.0..1.0).contains(&value),
        "sampling engine produced a coordinate outside [0, 1)"
    );
    if let Some(choices) = &dimension.choices {
        let index = ((value * choices.len() as f64).floor() as usize).min(choices.len() - 1);
        return Ok(choices[index].clone());
    }
    let lo = dimension.lo.context("sampling dimension is missing lo")?;
    let hi = dimension.hi.context("sampling dimension is missing hi")?;
    let mapped = if dimension.scale == "log" {
        (lo.ln() + value * (hi.ln() - lo.ln())).exp()
    } else {
        lo + value * (hi - lo)
    };
    if dimension.kind == "int" {
        // A range with no integer has no legal sample. The oracle's clamp would
        // emit an integer outside `[lo, hi]` under that clamp, so refuse
        // here as well as at parse time.
        ensure!(
            lo.ceil() <= hi.floor(),
            "sampling dimension {:?}: integer range contains no integers",
            dimension.path
        );
        let rounded = round_ties_even(mapped).max(lo.ceil()).min(hi.floor());
        ensure!(
            rounded >= i64::MIN as f64 && rounded < 9_223_372_036_854_775_808.0,
            "sampling dimension {:?}: mapped integer is outside the signed 64-bit Config-v2 value domain",
            dimension.path
        );
        let integer = rounded as i64;
        Ok(Value::from(integer))
    } else {
        serde_json::Number::from_f64(mapped)
            .map(Value::Number)
            .context("sampling dimension produced a non-finite value")
    }
}

pub fn round_ties_even(value: f64) -> f64 {
    let floor = value.floor();
    let fraction = value - floor;
    if fraction < 0.5 {
        floor
    } else if fraction > 0.5 {
        floor + 1.0
    } else if (floor as i64) % 2 == 0 {
        floor
    } else {
        floor + 1.0
    }
}

/// The oracle's `_sanitize_dir_segment`: strip path separators and traversal
/// runs, then the characters the oracle's regex removes (`< > : " | ? *`). An
/// all-dots result (or an empty one) resolves to the current directory, so it
/// becomes the caller's index fallback.
///
/// This is not a complete Windows path-segment sanitizer: reserved device names
/// (`CON`, `NUL`, `aux`, …), a trailing `.` or space, and control characters
/// survive it, so a scenario named `con` still fails when the artifact
/// directory is created on Windows. The oracle has the same gap, so this is not
/// a divergence — but do not read this function as guaranteeing a legal
/// Windows name.
fn sanitize_directory_segment(segment: &str) -> String {
    let mut stripped = String::with_capacity(segment.len());
    let mut characters = segment.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            '/' | '\\' => {}
            '.' if characters.peek() == Some(&'.') => {
                characters.next();
            }
            _ => stripped.push(character),
        }
    }
    let filtered = stripped
        .chars()
        .filter(|character| !matches!(character, '<' | '>' | ':' | '"' | '|' | '?' | '*'))
        .collect::<String>();
    if filtered.chars().all(|character| character == '.') {
        String::new()
    } else {
        filtered
    }
}

pub fn static_coordinate_directory_name(
    label: &str,
    values: &BTreeMap<String, Value>,
    index: usize,
    type_tagged: bool,
) -> String {
    let scalar_values = !values.is_empty()
        && values.values().all(|value| {
            value.is_null() || value.is_boolean() || value.is_number() || value.is_string()
        });
    if !scalar_values {
        // Oracle `_label_dir_segment`: the fallback segment is sanitized, and
        // a label that sanitizes to nothing falls back to the index.
        let segment = sanitize_directory_segment(label);
        if segment.is_empty() {
            return format!("variation_{index}");
        }
        // Sanitization can collapse two distinct authored names onto one
        // segment (`qps:100` and `qps100`), and this branch has no scalar to
        // type-tag. The collision pass therefore qualifies the segment with
        // the coordinate index, which is unique and stable.
        return if type_tagged {
            format!("{segment}_{index}")
        } else {
            segment
        };
    }
    values
        .iter()
        .map(|(path, value)| {
            format!(
                "{}_{}",
                static_directory_fragment(path.rsplit('.').next().unwrap_or(path)),
                static_directory_fragment(&static_scalar_identity(value, type_tagged))
            )
        })
        .collect::<Vec<_>>()
        .join("__")
}

/// Stable scalar identity shared by the artifact-directory pass and the
/// aggregate coordinate label. Ordinary values retain the documented
/// `{leaf}_{value}` spelling; colliding components opt into type tags so
/// distinct JSON scalars cannot alias.
pub fn static_scalar_identity(value: &Value, type_tagged: bool) -> String {
    match value {
        // The oracle renders a coordinate value with Python's `str()`
        // (`_expand_grid_sweep` / `_expand_zip_sweep`: `f"{k}={v}"`), so a
        // boolean is `True`/`False` and a null is `None` — not the JSON
        // `true`/`false`/`null` spelling. The label is the `{label}` input of
        // the `{root}:variation:{label}:trial:{trial}` seed material and the
        // `dir_name` is the artifact directory, so the spelling is load-bearing
        // for both parity and determinism, not cosmetic.
        Value::Null => "None".to_owned(),
        Value::Bool(value) if type_tagged => format!("bool_{value}"),
        Value::Bool(value) => if *value { "True" } else { "False" }.to_owned(),
        Value::Number(value) => value.to_string(),
        Value::String(value) if type_tagged => format!("string_{value}"),
        Value::String(value) => value.clone(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

/// Portable identity used when artifact-directory collision policy folds
/// ASCII case and Windows trailing dots/spaces on every host.
pub fn static_coordinate_directory_collision_key(dir_name: &str) -> String {
    dir_name.trim_end_matches([' ', '.']).to_ascii_lowercase()
}

pub fn disambiguate_static_coordinate_directories(coordinates: &mut [StaticCoordinate]) {
    let mut type_tagged = vec![false; coordinates.len()];
    loop {
        let mut names = BTreeMap::<String, Vec<usize>>::new();
        for (index, coordinate) in coordinates.iter_mut().enumerate() {
            coordinate.dir_name = static_coordinate_directory_name(
                &coordinate.label,
                &coordinate.variation_values,
                coordinate.index as usize,
                type_tagged[index],
            );
            names
                .entry(static_coordinate_directory_collision_key(
                    &coordinate.dir_name,
                ))
                .or_default()
                .push(index);
        }
        let mut changed = false;
        for indices in names.values().filter(|indices| indices.len() > 1) {
            for &index in indices {
                changed |= !type_tagged[index];
                type_tagged[index] = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Encode an authored scalar into one portable path-component fragment.
/// Percent encoding is byte-preserving for UTF-8 and encodes `%` itself, so
/// distinct valid strings such as `org/model` and `org%2Fmodel` cannot alias.
pub fn static_directory_fragment(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => {
                encoded.push(char::from(byte));
            }
            _ => {
                encoded.push('%');
                encoded.push(char::from(HEX[usize::from(byte >> 4)]));
                encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
            }
        }
    }
    encoded
}

pub fn materialize_config_v2_resolved_source_at_coordinate(
    text: &str,
    coordinate: &BTreeMap<String, Value>,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<RunRequestV2> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let partial = parse_config_v2_partial_source_scoped_with(
            text,
            Some(coordinate),
            false,
            None,
            after_render,
        )?;
        materialize_config_v2_partial(partial)
    })
}

pub fn materialize_config_v2_partial(partial: PartialCanonicalRun) -> Result<RunRequestV2> {
    materialize_config_v2_partial_with_presence(partial).map(|(request, _presence)| request)
}

/// Apply the root seed's grouped absence policy to `plan` from the context
/// the document decode captured (or a sweep-expanding caller supplied).
///
/// The policy decision itself lives only in
/// [`crate::resolve::options::canonical_options::root::consistent_seed_fallback`];
/// this resolves the one input the plan owns — whether a seed is already
/// authored (YAML, environment, or CLI) — and records the resulting derived
/// overlay. `None` means the caller authored no Config-v2 envelope (CLI-only
/// runs apply the policy themselves).
fn apply_grouped_seed_context(
    plan: &mut PartialCanonicalPlan,
    context: Option<crate::resolve::options::canonical_options::root::GroupedSeedContext>,
) -> Result<()> {
    let Some(context) = context else {
        return Ok(());
    };
    let seed_authored = plan.clone().scheduling_seed()?.is_some();
    if let Some(overlay) =
        crate::resolve::options::canonical_options::root::consistent_seed_fallback(
            seed_authored,
            context.consistent_seed,
            context.grouped_run_seed,
        )
    {
        plan.apply_derived("consistent seed fallback", overlay);
    }
    Ok(())
}

/// One Config-v2 resolution sequence, shared by every surface that resolves
/// an authored document: the authored preflight, the typed plan, the caller's
/// overlays, and preparation.
///
/// The caller owns the overlay values and the preparation step. Nothing here
/// reads the process environment; a caller that applies ambient `AIPERF_*`
/// overlays does so explicitly in `apply_overlays`, and a caller that must not
/// (the embedding seam) applies only its own typed overlays.
pub fn resolve_config_v2_partial<A, P>(
    partial: PartialCanonicalRun,
    apply_overlays: A,
    prepare: P,
) -> Result<PreparedCanonicalRun>
where
    A: FnOnce(&mut PartialCanonicalPlan) -> Result<()>,
    P: FnOnce(PartialCanonicalPlan, Option<String>) -> Result<PreparedCanonicalRun>,
{
    validate_config_v2_authored_preflight(&partial)?;
    let phases_is_list = partial.yaml_phases_is_list;
    let grouped_seed_context = partial.grouped_seed_context;
    let primary_model = partial
        .yaml_models()
        .and_then(|models| models.items.into_iter().next())
        .map(|model| model.name);
    let mut plan = PartialCanonicalPlan::from_config_v2(partial);
    apply_overlays(&mut plan)?;
    // The grouped-run seed policy is part of resolution, not of any one
    // caller's overlay set: a `multiRun`/sweep document that authored no seed
    // must resolve the same consistent seed for every surface, including the
    // embedding seam.
    apply_grouped_seed_context(&mut plan, grouped_seed_context)?;
    prepare(plan, primary_model).map_err(|error| bind_phase_diagnostic_shape(error, phases_is_list))
}

/// Shared by [`materialize_config_v2_partial`] (which discards overlay
/// presence) and [`resolved_source_for_show_env`] (which needs it) so the
/// plan-construction pipeline has exactly one implementation.
pub fn materialize_config_v2_partial_with_presence(
    partial: PartialCanonicalRun,
) -> Result<(
    RunRequestV2,
    crate::resolve::options::config::env::ConfigEnvPresence,
)> {
    let mut presence = crate::resolve::options::config::env::ConfigEnvPresence::default();
    let prepared = resolve_config_v2_partial(
        partial,
        |plan| {
            presence = crate::resolve::options::config::env::apply_config_env_overlays(plan)?;
            Ok(())
        },
        |plan, primary_model| {
            (crate::resolve::config::host::materialization_host()?.prepare)(plan, primary_model)
        },
    )?;
    Ok((prepared.into_request(), presence))
}

/// Materialize Config-v2 source with the same typed CLI operations used by
/// local profile. The caller owns only the source of those explicit values;
/// model and endpoint precedence remains in the source-neutral plan.
pub fn materialize_config_v2_source_with_cli_overlays(
    text: &str,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
) -> Result<RunRequestV2> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let partial = parse_config_v2_partial_source(text)?;
        materialize_config_v2_partial_with_cli_overlays(partial, model, url, artifact_dir)
    })
}

pub fn materialize_config_v2_resolved_source_with_cli_overlays(
    text: &str,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<RunRequestV2> {
    materialize_config_v2_resolved_source_with_cli_overlays_and_grouped_run(
        text,
        model,
        url,
        artifact_dir,
        after_render,
        false,
    )
}

/// [`materialize_config_v2_resolved_source_with_cli_overlays`] plus the
/// grouped-run membership a sweep expansion strips from the coordinate
/// document. Everything else — including `multiRun.setConsistentSeed` — is
/// resolved by this call's own render/transform/decode pipeline, so an
/// authored template in that section still renders before it is read.
fn materialize_config_v2_resolved_source_with_cli_overlays_and_grouped_run(
    text: &str,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
    grouped_run_member: bool,
) -> Result<RunRequestV2> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let mut partial =
            parse_config_v2_partial_source_scoped_with(text, None, false, None, after_render)?;
        if grouped_run_member {
            let context = partial.grouped_seed_context.unwrap_or(
                crate::resolve::options::canonical_options::root::GroupedSeedContext {
                    consistent_seed: true,
                    grouped_run_seed: true,
                },
            );
            partial.grouped_seed_context = Some(
                crate::resolve::options::canonical_options::root::GroupedSeedContext {
                    grouped_run_seed: true,
                    ..context
                },
            );
        }
        materialize_config_v2_partial_with_cli_overlays(partial, model, url, artifact_dir)
    })
}

pub fn materialize_config_v2_partial_with_cli_overlays(
    partial: PartialCanonicalRun,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
) -> Result<RunRequestV2> {
    resolve_config_v2_partial_with_cli_overlays(
        partial,
        model,
        url,
        artifact_dir,
        |plan| crate::resolve::options::config::env::apply_config_env_overlays(plan).map(|_| ()),
        |plan, primary_model| {
            (crate::resolve::config::host::materialization_host()?.prepare)(plan, primary_model)
        },
    )
    .map(PreparedCanonicalRun::into_request)
}

fn resolve_config_v2_partial_with_cli_overlays<A, P>(
    partial: PartialCanonicalRun,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
    apply_environment: A,
    prepare: P,
) -> Result<PreparedCanonicalRun>
where
    A: FnOnce(&mut PartialCanonicalPlan) -> Result<()>,
    P: FnOnce(PartialCanonicalPlan, Option<String>) -> Result<PreparedCanonicalRun>,
{
    let explicit_model = model.map(str::to_owned);
    resolve_config_v2_partial(partial, apply_environment, |mut plan, document_model| {
        // Preserve native ordering: environment, grouped seed fallback,
        // explicit CLI operations, then host preparation.
        if let Some(model) = model {
            plan.apply_flag(
                "--model",
                CanonicalOverlay::ModelItems(vec![ModelItem {
                    name: model.to_owned(),
                    weight: None,
                    ..Default::default()
                }]),
            );
        }
        if let Some(url) = url {
            plan.apply_flag(
                "--url",
                CanonicalOverlay::Endpoint(EndpointOverlay::Urls(AuthoredValue::Explicit(vec![
                    normalize_http_url(url),
                ]))),
            );
        }
        // Applied before prepare so run-identity renders
        // (artifacts.user_files) see the directory the run will actually use.
        if let Some(artifact_dir) = artifact_dir {
            plan.apply_derived(
                "artifact directory",
                CanonicalOverlay::ArtifactDir(artifact_dir),
            );
        }
        prepare(plan, explicit_model.or(document_model))
    })
}

fn bind_phase_diagnostic_shape(error: anyhow::Error, is_list: Option<bool>) -> anyhow::Error {
    match error.downcast_ref::<aiperf_core::config::validate::DatasetTimingValidationError>() {
        Some(timing) => anyhow::Error::new(timing.clone().with_authored_phase_list(is_list)),
        None => error,
    }
}

/// Collect Config-v2 findings that are independent for each authored phase
/// before the canonical validator's fail-fast pass.  Public `config validate`
/// reports these together; profile shares the same refusal without acquiring a
/// second configuration model.
pub fn validate_config_v2_authored_preflight(partial: &PartialCanonicalRun) -> Result<()> {
    let streaming = partial
        .yaml_authored(|overlay| match overlay {
            CanonicalOverlay::Endpoint(EndpointOverlay::Field(
                crate::resolve::options::canonical_options::endpoint::EndpointOp::Streaming(
                    AuthoredValue::Explicit(streaming),
                ),
            )) => Some(*streaming),
            _ => None,
        })
        .unwrap_or(false);
    let mut errors = partial
        .yaml_phases()?
        .unwrap_or_default()
        .iter()
        .filter(|phase| !streaming && phase.common.prefill_concurrency.is_some())
        .map(|phase| {
            format!(
                "Phase '{}': prefill_concurrency requires endpoint.streaming=true",
                phase.common.name
            )
        })
        .collect::<Vec<_>>();
    if let Some(datasets) = partial.yaml_datasets()? {
        for dataset in datasets.iter() {
            let Dataset::File(file) = dataset else {
                continue;
            };
            if let Some(message) = file.format.as_deref().and_then(moved_custom_format_message) {
                errors.push(message);
            }
        }
    }
    if let Some(slos) = partial.yaml_authored(|overlay| match overlay {
        CanonicalOverlay::MetricsField(MetricsOverlay::Slos(slos)) => Some(slos),
        _ => None,
    }) {
        // Shared with `aiperf_core::config::validate::validate` so `config validate`
        // and `profile`'s parent-side static validation refuse the same SLOs;
        // aggregated here so the findings report together with the
        // other per-phase pre-flight findings.
        let metrics = Metrics {
            slos: slos.clone(),
            ..Metrics::default()
        };
        errors.extend(aiperf_core::config::validate::slo_metric_findings(&metrics));
    }
    ensure!(errors.is_empty(), "{}", errors.join("\n"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        MaterializedStaticCoordinate, capture_coordinate_warnings,
        disambiguate_static_coordinate_labels, emit_coordinate_warnings, map_sampling_dimension,
        map_sampling_sweep_coordinates, retire_warmup_for_adaptive_trial,
        sampling_sweep_materialization, static_coordinate_directory_name,
        static_coordinate_directory_names, static_coordinate_label, static_scalar_identity,
        with_qmc_unit_designs,
    };
    use aiperf_core::config::model::config::BenchmarkConfig;
    use aiperf_core::config::model::phase::PhaseRole;
    use serde_json::Value;
    use std::collections::BTreeMap;

    #[test]
    fn warning_capture_buffers_for_successful_admission() {
        let (_, messages) = capture_coordinate_warnings(|| {
            tracing::warn!("captured-preview-warning");
        });
        assert_eq!(messages.len(), 1);
        assert!(messages[0].contains("captured-preview-warning"));
        emit_coordinate_warnings(messages);

        let (result, messages) = capture_coordinate_warnings(|| -> anyhow::Result<()> {
            tracing::warn!("refused-preview-warning");
            anyhow::bail!("refuse preview")
        });
        assert!(result.is_err());
        assert_eq!(messages.len(), 1, "a refused preview discards its buffer");
    }

    fn config_with_warmup() -> BenchmarkConfig {
        serde_json::from_value(serde_json::json!({
            "phases": [
                {
                    "name": "warmup", "kind": "warmup", "type": "concurrency",
                    "concurrency": 1, "requests": 1, "exclude_from_results": true,
                    "seamless": false
                },
                {
                    "name": "profiling", "kind": "profiling", "type": "concurrency",
                    "concurrency": 1, "requests": 1, "exclude_from_results": false,
                    "seamless": false
                }
            ]
        }))
        .expect("config with a warmup phase decodes")
    }

    fn warmup_phases(cfg: &BenchmarkConfig) -> usize {
        cfg.phases.as_ref().map_or(0, |phases| {
            phases
                .iter()
                .filter(|phase| phase.common.kind == Some(PhaseRole::Warmup))
                .count()
        })
    }

    /// The shared trial transform both adaptive paths call after materialization.
    /// A `false` knob must keep warmup on later trials; an implementation that
    /// ignored the flag would retire it everywhere.
    #[test]
    fn adaptive_trial_retires_warmup_only_when_enabled_and_not_first() {
        let mut first = config_with_warmup();
        retire_warmup_for_adaptive_trial(&mut first, 0, true);
        assert_eq!(warmup_phases(&first), 1, "the first trial keeps its warmup");

        let mut later = config_with_warmup();
        retire_warmup_for_adaptive_trial(&mut later, 1, true);
        assert_eq!(warmup_phases(&later), 0, "a later trial retires warmup");

        let mut kept = config_with_warmup();
        retire_warmup_for_adaptive_trial(&mut kept, 1, false);
        assert_eq!(
            warmup_phases(&kept),
            1,
            "an explicit false keeps warmup on later trials"
        );
    }

    /// The oracle renders a coordinate value with Python's `str()` in both the
    /// label (`f"{k}={v}"`) and the directory name (`f"{last}_{v}"`), so a
    /// boolean is `True`/`False` and a null is `None`. The label is hashed into
    /// the per-trial seed material, so a JSON-spelling label would derive
    /// different seeds than the oracle for any boolean-valued sweep.
    #[test]
    fn scalar_identity_uses_the_oracle_python_spelling_for_bool_and_null() {
        assert_eq!(static_scalar_identity(&Value::Bool(true), false), "True");
        assert_eq!(static_scalar_identity(&Value::Bool(false), false), "False");
        assert_eq!(static_scalar_identity(&Value::Null, false), "None");
        // Numbers and strings keep their plain spelling on both sides.
        assert_eq!(static_scalar_identity(&Value::from(5), false), "5");
        assert_eq!(static_scalar_identity(&Value::from(5.0), false), "5.0");
        assert_eq!(static_scalar_identity(&Value::from("abc"), false), "abc");
    }

    #[test]
    fn sampling_kv_bool_and_null_labels_directories_and_trial_seeds_agree() {
        let sweep = crate::resolve::config::sampling::parse_sampling_sweep(&serde_json::json!({
            "type": "sobol", "samples": 3, "labelFormat": "kv",
            "dimensions": [{"path": "variables.tag", "choices": [true, false, null]}]
        }))
        .expect("scalar sampling choices are supported");
        let coordinates =
            map_sampling_sweep_coordinates(&sweep, vec![vec![0.0], vec![0.5], vec![0.9]])
                .expect("map the supplied unit coordinates");
        // Independent SHA-256 fixtures for root 42, trial 0, Python-spelled labels.
        for (index, (coordinate, (scalar, seed))) in coordinates
            .iter()
            .zip([
                ("True", 7_971_883_034_902_742_656),
                ("False", 6_040_608_349_986_119_553),
                ("None", 3_547_884_168_617_527_354),
            ])
            .enumerate()
        {
            assert_eq!(coordinate.label, format!("variables.tag={scalar}"));
            assert_eq!(
                static_coordinate_directory_name(
                    &coordinate.label,
                    &coordinate.values,
                    index,
                    false,
                ),
                format!("tag_{scalar}")
            );
            assert_eq!(
                crate::resolve::config::sweep::derive_trial_seed(42, &coordinate.label, 0),
                seed
            );
        }
    }

    #[test]
    fn value_identical_coordinate_duplicates_keep_plain_labels_and_seed_material() {
        let values = BTreeMap::from([("variables.tag".to_owned(), Value::Bool(true))]);
        let label = static_coordinate_label(&values, false);
        let expected_seed = crate::resolve::config::sweep::derive_trial_seed(42, &label, 0);
        let label_paths = vec!["variables.tag".to_owned()];
        let mut coordinates = vec![
            MaterializedStaticCoordinate {
                label: label.clone(),
                values: values.clone(),
                label_paths: label_paths.clone(),
            },
            MaterializedStaticCoordinate {
                label,
                values,
                label_paths,
            },
        ];

        disambiguate_static_coordinate_labels(&mut coordinates);

        for coordinate in &coordinates {
            assert_eq!(coordinate.label, "variables.tag=True");
            assert_eq!(
                crate::resolve::config::sweep::derive_trial_seed(42, &coordinate.label, 0),
                expected_seed,
                "value-identical duplicates must not change derived trial seeds"
            );
        }
    }

    #[test]
    fn only_label_groups_with_distinct_json_values_are_type_tagged() {
        let mut coordinates = [Value::Bool(true), Value::Bool(true), Value::from("True")]
            .into_iter()
            .map(|value| {
                let values = BTreeMap::from([("variables.tag".to_owned(), value)]);
                let label = static_coordinate_label(&values, false);
                MaterializedStaticCoordinate {
                    label,
                    values,
                    label_paths: vec!["variables.tag".to_owned()],
                }
            })
            .collect::<Vec<_>>();

        disambiguate_static_coordinate_labels(&mut coordinates);

        assert_eq!(
            coordinates
                .iter()
                .map(|coordinate| coordinate.label.as_str())
                .collect::<Vec<_>>(),
            [
                "variables.tag=bool_true",
                "variables.tag=bool_true",
                "variables.tag=string_True",
            ]
        );
    }

    #[test]
    fn qmc_materialization_disambiguates_labels_before_seed_derivation() {
        let sweep = serde_json::json!({
            "type": "sobol", "samples": 2, "labelFormat": "kv",
            "dimensions": [{"path": "variables.tag", "choices": [true, "True"]}]
        });
        let materialization = with_qmc_unit_designs([vec![vec![0.0], vec![0.9]]], || {
            sampling_sweep_materialization(&sweep)
        })
        .expect("materialize the deterministic QMC design");
        let labels = materialization
            .coordinates
            .iter()
            .map(|coordinate| coordinate.label.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            labels,
            ["variables.tag=bool_true", "variables.tag=string_True"]
        );
        let seeds = materialization
            .coordinates
            .iter()
            .map(|coordinate| {
                crate::resolve::config::sweep::derive_trial_seed(42, &coordinate.label, 0)
            })
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(seeds.len(), 2, "distinct cells need distinct trial seeds");
    }

    #[test]
    fn qmc_multi_axis_type_tagged_labels_keep_authored_dimension_order() {
        let sweep = serde_json::json!({
            "type": "sobol", "samples": 2, "labelFormat": "kv",
            "dimensions": [
                {"path": "variables.zeta", "choices": [true, "True"]},
                {"path": "variables.alpha", "choices": ["a"]},
            ]
        });
        let materialization = with_qmc_unit_designs([vec![vec![0.0, 0.0], vec![0.9, 0.0]]], || {
            sampling_sweep_materialization(&sweep)
        })
        .expect("materialize the multi-axis QMC collision");

        assert_eq!(
            materialization
                .coordinates
                .iter()
                .map(|coordinate| coordinate.label.as_str())
                .collect::<Vec<_>>(),
            [
                "variables.zeta=bool_true, variables.alpha=string_a",
                "variables.zeta=string_True, variables.alpha=string_a",
            ]
        );
    }

    #[test]
    fn scalar_directories_disambiguate_case_insensitive_bool_and_null_collisions() {
        let values = [
            Value::Bool(true),
            Value::from("true"),
            Value::Bool(false),
            Value::from("FALSE"),
            Value::Null,
            Value::from("none"),
        ];
        let coordinates = values
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let values = BTreeMap::from([("variables.tag".to_owned(), value)]);
                (static_coordinate_label(&values, false), values, index)
            })
            .collect::<Vec<_>>();
        let names = static_coordinate_directory_names(&coordinates);
        assert_eq!(
            names,
            [
                "tag_bool_true",
                "tag_string_true",
                "tag_bool_false",
                "tag_string_FALSE",
                "tag_None",
                "tag_string_none",
            ]
        );
        let folded = names
            .iter()
            .map(|name| name.to_ascii_lowercase())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(folded.len(), coordinates.len());
    }

    /// An integer range such as
    /// `[0.1, 0.2]` contains no integer, yet the oracle accepts it and its
    /// `max(ceil(lo), min(round(v), floor(hi)))` clamp emits 1, outside the
    /// declared range. The mapper must never hand back an out-of-range
    /// integer even if a caller skips parsing.
    #[test]
    fn empty_integer_range_stays_rejected_and_never_maps_out_of_range() {
        for (scale, lo, hi) in [("linear", 0.1, 0.2), ("log", 0.5, 0.9)] {
            let authored = serde_json::json!({
                "type": "sobol", "samples": 4,
                "dimensions": [{"path": "variables.x", "lo": lo, "hi": hi,
                                 "scale": scale, "kind": "int"}]
            });
            let error = crate::resolve::config::sampling::parse_sampling_sweep(&authored)
                .expect_err("an integer range with no integer must be refused");
            assert!(
                error
                    .to_string()
                    .contains("integer range contains no integers"),
                "{scale}: {error:#}"
            );

            let dimension = crate::resolve::config::sampling::SamplingDimension {
                path: "variables.x".to_owned(),
                lo: Some(lo),
                hi: Some(hi),
                scale: scale.to_owned(),
                kind: "int".to_owned(),
                choices: None,
            };
            for unit in [0.0, 0.25, 0.5, 0.75, 0.999] {
                if let Ok(mapped) = map_sampling_dimension(unit, &dimension) {
                    let integer = mapped
                        .as_f64()
                        .expect("an integer dimension maps to a number");
                    assert!(
                        (lo..=hi).contains(&integer),
                        "{scale}: unit {unit} mapped to {integer}, outside [{lo}, {hi}]"
                    );
                }
            }
        }
    }

    #[test]
    fn boolean_sweep_label_and_directory_match_the_oracle() {
        let values = BTreeMap::from([("endpoint.streaming".to_owned(), Value::Bool(true))]);
        assert_eq!(
            static_coordinate_label(&values, false),
            "endpoint.streaming=True"
        );
        assert_eq!(
            static_coordinate_directory_name("endpoint.streaming=True", &values, 0, false),
            "streaming_True"
        );
        let values = BTreeMap::from([("endpoint.streaming".to_owned(), Value::Bool(false))]);
        assert_eq!(
            static_coordinate_directory_name("endpoint.streaming=False", &values, 0, false),
            "streaming_False"
        );
    }
}

#[cfg(test)]
mod resolution_tests {
    use super::*;

    fn prepare_with_registry_guard(
        plan: PartialCanonicalPlan,
        _primary_model: Option<String>,
    ) -> Result<PreparedCanonicalRun> {
        struct RejectSampledConnectionLimit;

        impl aiperf_core::registry::registry_option::RegistryOptionValidation
            for RejectSampledConnectionLimit
        {
            fn validate_registry_options(
                &self,
                run: &aiperf_core::config::model::run::BenchmarkRun,
            ) -> std::result::Result<(), aiperf_core::registry::registry_option::RegistryDiagnostic>
            {
                use aiperf_core::registry::registry_option::{
                    CanonicalOptionId, RegistryCategory, RegistryComponentId, RegistryDiagnostic,
                    RegistryRuleId, RegistrySubject,
                };

                if run
                    .cfg
                    .endpoint
                    .as_ref()
                    .is_some_and(|endpoint| endpoint.connection_limit == 7)
                {
                    return Err(RegistryDiagnostic::new(
                        CanonicalOptionId::new("endpoint.streaming").unwrap(),
                        RegistrySubject::new(
                            RegistryCategory::Endpoint,
                            RegistryComponentId::new("chat").unwrap(),
                        ),
                        RegistryRuleId::new("test.connection_limit").unwrap(),
                        "test registry rejects the sampled connection limit",
                    ));
                }
                Ok(())
            }
        }

        let catalog = crate::resolve::options::canonical_plan::PlanningCatalog {
            registry_options: &RejectSampledConnectionLimit,
            ..crate::resolve::options::canonical_plan::testing_catalog()
        };
        plan.prepare(
            &mut crate::resolve::options::canonical_plan::TestTransportDetector,
            catalog,
        )
    }

    #[linkme::distributed_slice(crate::resolve::config::host::MATERIALIZATION_HOSTS)]
    static TEST_MATERIALIZATION_HOST: crate::resolve::config::host::MaterializationHost =
        crate::resolve::config::host::MaterializationHost {
            prepare: prepare_with_registry_guard,
        };

    fn adaptive_source(path: &str) -> String {
        let mut source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  tokenizer: {name: builtin}\n  dataset: {name: main, type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}, turns: {mean: 2, stddev: 0}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: adaptive_search\n  planner: optuna\n  maxIterations: 2\n  nInitialPoints: 1\n  searchSpace:\n    - {path: ".to_owned();
        source.push_str(path);
        source.push_str(", lo: 1, hi: 9, kind: int}\n  objectives:\n    - {metric: output_token_throughput, direction: maximize}\n");
        source
    }

    #[test]
    fn adaptive_declared_axis_outranks_environment_overlay() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::adaptive_declared_axis_outranks_environment_overlay"
            ),
            &[("AIPERF_DATASET__TURNS__MEAN", Some("9"))],
        ) {
            return;
        }
        let parameters = BTreeMap::from([("datasets.main.turns.mean".to_owned(), Value::from(3))]);
        let request = materialize_config_v2_dynamic_suggestion(
            &adaptive_source("datasets.main.turns.mean"),
            &parameters,
            false,
            None,
            None,
        )
        .expect("the declared adaptive proposal materializes");
        let Dataset::Synthetic(dataset) = &request.run.cfg.datasets.as_ref().expect("dataset")[0]
        else {
            panic!("expected the synthetic dataset")
        };
        assert_eq!(
            dataset.turns.as_ref().and_then(|turns| turns.mean),
            Some(3.0),
            "the authored adaptive proposal must outrank the environment"
        );
    }

    #[test]
    fn adaptive_generic_write_reruns_registry_validation() {
        let parameters = BTreeMap::from([("endpoint.connection_limit".to_owned(), Value::from(7))]);
        let error = materialize_config_v2_dynamic_suggestion(
            &adaptive_source("endpoint.connection_limit"),
            &parameters,
            false,
            None,
            None,
        )
        .expect_err("the registry must see the connection limit created by the proposal");
        assert!(
            error.chain().any(|cause| {
                cause
                    .to_string()
                    .contains("test registry rejects the sampled connection limit")
            }),
            "{error:?}"
        );
    }

    fn partial() -> PartialCanonicalRun {
        parse_config_v2_partial_source(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
        )
        .unwrap()
    }

    #[test]
    fn injected_resolution_applies_overlays_before_preparing_without_a_global_host() {
        let calls = std::cell::RefCell::new(Vec::new());
        let error = resolve_config_v2_partial(
            partial(),
            |_| {
                calls.borrow_mut().push("overlays");
                Ok(())
            },
            |_, model| {
                calls.borrow_mut().push("prepare");
                assert_eq!(model.as_deref(), Some("mock-model"));
                anyhow::bail!("injected preparation stopped")
            },
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("injected preparation stopped"));
        assert_eq!(*calls.borrow(), ["overlays", "prepare"]);
    }

    #[test]
    fn native_grouped_seed_precedes_explicit_cli_operations() {
        use crate::resolve::options::canonical_options::root::GroupedSeedContext;

        let mut partial = partial();
        partial.grouped_seed_context = Some(GroupedSeedContext {
            consistent_seed: true,
            grouped_run_seed: true,
        });
        let error = resolve_config_v2_partial_with_cli_overlays(
            partial,
            Some("cli-model"),
            Some("http://127.0.0.1:8001"),
            Some("artifacts/native-order".into()),
            |plan| {
                assert_eq!(plan.clone().scheduling_seed()?, None);
                Ok(())
            },
            |plan, model| {
                assert_eq!(plan.clone().scheduling_seed()?, Some(42));
                assert_eq!(model.as_deref(), Some("cli-model"));
                let operations = plan
                    .sourced_operations()
                    .filter_map(|(_, overlay)| match overlay {
                        CanonicalOverlay::RandomSeed(_) => Some("seed"),
                        CanonicalOverlay::ModelItems(_) => Some("model"),
                        CanonicalOverlay::Endpoint(_) => Some("endpoint"),
                        CanonicalOverlay::ArtifactDir(_) => Some("artifacts"),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    &operations[operations.len() - 4..],
                    ["seed", "model", "endpoint", "artifacts"]
                );
                anyhow::bail!("native-order preparation stopped")
            },
        )
        .err()
        .unwrap();
        assert_eq!(error.to_string(), "native-order preparation stopped");
    }

    #[test]
    fn injected_overlay_error_never_reaches_preparation() {
        let error = resolve_config_v2_partial(
            partial(),
            |_| anyhow::bail!("injected overlay stopped"),
            |_, _| panic!("preparation must not follow failed overlays"),
        )
        .err()
        .unwrap();
        assert_eq!(error.to_string(), "injected overlay stopped");
    }
}
