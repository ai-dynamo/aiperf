// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep-variation row collection for the index's bootstrap walk.
//!
//! Mirrors the sweep half of the Python AIPerf operator's runs-index module:
//! `_select_sweep_rows` picks the strategy aggregate, then the legacy
//! `per_combination_metrics` in `aggregate.json`, then the Kubernetes
//! `children.json` + per-child export path. Rows are grouped by
//! `variation_idx`, aggregated across trials, and ranked against
//! `pareto_optimal` / `best_configurations`.
//!
//! The ranking match is heuristic by design and keeps all three fallbacks
//! (variation index, hashed `parameters`, `(variation_label, trial_index)`),
//! because the Kubernetes children path carries no parameter dicts to hash.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_results::results_layout::{
    is_epoch_key, is_single_safe_component, read_children_manifest,
};
use serde_json::{Map, Value};

use crate::runs_index::error::IndexError;
use crate::runs_index::layout::find_summary_path;
use crate::runs_index::schema::{NARROW_METRICS, NARROW_STATS};
use crate::runs_index::{read_json_artifact, zstd_compress_json};

/// One collected sweep variation row: `(variation_idx, values, metrics, blob)`.
pub(crate) struct SweepRow {
    /// `variation_idx` as authored; coerced to an integer when grouped.
    pub idx: Value,
    /// The swept parameter values (plus `variation_label`/`trial_index`).
    pub variation_values: Value,
    /// Normalized per-combination metrics.
    pub metrics: Value,
    /// The opaque per-row blob written to `metrics_json`.
    pub row_blob: Value,
}

/// The `mode` column value: the trailing dotted segment of the aggregate's
/// declared mode, defaulting to `INDEPENDENT`.
pub(crate) fn sweep_mode(agg: &Value) -> String {
    let metadata = agg
        .get("metadata")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let mode = metadata
        .get("mode")
        .filter(|value| value_is_truthy(value))
        .or_else(|| {
            metadata
                .get("sweep_mode")
                .filter(|value| value_is_truthy(value))
        });
    let text = match mode {
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
        None => "INDEPENDENT".to_owned(),
    };
    text.rsplit('.').next().unwrap_or(&text).to_owned()
}

/// Rows from the legacy `per_combination_metrics` shape.
pub(crate) fn legacy_sweep_rows(agg: &Value) -> Vec<SweepRow> {
    let mut rows = Vec::new();
    let Some(entries) = agg.get("per_combination_metrics").and_then(Value::as_array) else {
        return rows;
    };
    for row in entries {
        let Some(row) = row.as_object() else {
            continue;
        };
        let Some(idx) = row.get("variation_idx") else {
            continue;
        };
        if idx.is_null() {
            continue;
        }
        rows.push(SweepRow {
            idx: idx.clone(),
            variation_values: row
                .get("variation_values")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new())),
            metrics: normalize_sweep_metrics(
                &row.get("metrics")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new())),
            ),
            row_blob: Value::Object(row.clone()),
        });
    }
    rows
}

/// Load the strategy aggregate archive for an epoch dir, if one exists.
///
/// The first archive that carries a non-empty `per_combination_metrics` list
/// wins; otherwise the first parseable archive is returned.
pub(crate) fn load_strategy_sweep_aggregate(epoch_dir: &Path) -> Option<Value> {
    let aggregate_dir = epoch_dir.join("sweep_aggregate");
    let mut loaded: Vec<Value> = Vec::new();
    for filename in [
        "profile_export_aiperf_sweep.json",
        "profile_export_aiperf_aggregate.json",
    ] {
        let Some(doc) = read_json_artifact(&aggregate_dir.join(filename)) else {
            continue;
        };
        if !doc.is_object() {
            continue;
        }
        if doc
            .get("per_combination_metrics")
            .and_then(Value::as_array)
            .is_some_and(|rows| !rows.is_empty())
        {
            return Some(doc);
        }
        loaded.push(doc);
    }
    loaded.into_iter().next()
}

/// Rows from a strategy aggregate, falling back to the array index when a row
/// omits `variation_idx`.
pub(crate) fn strategy_sweep_rows(agg: &Value) -> Vec<SweepRow> {
    let mut rows = Vec::new();
    let Some(entries) = agg.get("per_combination_metrics").and_then(Value::as_array) else {
        return rows;
    };
    for (fallback_idx, row) in entries.iter().enumerate() {
        let Some(row) = row.as_object() else {
            continue;
        };
        let idx = row
            .get("variation_idx")
            .cloned()
            .unwrap_or_else(|| Value::from(fallback_idx));
        let values = row
            .get("variation_values")
            .filter(|value| value_is_truthy(value))
            .or_else(|| row.get("parameters").filter(|value| value_is_truthy(value)))
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        rows.push(SweepRow {
            idx,
            variation_values: values,
            metrics: normalize_sweep_metrics(
                &row.get("metrics")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new())),
            ),
            row_blob: Value::Object(row.clone()),
        });
    }
    rows
}

/// `<base>` for an epoch dir at `<base>/<ns>/<sweeps>/<name>/<epoch>/`.
///
/// `ancestors()` yields the path itself first, so the base is four levels up.
pub(crate) fn results_base_from_sweep_epoch_dir(epoch_dir: &Path) -> Option<PathBuf> {
    epoch_dir.ancestors().nth(4).map(Path::to_path_buf)
}

/// Read and decode one run's summary export, or `None` when unreadable.
fn load_profile_export(run_path: &Path) -> Option<Value> {
    let summary_path = find_summary_path(run_path)?;
    read_json_artifact(&summary_path)
}

/// Build the `variation_values` payload for one child row.
///
/// The swept parameters are the point of the column; `variation_label` is kept
/// so a row stays identifiable when no values were captured, and a
/// `__aiperf_truncated__` marker is dropped rather than stored because it
/// states that the values are unknown.
fn child_variation_values(child: &Value) -> Value {
    let mut values = Map::new();
    let raw = child.get("variation_values");
    let parsed = match raw {
        Some(Value::String(text)) if !text.is_empty() => serde_json::from_str::<Value>(text).ok(),
        Some(other) => Some(other.clone()),
        None => None,
    };
    if let Some(Value::Object(map)) = parsed
        && !map.get("__aiperf_truncated__").is_some_and(value_is_truthy)
    {
        for (key, value) in map {
            values.insert(key, value);
        }
    }
    if let Some(label) = child
        .get("variation_label")
        .filter(|value| value_is_truthy(value))
    {
        values.insert("variation_label".to_owned(), label.clone());
    }
    if let Some(trial_index) = child.get("trial_index").filter(|value| !value.is_null()) {
        values.insert("trial_index".to_owned(), trial_index.clone());
    }
    Value::Object(values)
}

/// One parsed `children.json` entry.
struct ParsedChild {
    idx: i64,
    namespace: String,
    name: String,
    child_epoch: String,
    child: Value,
}

/// Parse the `children.json` manifest, returning the parsed children and the
/// per-`variation_idx` manifest counts.
fn parse_child_sweep_manifest(
    epoch_dir: &Path,
    children: &[Value],
) -> (Vec<ParsedChild>, BTreeMap<i64, usize>) {
    let fallback_namespace = epoch_dir
        .ancestors()
        .nth(3)
        .and_then(|path| path.file_name())
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_owned();
    let mut parsed = Vec::new();
    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    for child in children {
        let Some(child_map) = child.as_object() else {
            continue;
        };
        let Some(idx) = child_map.get("variation_index").and_then(coerce_idx) else {
            continue;
        };
        let namespace = child_map
            .get("namespace")
            .filter(|value| value_is_truthy(value))
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_else(|| fallback_namespace.clone());
        let Some(name) = child_map.get("name").and_then(Value::as_str) else {
            continue;
        };
        let child_epoch = child_map
            .get("child_run_epoch")
            .filter(|value| value_is_truthy(value))
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        if child_epoch.is_empty() {
            continue;
        }
        // `namespace`, `name`, and `child_epoch` become path components of the
        // child export join in `child_sweep_rows`, and all three are read from
        // the controller-served `children.json` (tenant-controlled input):
        // fence them to single safe components and the run-epoch grammar so a
        // hostile manifest cannot redirect the join outside `<base>` and import
        // another directory's export.
        if !is_single_safe_component(&namespace)
            || !is_single_safe_component(name)
            || !is_epoch_key(&child_epoch)
        {
            continue;
        }
        parsed.push(ParsedChild {
            idx,
            namespace,
            name: name.to_owned(),
            child_epoch,
            child: Value::Object(child_map.clone()),
        });
        *counts.entry(idx).or_insert(0) += 1;
    }
    (parsed, counts)
}

/// Rows assembled from `children.json` plus each child's summary export.
///
/// A `variation_idx` that appears more than once in the manifest but did not
/// fully load is dropped entirely: a partial child export must not be indexed
/// as if it were the whole group.
pub(crate) fn child_sweep_rows(epoch_dir: &Path) -> Vec<SweepRow> {
    let Some(base) = results_base_from_sweep_epoch_dir(epoch_dir) else {
        // A shallow or relative epoch dir cannot name a results base, so the
        // child-export join has nowhere to go. Say so: silently returning no
        // rows would look like an epoch with no children.
        tracing::warn!(
            path = %epoch_dir.display(),
            "runs index: cannot derive the results base from a sweep epoch dir \
             (expected <base>/<ns>/sweeps/<name>/<epoch>); dropping its children"
        );
        return Vec::new();
    };
    // The manifest read is bounded (`read_bounded_archive`): the index walks a
    // shared results volume, and an oversized record must be skipped rather
    // than allocated.
    let Some(doc) = read_json_artifact(&epoch_dir.join("children.json")) else {
        return Vec::new();
    };
    let Some(children) = doc.get("children").and_then(Value::as_array) else {
        return Vec::new();
    };

    let (parsed_children, manifest_counts) = parse_child_sweep_manifest(epoch_dir, children);

    let mut rows = Vec::new();
    let mut loaded_counts: BTreeMap<i64, usize> = BTreeMap::new();
    for parsed in &parsed_children {
        let run_path = base
            .join(&parsed.namespace)
            .join(&parsed.name)
            .join(&parsed.child_epoch);
        let Some(summary) = load_profile_export(&run_path) else {
            continue;
        };
        let metrics_payload = summary
            .get("metrics")
            .filter(|value| value.is_object())
            .cloned()
            .unwrap_or_else(|| summary.clone());
        let mut blob = Map::new();
        blob.insert("child".to_owned(), parsed.child.clone());
        if let Some(terminal) = crate::runs_index::read_run_terminal_state(&run_path) {
            blob.insert("terminal_phase".to_owned(), Value::String(terminal.phase));
        }
        blob.insert("metrics".to_owned(), summary);
        rows.push(SweepRow {
            idx: Value::from(parsed.idx),
            variation_values: child_variation_values(&parsed.child),
            metrics: normalize_sweep_metrics(&metrics_payload),
            row_blob: Value::Object(blob),
        });
        *loaded_counts.entry(parsed.idx).or_insert(0) += 1;
    }

    let incomplete: HashSet<i64> = manifest_counts
        .iter()
        .filter(|(idx, count)| {
            **count > 1 && loaded_counts.get(idx).copied().unwrap_or(0) != **count
        })
        .map(|(idx, _)| *idx)
        .collect();
    if !incomplete.is_empty() {
        // Report in manifest-count order rather than HashSet iteration order.
        for (idx, expected) in &manifest_counts {
            if incomplete.contains(idx) {
                tracing::warn!(
                    path = %epoch_dir.display(),
                    variation_idx = idx,
                    expected_trials = expected,
                    loaded_trials = loaded_counts.get(idx).copied().unwrap_or(0),
                    "runs index sweep degraded: omitting incomplete variation"
                );
            }
        }
        rows.retain(|row| {
            !row.idx
                .as_i64()
                .is_some_and(|idx| incomplete.contains(&idx))
        });
    }
    rows
}

/// A child run's `(namespace, job_id, epoch)`.
pub(crate) type ChildRef = (String, String, String);

/// Extract `(namespace, job_id, epoch)` of the child run from a row blob.
///
/// The reference becomes path components of a read under the results base
/// (the child's ready marker, in the disk reconcile), and legacy and strategy
/// aggregate rows copy it verbatim from a workload-written archive. So it is
/// fenced here, for every row source, to single safe components and the
/// run-epoch grammar — the same fence `children.json` entries pass. Without
/// it an absolute or `..` component would redirect the read outside the base
/// (`Path::join` replaces the base on an absolute component). An unsafe
/// reference is treated as no reference. [`select_sweep_rows`] additionally
/// requires every safe reference to match the exact parent epoch and variation
/// in the typed manifest, so a safe-named unrelated run cannot attest success.
///
/// The child namespace is not required to equal the sweep's: `children.json`
/// legitimately names a child namespace of its own.
pub(crate) fn child_ref_from_row_blob(row_blob: &Value) -> Option<ChildRef> {
    let child = row_blob.get("child")?.as_object()?;
    let namespace = child.get("namespace").and_then(Value::as_str)?;
    let name = child.get("name").and_then(Value::as_str)?;
    let epoch = child.get("child_run_epoch").and_then(Value::as_str)?;
    if !is_single_safe_component(namespace)
        || !is_single_safe_component(name)
        || !is_epoch_key(epoch)
    {
        return None;
    }
    Some((namespace.to_owned(), name.to_owned(), epoch.to_owned()))
}

/// Drop `trial_index` so trials of one parameter point collapse together.
pub(crate) fn stable_variation_values(values: &Value) -> Value {
    let Some(map) = values.as_object() else {
        return values.clone();
    };
    let mut stable = map.clone();
    stable.remove("trial_index");
    Value::Object(stable)
}

/// Mean of the finite numeric entries, or `None` when none are usable.
fn mean_finite_numeric(values: &[Value]) -> Option<f64> {
    let finite: Vec<f64> = values
        .iter()
        .filter_map(Value::as_f64)
        .filter(|value| value.is_finite())
        .collect();
    if finite.is_empty() {
        return None;
    }
    Some(finite.iter().sum::<f64>() / finite.len() as f64)
}

/// Aggregate per-trial metrics into one entry per metric.
fn aggregate_sweep_metrics(trial_metrics: &[Value]) -> Value {
    let mut aggregated = Map::new();
    for name in NARROW_METRICS {
        let metric_trials: Vec<&Value> = trial_metrics
            .iter()
            .filter_map(|metrics| metrics.get(name))
            .filter(|value| value.is_object())
            .collect();
        if metric_trials.is_empty() {
            continue;
        }
        let mut entry = Map::new();
        for stat in NARROW_STATS {
            let samples: Vec<Value> = metric_trials
                .iter()
                .map(|trial| trial.get(stat).cloned().unwrap_or(Value::Null))
                .collect();
            if let Some(mean) = mean_finite_numeric(&samples) {
                entry.insert(stat.to_owned(), Value::from(mean));
            }
        }
        let units: Vec<&str> = metric_trials
            .iter()
            .filter_map(|trial| trial.get("unit"))
            .filter(|unit| !unit.is_null())
            .filter_map(Value::as_str)
            .collect();
        if let Some(first) = units.first()
            && units.iter().all(|unit| unit == first)
        {
            entry.insert("unit".to_owned(), Value::String((*first).to_owned()));
        }
        if !entry.is_empty() {
            aggregated.insert(name.to_owned(), Value::Object(entry));
        }
    }
    Value::Object(aggregated)
}

/// The row one grouped `variation_idx` collapses to.
pub(crate) struct AggregatedVariation {
    pub(crate) variation_values: Value,
    pub(crate) metrics: Value,
    /// The single trial's child run; `None` for multiple trials, whose
    /// references stay with each trial entry in the blob.
    pub(crate) child_ref: Option<ChildRef>,
    /// The variation's phase: the single trial's child phase, or the phase
    /// every trial of a multi-trial variation shares. `None` when no trial
    /// names a child, or when the trials' outcomes differ — each trial entry
    /// then carries its own `phase`.
    pub(crate) phase: Option<String>,
    pub(crate) metrics_blob: Vec<u8>,
}

/// `variation_idx` → the children attested by this exact sweep epoch.
///
/// The typed manifest is the lineage authority. Its embedded epoch must match
/// the directory holding it, and each reference must still pass the path fence.
/// An absent, malformed, or cross-epoch manifest yields no attested linkage.
pub(crate) fn manifest_children_by_variation(epoch_dir: &Path) -> BTreeMap<i64, Vec<ChildRef>> {
    let mut map: BTreeMap<i64, Vec<ChildRef>> = BTreeMap::new();
    let Some(parent_epoch) = epoch_dir.file_name().and_then(|name| name.to_str()) else {
        return map;
    };
    let Ok(Some(manifest)) = read_children_manifest(epoch_dir) else {
        return map;
    };
    if manifest.sweep_run_epoch != parent_epoch {
        return map;
    }
    for child in manifest.children {
        if !is_single_safe_component(&child.namespace)
            || !is_single_safe_component(&child.name)
            || !is_epoch_key(&child.child_run_epoch)
        {
            continue;
        }
        map.entry(child.variation_index).or_default().push((
            child.namespace,
            child.name,
            child.child_run_epoch,
        ));
    }
    map
}

/// The phase every child shares, or `None` when they disagree or there are
/// none. Mirrors the multi-trial rule: agreement on one terminal phase is an
/// outcome, disagreement is not.
fn shared_child_phase(
    children: &[ChildRef],
    child_phase: &mut dyn FnMut(&ChildRef) -> Result<String, IndexError>,
) -> Result<Option<String>, IndexError> {
    let mut phases = Vec::with_capacity(children.len());
    for child in children {
        phases.push(child_phase(child)?);
    }
    Ok(match phases.split_first() {
        Some((first, rest)) if rest.iter().all(|phase| phase == first) => Some(first.clone()),
        _ => None,
    })
}

/// Collapse one `variation_idx`'s trial rows into the row that is upserted.
///
/// A single trial passes through unchanged; multiple trials store an
/// aggregation blob recording each trial, including its child run's phase as
/// `child_phase` resolves it, so a known per-trial outcome survives the
/// collapse. A `child_phase` error fails the whole variation.
///
/// `manifest_children` is the fallback linkage for a row that names no child
/// (a strategy aggregate row). The variation's phase is then the phase its
/// manifest children share, and a single manifest child becomes the row's
/// `child_ref`. With neither a row child nor a manifest child the phase stays
/// `None`: an aggregate row proves a coordinate was aggregated, never that it
/// succeeded.
pub(crate) fn aggregate_sweep_rows(
    variation_idx: i64,
    rows: &[SweepRow],
    child_phase: &mut dyn FnMut(&ChildRef) -> Result<String, IndexError>,
    manifest_children: &[ChildRef],
) -> Result<AggregatedVariation, IndexError> {
    let Some(first) = rows.first() else {
        return Err(IndexError::Payload(format!(
            "sweep variation {variation_idx} has no rows"
        )));
    };
    // Python's dict(None) fails in _stable_variation_values. Reject at the
    // grouped-upsert boundary, not collection, so source selection and group
    // membership stay unchanged and only this variation is skipped.
    if rows.iter().any(|row| row.variation_values.is_null()) {
        return Err(IndexError::Payload(
            "sweep variation values cannot be null".to_owned(),
        ));
    }
    let variation_values = stable_variation_values(&first.variation_values);
    if rows.len() == 1 {
        let child_ref = child_ref_from_row_blob(&first.row_blob);
        let (child_ref, phase) = match child_ref {
            Some(child) => {
                let phase = child_phase(&child)?;
                (Some(child), Some(phase))
            }
            None => {
                // A single manifest child is the variation's own run; record it
                // so the row keeps the linkage a later reconcile reads.
                let child_ref = match manifest_children {
                    [only] => Some(only.clone()),
                    _ => None,
                };
                (
                    child_ref,
                    shared_child_phase(manifest_children, child_phase)?,
                )
            }
        };
        return Ok(AggregatedVariation {
            variation_values,
            metrics: first.metrics.clone(),
            child_ref,
            phase,
            metrics_blob: zstd_compress_json(
                &aiperf_core::model::exchange::redact::redact_endpoint_spec(&first.row_blob),
            )?,
        });
    }

    let mut trial_entries = Vec::with_capacity(rows.len());
    let mut trial_phases: Vec<Option<String>> = Vec::with_capacity(rows.len());
    for row in rows {
        let mut trial = Map::new();
        trial.insert("variation_values".to_owned(), row.variation_values.clone());
        trial.insert(
            "stable_variation_values".to_owned(),
            stable_variation_values(&row.variation_values),
        );
        trial.insert("metrics".to_owned(), row.metrics.clone());
        trial.insert("row".to_owned(), row.row_blob.clone());
        let child_ref = child_ref_from_row_blob(&row.row_blob);
        let phase = child_ref.as_ref().map(&mut *child_phase).transpose()?;
        if let Some((namespace, job_id, epoch)) = child_ref {
            let mut reference = Map::new();
            reference.insert("namespace".to_owned(), Value::String(namespace));
            reference.insert("job_id".to_owned(), Value::String(job_id));
            reference.insert("epoch".to_owned(), Value::String(epoch));
            trial.insert("child_ref".to_owned(), Value::Object(reference));
        }
        if let Some(phase) = &phase {
            trial.insert("phase".to_owned(), Value::String(phase.clone()));
        }
        trial_phases.push(phase);
        trial_entries.push(Value::Object(trial));
    }

    let mut aggregate_blob = Map::new();
    aggregate_blob.insert(
        "aggregation_method".to_owned(),
        Value::String("mean_finite_numeric_default_compare_metrics".to_owned()),
    );
    aggregate_blob.insert("variation_idx".to_owned(), Value::from(variation_idx));
    aggregate_blob.insert("variation_values".to_owned(), variation_values.clone());
    aggregate_blob.insert("trial_count".to_owned(), Value::from(rows.len()));
    aggregate_blob.insert("trials".to_owned(), Value::Array(trial_entries));

    let shared_phase = match trial_phases.split_first() {
        Some((Some(first), rest)) if rest.iter().all(|phase| phase.as_ref() == Some(first)) => {
            Some(first.clone())
        }
        // No trial row names a child (a strategy aggregate): the manifest
        // carries this variation's trials.
        _ if trial_phases.iter().all(Option::is_none) => {
            shared_child_phase(manifest_children, child_phase)?
        }
        _ => None,
    };
    let trial_metrics: Vec<Value> = rows.iter().map(|row| row.metrics.clone()).collect();
    Ok(AggregatedVariation {
        variation_values,
        metrics: aggregate_sweep_metrics(&trial_metrics),
        child_ref: None,
        phase: shared_phase,
        metrics_blob: zstd_compress_json(
            &aiperf_core::model::exchange::redact::redact_endpoint_spec(&Value::Object(
                aggregate_blob,
            )),
        )?,
    })
}

/// Canonical bytes of a values object, used as a hash key for parameter match.
///
/// The oracle hashes with `orjson.dumps(values, option=orjson.OPT_SORT_KEYS)`,
/// so key order must not affect the key. `serde_json`'s object map is only
/// key-sorted when the `preserve_order` feature is off; workspace feature
/// unification turns it on for every binary that also links `aiperf-core`,
/// and then a plain `to_vec` hashes the document's insertion order instead.
/// Sorting here keeps the two sides of a comparison canonical regardless.
fn variation_key(values: &Value) -> Vec<u8> {
    serde_json::to_vec(&canonical_json(values)).unwrap_or_default()
}

/// Recursively sort every object's keys, matching `OPT_SORT_KEYS`.
fn canonical_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| (key.clone(), canonical_json(value)))
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(canonical_json).collect()),
        other => other.clone(),
    }
}

/// Hash the `parameters` sub-dict of each entry of a `best_configurations` map.
fn best_parameter_keys(best_configurations: &Value) -> HashSet<Vec<u8>> {
    let Some(map) = best_configurations.as_object() else {
        return HashSet::new();
    };
    let mut keys = HashSet::new();
    for item in map.values() {
        if let Some(parameters) = item.get("parameters").filter(|value| value.is_object()) {
            keys.insert(variation_key(parameters));
        }
    }
    keys
}

/// Hash the `parameters` sub-dict of each entry of a list.
fn parameter_keys(entries: &Value) -> HashSet<Vec<u8>> {
    let Some(list) = entries.as_array() else {
        return HashSet::new();
    };
    list.iter()
        .filter_map(|entry| entry.get("parameters"))
        .filter(|value| value.is_object())
        .map(variation_key)
        .collect()
}

/// `(variation_label, trial_index)` pairs, the shape child rows carry.
fn label_keys(entries: &Value) -> HashSet<(String, Option<i64>)> {
    let Some(list) = entries.as_array() else {
        return HashSet::new();
    };
    list.iter()
        .filter_map(Value::as_object)
        .filter_map(|entry| {
            let label = label_key(entry.get("variation_label")?)?;
            let trial = entry.get("trial_index").and_then(Value::as_i64);
            Some((label, trial))
        })
        .collect()
}

/// Canonical string form of a `variation_label` value, or `None` when absent
/// or null. Non-string labels are serialized so both sides of a comparison use
/// the same representation.
fn label_key(value: &Value) -> Option<String> {
    if value.is_null() {
        return None;
    }
    match value.as_str() {
        Some(text) => Some(text.to_owned()),
        None => serde_json::to_string(value).ok(),
    }
}

/// Rank every indexed row against the aggregate's Pareto and best sets.
pub(crate) fn sweep_rankings(
    agg: &Value,
    indexed_rows: &[(i64, Value)],
) -> Vec<(i64, Option<i64>, bool)> {
    let pareto = agg
        .get("pareto_optimal")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    // `best_configurations` is the analyzer's OBJECT
    // (`{"best_throughput": {...}, "best_latency_p99": {...}}`, see
    // `SweepAnalyzer._compute_best_configurations` and
    // `aiperf_results::export::aggregate_sweep`), not a list. The oracle
    // reads it raw and only `_best_parameter_keys` consumes it, so the map's
    // parameter sub-dicts are the one match set that can be non-empty. The
    // list-shaped views below are derived from the raw value the same way the
    // oracle's `for b in best` behaves: iterating an object yields its keys,
    // which are strings and therefore never match an index or a label.
    let best_value = agg
        .get("best_configurations")
        .cloned()
        .unwrap_or(Value::Null);
    let best = best_value.as_array().cloned().unwrap_or_default();

    let pareto_idxs: HashSet<i64> = pareto
        .iter()
        .filter_map(|entry| entry.get("variation_idx"))
        .filter_map(coerce_idx)
        .collect();
    let best_idxs: HashSet<i64> = best
        .iter()
        .filter_map(|entry| entry.get("variation_idx"))
        .filter_map(coerce_idx)
        .collect();
    let pareto_param_keys = parameter_keys(&Value::Array(pareto.clone()));
    let best_param_keys = best_parameter_keys(&best_value);
    let pareto_labels = label_keys(&Value::Array(pareto.clone()));
    let best_entries: Vec<Value> = best
        .iter()
        .map(|entry| {
            entry
                .get("parameters")
                .filter(|value| value.is_object())
                .cloned()
                .unwrap_or_else(|| entry.clone())
        })
        .collect();
    let best_labels = label_keys(&Value::Array(best_entries));

    if pareto_idxs.is_empty()
        && best_idxs.is_empty()
        && pareto_param_keys.is_empty()
        && best_param_keys.is_empty()
        && pareto_labels.is_empty()
        && best_labels.is_empty()
    {
        return Vec::new();
    }

    let mut rankings = Vec::with_capacity(indexed_rows.len());
    for (idx, variation_values) in indexed_rows {
        let key = variation_key(variation_values);
        let label = variation_values
            .get("variation_label")
            .and_then(label_key)
            .map(|label| {
                (
                    label,
                    variation_values.get("trial_index").and_then(Value::as_i64),
                )
            });
        let label_match = label
            .as_ref()
            .is_some_and(|label| pareto_labels.contains(label));
        let on_front = pareto_idxs.contains(idx) || pareto_param_keys.contains(&key) || label_match;
        let best_match = label
            .as_ref()
            .is_some_and(|label| best_labels.contains(label));
        rankings.push((
            *idx,
            if on_front { Some(0) } else { None },
            best_idxs.contains(idx) || best_param_keys.contains(&key) || best_match,
        ));
    }
    rankings
}

/// Pick the row source for an epoch dir: strategy, then legacy, then children.
/// Child references copied from an aggregate are only lineage candidates until
/// the parent epoch's typed manifest confirms the exact variation and run.
pub(crate) fn select_sweep_rows(epoch_dir: &Path, parent_agg: &Value) -> (Value, Vec<SweepRow>) {
    let (aggregate, mut rows) = if let Some(strategy_agg) = load_strategy_sweep_aggregate(epoch_dir)
    {
        let strategy_rows = strategy_sweep_rows(&strategy_agg);
        if !strategy_rows.is_empty() {
            (strategy_agg, strategy_rows)
        } else {
            select_legacy_or_child_rows(epoch_dir, parent_agg)
        }
    } else {
        select_legacy_or_child_rows(epoch_dir, parent_agg)
    };
    let attested_children = manifest_children_by_variation(epoch_dir);
    for row in &mut rows {
        let Some(child) = child_ref_from_row_blob(&row.row_blob) else {
            continue;
        };
        let attested = coerce_idx(&row.idx)
            .and_then(|idx| attested_children.get(&idx))
            .is_some_and(|children| children.contains(&child));
        if !attested && let Some(blob) = row.row_blob.as_object_mut() {
            blob.remove("child");
        }
    }
    (aggregate, rows)
}

fn select_legacy_or_child_rows(epoch_dir: &Path, parent_agg: &Value) -> (Value, Vec<SweepRow>) {
    let legacy_rows = legacy_sweep_rows(parent_agg);
    if !legacy_rows.is_empty() {
        return (parent_agg.clone(), legacy_rows);
    }
    (parent_agg.clone(), child_sweep_rows(epoch_dir))
}

/// Group rows by their coerced `variation_idx`, dropping uncoercible rows.
pub(crate) fn group_sweep_rows(rows: Vec<SweepRow>) -> BTreeMap<i64, Vec<SweepRow>> {
    let mut grouped: BTreeMap<i64, Vec<SweepRow>> = BTreeMap::new();
    for row in rows {
        let Some(idx) = coerce_idx(&row.idx) else {
            continue;
        };
        grouped.entry(idx).or_default().push(row);
    }
    grouped
}

/// Read `aggregate.json` and select the rows for one sweep epoch dir.
pub(crate) fn collect_sweep_rows_from_disk(epoch_dir: &Path) -> Option<(Value, Vec<SweepRow>)> {
    let aggregate_path = epoch_dir.join("aggregate.json");
    if !aggregate_path.exists() {
        return None;
    }
    let parent_agg = read_json_artifact(&aggregate_path)?;
    Some(select_sweep_rows(epoch_dir, &parent_agg))
}

/// Normalize sweep per-combination stats for narrow-column extraction.
pub(crate) fn normalize_sweep_metrics(metrics: &Value) -> Value {
    let Some(map) = metrics.as_object() else {
        return Value::Object(Map::new());
    };
    let mut normalized: Map<String, Value> = Map::new();
    for name in NARROW_METRICS {
        if let Some(direct) = map.get(name).and_then(Value::as_object) {
            let mut entry = direct.clone();
            if !entry.contains_key("avg")
                && let Some(mean) = entry.get("mean").cloned()
            {
                entry.insert("avg".to_owned(), mean);
            }
            normalized.insert(name.to_owned(), Value::Object(entry));
        }
        for stat in NARROW_STATS {
            let key = format!("{name}_{stat}");
            let Some(stat_payload) = map.get(&key).and_then(Value::as_object) else {
                continue;
            };
            let entry = normalized
                .entry(name.to_owned())
                .or_insert_with(|| Value::Object(Map::new()));
            let Some(entry_map) = entry.as_object_mut() else {
                continue;
            };
            let value = stat_payload
                .get("avg")
                .or_else(|| stat_payload.get("mean"))
                .cloned()
                .unwrap_or(Value::Null);
            entry_map.insert(stat.to_owned(), value);
            if !entry_map.contains_key("unit")
                && let Some(unit) = stat_payload.get("unit").filter(|unit| !unit.is_null())
            {
                entry_map.insert("unit".to_owned(), unit.clone());
            }
        }
    }
    Value::Object(normalized)
}

/// Coerce an authored `variation_idx` to an integer, or `None`.
///
/// Mirrors Python's `int(...)` coercion: an integer or float truncates, a
/// decimal string parses, and anything else is uncoercible.
pub(crate) fn coerce_idx(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|f| f as i64)),
        Value::String(text) => text.parse::<i64>().ok(),
        Value::Bool(flag) => Some(i64::from(*flag)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_sweep_rows_rejects_an_empty_group() {
        // Grouping never yields an empty variation; if it did, the variation
        // is skipped with a payload error instead of panicking the bootstrap.
        let mut child_phase = |_: &ChildRef| -> Result<String, IndexError> {
            panic!("an empty group has no child to look up")
        };
        let error = aggregate_sweep_rows(3, &[], &mut child_phase, &[])
            .err()
            .expect("an empty group is rejected");
        assert!(
            matches!(&error, IndexError::Payload(message) if message.contains("variation 3")),
            "{error:?}"
        );
    }

    #[test]
    fn parse_child_sweep_manifest_fences_path_components_and_epoch() {
        // The epoch dir is `<base>/<ns>/sweeps/<sweep>/<epoch>`, so the child
        // export join is `<base>/<namespace>/<name>/<child_epoch>`.
        let epoch_dir = Path::new("/base/ns/sweeps/satsweep/1714069323");
        let children = vec![
            // An honest child (RFC 1123 name/namespace, run-epoch key): kept.
            serde_json::json!({
                "variation_index": 0, "namespace": "ns", "name": "job",
                "child_run_epoch": "1714069500",
            }),
            // A path-escaping namespace would redirect the join outside
            // `<base>`: dropped.
            serde_json::json!({
                "variation_index": 1, "namespace": "../evil", "name": "job",
                "child_run_epoch": "1714069500",
            }),
            // A dot-alias name is not one safe component: dropped.
            serde_json::json!({
                "variation_index": 2, "namespace": "ns", "name": "..",
                "child_run_epoch": "1714069500",
            }),
            // A child epoch outside the run-key grammar is not a directory
            // this layout can own: dropped.
            serde_json::json!({
                "variation_index": 3, "namespace": "ns", "name": "job",
                "child_run_epoch": "../evil",
            }),
        ];
        let (parsed, counts) = parse_child_sweep_manifest(epoch_dir, &children);
        assert_eq!(parsed.len(), 1, "only the honest child survives the fence");
        assert_eq!(parsed[0].idx, 0);
        assert_eq!(parsed[0].namespace, "ns");
        assert_eq!(parsed[0].name, "job");
        assert_eq!(parsed[0].child_epoch, "1714069500");
        assert_eq!(
            counts.len(),
            1,
            "a fenced child never contributes to the manifest counts"
        );
        assert_eq!(counts.get(&0).copied(), Some(1));
    }

    /// `best_configurations` is the analyzer's OBJECT, not a list. The oracle
    /// (`_sweep_rankings` -> `_best_parameter_keys`) hashes the `parameters`
    /// sub-dict of every value in that object, so a row whose stable variation
    /// values equal a best configuration's parameters is marked `is_best`.
    ///
    /// Oracle evidence (aiperf @ a56e9873,
    /// `src/aiperf/operator/runs_index.py:1834-1920`): running the extracted
    /// `_sweep_rankings` on this exact aggregate shape returns
    /// `[(0, None, True), (1, None, True), (2, None, False)]`.
    #[test]
    fn sweep_rankings_matches_best_configurations_by_parameters() {
        let agg = serde_json::json!({
            "per_combination_metrics": [
                {"parameters": {"concurrency": 1}, "metrics": {}},
                {"parameters": {"concurrency": 2}, "metrics": {}},
                {"parameters": {"concurrency": 3}, "metrics": {}},
            ],
            "best_configurations": {
                "best_throughput": {
                    "parameters": {"concurrency": 2},
                    "metric": 20.0,
                    "unit": "requests/sec",
                },
                "best_latency_p99": {
                    "parameters": {"concurrency": 1},
                    "metric": 5.0,
                    "unit": "ms",
                },
            },
            "pareto_optimal": [{"concurrency": 1}, {"concurrency": 2}],
        });
        let indexed_rows = vec![
            (0_i64, serde_json::json!({"concurrency": 1})),
            (1_i64, serde_json::json!({"concurrency": 2})),
            (2_i64, serde_json::json!({"concurrency": 3})),
        ];
        assert_eq!(
            sweep_rankings(&agg, &indexed_rows),
            vec![(0, None, true), (1, None, true), (2, None, false)],
            "best-configuration rows must be ranked from the object's parameters"
        );
    }

    /// A `best_configurations` LIST keeps the oracle's other matching paths:
    /// `variation_idx` and `(variation_label, trial_index)`.
    #[test]
    fn sweep_rankings_matches_a_list_shaped_best_configurations() {
        let agg = serde_json::json!({
            "best_configurations": [
                {"parameters": {"concurrency": 2}, "variation_idx": 1},
            ],
        });
        let indexed_rows = vec![
            (0_i64, serde_json::json!({"concurrency": 1})),
            (1_i64, serde_json::json!({"concurrency": 2})),
        ];
        assert_eq!(
            sweep_rankings(&agg, &indexed_rows),
            vec![(0, None, false), (1, None, true)]
        );
    }

    /// The oracle hashes with `orjson.OPT_SORT_KEYS`, so two objects with the
    /// same entries in a different order must produce the same key. Without
    /// canonicalization `serde_json`'s `preserve_order` map hashes the
    /// insertion order and the parameter match silently stops working.
    #[test]
    fn variation_key_is_order_independent() {
        let left = serde_json::json!({"concurrency": 2, "request_rate": 8});
        let right = serde_json::json!({"request_rate": 8, "concurrency": 2});
        assert_eq!(variation_key(&left), variation_key(&right));
        assert_eq!(
            variation_key(&left),
            br#"{"concurrency":2,"request_rate":8}"#
        );
    }

    fn typed_child(
        variation_index: i64,
        name: &str,
        child_run_epoch: &str,
    ) -> aiperf_results::results_layout::SweepChild {
        aiperf_results::results_layout::SweepChild {
            namespace: "ns".to_owned(),
            name: name.to_owned(),
            variation_index,
            variation_label: format!("concurrency={variation_index}"),
            variation_values: format!("{{\"concurrency\":{variation_index}}}"),
            trial_index: None,
            child_run_epoch: child_run_epoch.to_owned(),
        }
    }

    #[test]
    fn aggregate_child_refs_require_exact_parent_epoch_and_variation() {
        let dir = tempfile::tempdir().expect("dir");
        let sweep_epoch = "1714069323";
        let epoch_dir = dir.path().join("ns/sweeps/sweepname").join(sweep_epoch);
        let actual = typed_child(0, "actual", "1714069500");
        let exact = typed_child(2, "exact", "1714069502");
        aiperf_results::results_layout::write_children_manifest(
            dir.path(),
            "ns",
            "sweepname",
            sweep_epoch,
            &aiperf_results::results_layout::ChildrenManifest {
                sweep_run_epoch: sweep_epoch.to_owned(),
                children: vec![actual.clone(), exact.clone()],
            },
        )
        .expect("typed lineage");
        let decoy = serde_json::json!({
            "namespace": "ns", "name": "decoy", "child_run_epoch": "1714069501",
        });
        let actual_ref = serde_json::json!({
            "namespace": actual.namespace, "name": actual.name,
            "child_run_epoch": actual.child_run_epoch,
        });
        let exact_ref = serde_json::json!({
            "namespace": exact.namespace, "name": exact.name,
            "child_run_epoch": exact.child_run_epoch,
        });
        std::fs::write(
            epoch_dir.join("aggregate.json"),
            serde_json::to_vec(&serde_json::json!({
                "per_combination_metrics": [
                    {"variation_idx": 0, "variation_values": {}, "metrics": {}, "child": decoy},
                    {"variation_idx": 1, "variation_values": {}, "metrics": {}, "child": actual_ref},
                    {"variation_idx": 2, "variation_values": {}, "metrics": {}, "child": exact_ref},
                ],
            }))
            .expect("aggregate"),
        )
        .expect("write aggregate");

        let (_, rows) = select_sweep_rows(
            &epoch_dir,
            &read_json_artifact(&epoch_dir.join("aggregate.json")).unwrap(),
        );
        assert_eq!(rows.len(), 3);
        assert_eq!(child_ref_from_row_blob(&rows[0].row_blob), None);
        assert_eq!(
            child_ref_from_row_blob(&rows[1].row_blob),
            None,
            "variation zero's child cannot attest variation one"
        );
        assert_eq!(
            child_ref_from_row_blob(&rows[2].row_blob),
            Some(("ns".to_owned(), "exact".to_owned(), "1714069502".to_owned()))
        );

        let manifest = manifest_children_by_variation(&epoch_dir);
        let grouped = group_sweep_rows(rows);
        let mut child_phase = |child: &ChildRef| {
            Ok(if child.1 == "actual" {
                "Failed".to_owned()
            } else {
                "Succeeded".to_owned()
            })
        };
        let decoy_rejected = aggregate_sweep_rows(
            0,
            &grouped[&0],
            &mut child_phase,
            manifest.get(&0).map(Vec::as_slice).unwrap_or_default(),
        )
        .expect("decoy variation");
        assert_eq!(decoy_rejected.phase.as_deref(), Some("Failed"));
        assert_eq!(
            decoy_rejected.child_ref.as_ref().map(|child| &child.1),
            Some(&"actual".to_owned())
        );

        let wrong_variation = aggregate_sweep_rows(
            1,
            &grouped[&1],
            &mut child_phase,
            manifest.get(&1).map(Vec::as_slice).unwrap_or_default(),
        )
        .expect("wrong-variation row");
        assert_eq!(wrong_variation.phase, None);
        let exact_accepted = aggregate_sweep_rows(
            2,
            &grouped[&2],
            &mut child_phase,
            manifest.get(&2).map(Vec::as_slice).unwrap_or_default(),
        )
        .expect("exact-lineage row");
        assert_eq!(exact_accepted.phase.as_deref(), Some("Succeeded"));

        let mut document = read_json_artifact(&epoch_dir.join("children.json")).unwrap();
        document["sweep_run_epoch"] = Value::String("1714069324".to_owned());
        std::fs::write(
            epoch_dir.join("children.json"),
            serde_json::to_vec(&document).expect("cross-epoch manifest"),
        )
        .expect("write cross-epoch manifest");
        assert!(manifest_children_by_variation(&epoch_dir).is_empty());
    }

    /// Build `<base>/<ns>/sweeps/<sweep>/<epoch>/children.json` naming one
    /// child run, and return that epoch dir.
    fn write_child_manifest(base: &Path) -> PathBuf {
        let epoch_dir = base
            .join("ns")
            .join("sweeps")
            .join("sweepname")
            .join("1714069323");
        std::fs::create_dir_all(&epoch_dir).expect("epoch dir");
        std::fs::write(
            epoch_dir.join("children.json"),
            serde_json::to_vec(&serde_json::json!({
                "children": [{
                    "variation_index": 0, "namespace": "ns", "name": "job",
                    "child_run_epoch": "1714069500",
                }],
            }))
            .expect("children bytes"),
        )
        .expect("children.json");
        epoch_dir
    }

    #[test]
    fn child_summary_refusals_warn_and_label_the_omitted_variation() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::child_summary_refusals_warn_and_label_the_omitted_variation"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().expect("dir");
        let epoch_dir = write_child_manifest(dir.path());
        std::fs::write(epoch_dir.join("aggregate.json"), b"{}").expect("aggregate");
        let children: Vec<Value> = (0..3)
            .map(|trial| {
                serde_json::json!({
                    "variation_index": if trial < 2 { 0 } else { 1 },
                    "namespace": "ns", "name": format!("child-{trial}"),
                    "child_run_epoch": "1714069500", "trial_index": trial,
                })
            })
            .collect();
        std::fs::write(
            epoch_dir.join("children.json"),
            serde_json::to_vec(&serde_json::json!({"children": children})).expect("manifest"),
        )
        .expect("children");
        for trial in 0..3 {
            let run = dir.path().join(format!("ns/child-{trial}/1714069500"));
            std::fs::create_dir_all(&run).expect("run");
            std::fs::write(
                run.join("profile_export_aiperf.json.zst"),
                crate::runs_index::zstd_compress_bytes(b"{\"metrics\":{}}")
                    .expect("compress control"),
            )
            .expect("summary");
        }
        let run = dir.path().join("ns/child-0/1714069500");
        let compressed_path = run.join("profile_export_aiperf.json.zst");
        std::fs::remove_file(&compressed_path).expect("replace summary");
        for (filename, stored, cause) in [
            (
                "profile_export_aiperf.json",
                crate::runs_index::tests::padded_json_object(
                    crate::runs_index::MAX_ARTIFACT_BYTES as usize + 1,
                ),
                "results-volume artifact exceeds 67108864 bytes",
            ),
            (
                "profile_export_aiperf.json.zst",
                crate::runs_index::zstd_compress_bytes(
                    &crate::runs_index::tests::padded_json_object(
                        crate::runs_index::MAX_ARTIFACT_BYTES as usize + 1,
                    ),
                )
                .expect("compress oversized summary"),
                "decoded results-volume artifact exceeds 67108864 bytes",
            ),
            (
                "profile_export_aiperf.json.zst",
                b"not zstd".to_vec(),
                "zstd decompression failed",
            ),
        ] {
            let path = run.join(filename);
            std::fs::write(&path, stored).expect("refused summary");
            let ((_, rows), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                collect_sweep_rows_from_disk(&epoch_dir).expect("collect sweep")
            });
            assert_eq!(
                rows.len(),
                1,
                "only the unrelated compressed control survives"
            );
            assert_eq!(rows[0].idx, Value::from(1));
            assert!(logs.contains(&path.display().to_string()), "{logs}");
            assert!(logs.contains(cause), "{logs}");
            assert!(logs.contains("omitting incomplete variation"), "{logs}");
            assert!(logs.contains("variation_idx=0"), "{logs}");
            assert!(logs.contains("expected_trials=2"), "{logs}");
            assert!(logs.contains("loaded_trials=1"), "{logs}");
            std::fs::remove_file(path).expect("remove refused summary");
        }
        std::fs::write(
            compressed_path,
            crate::runs_index::zstd_compress_bytes(b"{\"metrics\":{}}")
                .expect("compress repaired summary"),
        )
        .expect("repair summary");
        let (rows, logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| child_sweep_rows(&epoch_dir));
        assert_eq!(rows.len(), 3, "the complete variation is restored");
        assert!(logs.is_empty(), "healthy compressed summaries: {logs}");
    }

    #[test]
    fn sweep_archive_refusals_are_not_silent_and_missing_archives_are_quiet() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::sweep_archive_refusals_are_not_silent_and_missing_archives_are_quiet"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().expect("dir");
        let epoch_dir = write_child_manifest(dir.path());
        for relative in [
            "aggregate.json",
            "children.json",
            "sweep_aggregate/profile_export_aiperf_sweep.json",
        ] {
            let path = epoch_dir.join(relative);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("parent dir");
            std::fs::File::create(&path)
                .expect("artifact")
                .set_len(crate::runs_index::MAX_ARTIFACT_BYTES + 1)
                .expect("oversize");
            let (_, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                let _ = collect_sweep_rows_from_disk(&epoch_dir);
                let _ = child_sweep_rows(&epoch_dir);
                let _ = load_strategy_sweep_aggregate(&epoch_dir);
            });
            assert!(logs.contains(&path.display().to_string()), "{logs}");
            assert!(
                logs.contains("results-volume artifact exceeds 67108864 bytes"),
                "{logs}"
            );
            std::fs::remove_file(path).expect("remove");
        }
        let (_, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            assert!(collect_sweep_rows_from_disk(&epoch_dir).is_none());
            assert!(child_sweep_rows(&epoch_dir).is_empty());
            assert!(load_strategy_sweep_aggregate(&epoch_dir).is_none());
        });
        assert!(logs.is_empty(), "missing optional archives: {logs}");
    }

    /// A prefixed sweep child is dropped from disk aggregation. A private sweep
    /// child persists no `job_spec.json` — its only writer,
    /// `persist_admitted_spec_and_index`, is reached only by a non-sweep
    /// `create_workload` — so the summary lookup cannot resolve the
    /// `<prefix>.json` the runtime wrote and falls back to the absent default
    /// name. These tests pin the current behavior: a prefixed child with no
    /// export-name record is dropped, so any fix that makes such a child
    /// discoverable from the run directory alone — a directory scan, or reading
    /// `export_stem` from `job_spec.json` — trips them. They do **not** pin a
    /// recorded-stem record: such a record is a new on-disk record these
    /// fixtures never write, so they stay green with or without it. The
    /// live completion path indexes the same child correctly (it takes names
    /// from the verified run's `export_stem`); the re-bootstrap walk and this
    /// fallback drop it. This fallback is not rebuild-only — the live per-epoch
    /// harvest reaches it through `index_sweep_from_disk` too.
    #[test]
    fn child_sweep_rows_drops_a_prefixed_child_with_no_job_spec() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let epoch_dir = write_child_manifest(base);
        let child_dir = base.join("ns").join("job").join("1714069500");
        std::fs::create_dir_all(&child_dir).expect("child dir");
        // The runtime wrote `<prefix>.json`; no `job_spec.json` and no
        // default-named summary exist for this child.
        std::fs::write(child_dir.join("sweep-e2e.json"), b"{}").expect("prefixed summary");

        assert!(
            child_sweep_rows(&epoch_dir).is_empty(),
            "a prefixed child with no job_spec.json is dropped from disk aggregation"
        );
    }

    /// Even if a private sweep child did persist a spec, its `spec.benchmark` is
    /// the canonical `BenchmarkRun.cfg`, whose artifacts carry `export_stem`
    /// (not `prefix`; `Artifacts` is `deny_unknown_fields`). The lookup reads
    /// `/artifacts/prefix`, so the recorded stem is invisible and the child is
    /// dropped anyway. Pins the second half of the recorded gap.
    #[test]
    fn child_sweep_rows_drops_a_child_whose_spec_records_export_stem_not_prefix() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let epoch_dir = write_child_manifest(base);
        let child_dir = base.join("ns").join("job").join("1714069500");
        std::fs::create_dir_all(&child_dir).expect("child dir");
        std::fs::write(
            child_dir.join("job_spec.json"),
            serde_json::to_vec(&serde_json::json!({
                "benchmark": {"artifacts": {"export_stem": "sweep-e2e"}},
            }))
            .expect("spec bytes"),
        )
        .expect("job_spec.json");
        std::fs::write(child_dir.join("sweep-e2e.json"), b"{}").expect("prefixed summary");

        assert!(
            child_sweep_rows(&epoch_dir).is_empty(),
            "the canonical child spec records export_stem, not the prefix the lookup reads"
        );
    }
}
