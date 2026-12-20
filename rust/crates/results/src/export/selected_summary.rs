// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selected AgentX summary authoring projection over the final public view.
//!
//! Runtime supplies typed identity, phase scope and effective artifact policy.
//! This module never resolves a dataset from a display name or enables capture.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use aiperf_core::model::report::export_config::GenaiPerfEnvelope;
use aiperf_core::model::report::export_config::ProfileSummaryPolicy;
use aiperf_core::model::report::export_config::ProfileSummaryProjectionContext;
use aiperf_core::model::report::report_output::ReportSummary;
use anyhow::{Result, bail, ensure};
use serde_json::{Map, Value};

#[expect(
    clippy::expect_used,
    reason = "invariant: the shape is a checked-in JSON asset embedded at compile time \
              and parsed by the focused unit tests"
)]
static SHAPE: LazyLock<Value> = LazyLock::new(|| {
    // Compile-time source-derived contract asset, verified by the focused tests.
    serde_json::from_str(include_str!("selected_summary_shape.json"))
        .expect("embedded selected summary shape is valid JSON")
});

struct AuthoringProjection {
    config: Value,
    residual: Map<String, Value>,
    relocations: Map<String, Value>,
    derived: Map<String, Value>,
}

/// Preflight a requested selected summary without retaining a transformed view.
///
/// This is a conservative shape/identity/scope gate, not a replacement for the
/// actual pinned consumer proof. Final rendering repeats the fixed projection
/// over the final late-stamped and redacted input; no residual is cached here.
/// Call only when the JSON summary itself is requested.
pub fn validate_input_config(
    final_public: &Value,
    context: &ProfileSummaryProjectionContext,
) -> Result<()> {
    project_input_config(final_public.clone(), context).map(|_| ())
}

fn retain(
    parent: &mut Map<String, Value>,
    key: &str,
    pointer: String,
    residual: &mut Map<String, Value>,
) {
    if let Some(value) = parent.remove(key) {
        residual.insert(pointer, value);
    }
}

fn add(
    parent: &mut Map<String, Value>,
    key: &str,
    value: Value,
    pointer: String,
    owner: &str,
    derived: &mut Map<String, Value>,
) -> Result<()> {
    ensure!(
        !parent.contains_key(key),
        "selected summary authoring target collision"
    );
    parent.insert(key.to_owned(), value);
    derived.insert(pointer, Value::String(owner.to_owned()));
    Ok(())
}

// Native synthesis windows keep their owning [0, 1], min <= max admission
// even though their original values live outside the pinned consumer shape.
fn validate_synthesis_window(synthesis: &Map<String, Value>) -> Result<()> {
    let bound = |key: &str| -> Result<Option<f64>> {
        match synthesis.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => {
                let number = value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| {
                        anyhow::anyhow!("selected summary synthesis {key} must be numeric or null")
                    })?;
                ensure!(
                    (0.0..=1.0).contains(&number),
                    "selected summary synthesis {key} must be in [0, 1]"
                );
                Ok(Some(number))
            }
        }
    };
    let min = bound("trajectory_start_min_ratio")?;
    let max = bound("trajectory_start_max_ratio")?;
    ensure!(
        min.zip(max).is_none_or(|(min, max)| min <= max),
        "selected summary synthesis trajectory window is reversed"
    );
    Ok(())
}

fn project_input_config(
    mut config: Value,
    context: &ProfileSummaryProjectionContext,
) -> Result<AuthoringProjection> {
    let root = config
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("selected summary input_config must be an object"))?;
    ensure!(
        !["model", "dataset", "warmup", "profiling"]
            .iter()
            .any(|key| root.contains_key(*key)),
        "selected summary validation-only config aliases require an owning projection disposition"
    );
    let mut residual = Map::new();
    let mut relocations = Map::new();
    let mut derived = Map::new();
    let mut observed_public = BTreeSet::new();
    if let Some(datasets) = root.get_mut("datasets") {
        let datasets = datasets
            .as_array_mut()
            .ok_or_else(|| anyhow::anyhow!("selected summary datasets must be an array"))?;
        for (index, dataset) in datasets.iter_mut().enumerate() {
            let dataset = dataset
                .as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("selected summary dataset must be an object"))?;
            if dataset.get("type").and_then(Value::as_str) != Some("public") {
                continue;
            }
            observed_public.insert(index);
            let id = context.public_datasets.get(&index).ok_or_else(|| {
                anyhow::anyhow!("selected summary public catalog context missing")
            })?;
            let allowed = SHAPE["definitions"]["PublicDatasetType"]["enum"]
                .as_array()
                .is_some_and(|values| {
                    values
                        .iter()
                        .any(|value| value.as_str() == Some(id.as_str()))
                });
            ensure!(
                allowed,
                "selected summary public catalog is unsupported by the designated contract"
            );
            // Existing authored identities are not overwritten by derived context.
            if let Some(authored) = dataset.get("dataset") {
                ensure!(
                    authored.as_str() == Some(id.as_str()),
                    "selected summary catalog conflicts with authoring"
                );
            } else {
                add(
                    dataset,
                    "dataset",
                    Value::String(id.clone()),
                    format!("/input_config/datasets/{index}/dataset"),
                    "resolved_typed_public_catalog",
                    &mut derived,
                )?;
            }
            retain(
                dataset,
                "source",
                format!("/datasets/{index}/source"),
                &mut residual,
            );
            if let Some(synthesis) = dataset.get_mut("synthesis").and_then(Value::as_object_mut) {
                validate_synthesis_window(synthesis)?;
                for key in [
                    "idle_gap_cap_seconds",
                    "t_star_random_seed",
                    "cache_bust_target",
                    "trajectory_start_min_ratio",
                    "trajectory_start_max_ratio",
                ] {
                    retain(
                        synthesis,
                        key,
                        format!("/datasets/{index}/synthesis/{key}"),
                        &mut residual,
                    );
                }
            }
        }
    }
    ensure!(
        observed_public
            == context
                .public_datasets
                .keys()
                .copied()
                .collect::<BTreeSet<_>>(),
        "selected summary public catalog scope mismatch"
    );

    let artifacts_created = !root.contains_key("artifacts");
    if artifacts_created {
        root.insert("artifacts".to_owned(), Value::Object(Map::new()));
    }
    let artifacts = root
        .get_mut("artifacts")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| anyhow::anyhow!("selected summary artifacts must be an object"))?;
    for key in [
        "records_path",
        "records_csv_path",
        "records_parquet_path",
        "raw_path",
        "profile_contract",
    ] {
        retain(artifacts, key, format!("/artifacts/{key}"), &mut residual);
    }
    let records = if context.records_jsonl_enabled {
        Value::Array(vec![Value::String("jsonl".to_owned())])
    } else {
        Value::Bool(false)
    };
    for (key, value) in [
        ("records", records),
        ("raw", Value::Bool(context.raw_enabled)),
    ] {
        if let Some(existing) = artifacts.get(key) {
            ensure!(
                existing == &value,
                "selected summary effective artifact policy conflicts with authoring"
            );
        } else {
            add(
                artifacts,
                key,
                value,
                format!("/input_config/artifacts/{key}"),
                "effective_typed_artifact_policy",
                &mut derived,
            )?;
        }
    }
    if artifacts_created {
        // One derived parent records original container absence. Do not emit
        // overlapping parent/child restoration entries.
        derived.remove("/input_config/artifacts/records");
        derived.remove("/input_config/artifacts/raw");
        derived.insert(
            "/input_config/artifacts".to_owned(),
            Value::String("effective_typed_artifact_policy".to_owned()),
        );
    }
    if let Some(value) = root
        .get_mut("metrics")
        .and_then(Value::as_object_mut)
        .and_then(|metrics| metrics.remove("slice_duration_seconds"))
    {
        let artifacts = root
            .get_mut("artifacts")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| anyhow::anyhow!("selected summary artifacts container missing"))?;
        ensure!(
            !artifacts.contains_key("slice_duration"),
            "selected summary slice target collision"
        );
        artifacts.insert("slice_duration".to_owned(), value);
        relocations.insert(
            "/metrics/slice_duration_seconds".to_owned(),
            serde_json::json!(["/input_config/artifacts/slice_duration"]),
        );
    }

    // The pinned metrics model has no sketch policy. These exact public
    // leaves are inert provenance, not old-engine settings or capture grants.
    if let Some(metrics) = root.get_mut("metrics").and_then(Value::as_object_mut) {
        if let Some(sketch) = metrics.get("sketch") {
            ensure!(
                sketch.is_boolean() || sketch.is_null(),
                "selected summary native metrics sketch must be a boolean or null"
            );
            retain(
                metrics,
                "sketch",
                "/metrics/sketch".to_owned(),
                &mut residual,
            );
        }
        if let Some(compression) = metrics.get("tdigest_compression") {
            ensure!(
                compression.is_null()
                    || compression
                        .as_u64()
                        .is_some_and(|value| (20..=10_000).contains(&value)),
                "selected summary native metrics tdigest_compression must be an integer from 20 to 10000 or null"
            );
            retain(
                metrics,
                "tdigest_compression",
                "/metrics/tdigest_compression".to_owned(),
                &mut residual,
            );
        }
    }

    let phases = root
        .get_mut("phases")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| anyhow::anyhow!("selected summary authored phase array missing"))?;
    let mut indices = BTreeSet::new();
    for target in &context.phase_targets {
        ensure!(
            indices.insert(target.index),
            "selected summary duplicate authored phase context"
        );
        let phase = phases
            .get_mut(target.index)
            .and_then(Value::as_object_mut)
            .ok_or_else(|| {
                anyhow::anyhow!("selected summary authored phase context out of bounds")
            })?;
        let name = phase
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("selected summary phase name missing"))?;
        // The pinned after-validator infers only these exact canonical names.
        // Never apply Native's custom-kindless execution fallback here.
        let canonical_role = match name {
            "warmup" => Some("warmup"),
            "profiling" => Some("profiling"),
            _ => None,
        };
        if let Some(canonical) = canonical_role {
            ensure!(
                canonical == target.role.as_str(),
                "selected summary reserved phase name/role conflict"
            );
        }
        if let Some(role) = phase.get("kind") {
            ensure!(
                role.as_str() == Some(target.role.as_str()),
                "selected summary authored phase role mismatch"
            );
        } else {
            ensure!(
                canonical_role == Some(target.role.as_str()),
                "selected summary custom phase requires an explicit authored kind"
            );
            add(
                phase,
                "kind",
                Value::String(target.role.as_str().to_owned()),
                format!("/input_config/phases/{}/kind", target.index),
                "resolved_typed_canonical_phase_role",
                &mut derived,
            )?;
        }
        let excluded = target.role.as_str() == "warmup";
        let snake = phase.get("exclude_from_results");
        let camel = phase.get("excludeFromResults");
        ensure!(
            !(snake.is_some() && camel.is_some()),
            "selected summary duplicate phase exclusion aliases"
        );
        if let Some(value) = snake.or(camel) {
            ensure!(
                value.as_bool() == Some(excluded),
                "selected summary explicit phase exclusion conflicts with role"
            );
        } else if excluded {
            // The pinned oracle assigns True only for absent warmup exclusion.
            // Profiling's absent default False remains unset in its normal dump.
            add(
                phase,
                "exclude_from_results",
                Value::Bool(true),
                format!("/input_config/phases/{}/exclude_from_results", target.index),
                "resolved_typed_phase_exclusion",
                &mut derived,
            )?;
        }
        if phase.get("sessions").and_then(Value::as_str) == Some("all") {
            // AgentX 1.0.12 has no literal-all phase stop. Preserve that exact
            // native authoring, but project the runtime-resolved root count so
            // the selected phase still has a valid stop condition.
            retain(
                phase,
                "sessions",
                format!("/phases/{}/sessions", target.index),
                &mut residual,
            );
            let resolved = target.resolved_sessions.ok_or_else(|| {
                anyhow::anyhow!(
                    "selected summary full-pass phase {} has no resolved session bound",
                    target.index
                )
            })?;
            add(
                phase,
                "sessions",
                Value::from(resolved),
                format!("/input_config/phases/{}/sessions", target.index),
                "resolved_typed_session_bound",
                &mut derived,
            )?;
        }
    }
    ensure!(
        indices == (0..phases.len()).collect::<BTreeSet<_>>(),
        "selected summary authored phase context coverage mismatch"
    );
    for policy in [
        ProfileSummaryPolicy::SystemIdleGapCapSeconds,
        ProfileSummaryPolicy::TrajectoryStartMinRatio,
        ProfileSummaryPolicy::TrajectoryStartMaxRatio,
    ] {
        let key = policy.as_str();
        let Some(value) = root.remove(key) else {
            continue;
        };
        ensure!(
            value.is_number(),
            "selected summary root phase policy requires a finite numeric public value"
        );
        let targets: Vec<_> = context
            .phase_targets
            .iter()
            .filter(|target| target.policies.contains(&policy))
            .collect();
        ensure!(
            !targets.is_empty(),
            "selected summary root phase policy scope missing"
        );
        let phases = root
            .get_mut("phases")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| anyhow::anyhow!("selected summary authored phase array missing"))?;
        let mut pointers = Vec::with_capacity(targets.len());
        for target in targets {
            let phase = phases
                .get_mut(target.index)
                .and_then(Value::as_object_mut)
                .ok_or_else(|| anyhow::anyhow!("selected summary authored phase target missing"))?;
            ensure!(
                !phase.contains_key(key),
                "selected summary phase policy target collision requires precedence disposition"
            );
            phase.insert(key.to_owned(), value.clone());
            pointers.push(Value::String(format!(
                "/input_config/phases/{}/{key}",
                target.index
            )));
        }
        relocations.insert(format!("/{key}"), Value::Array(pointers));
    }
    for key in ["transport", "random_seed", "random_seed_replay_scope"] {
        retain(root, key, format!("/{key}"), &mut residual);
    }
    ensure!(
        !(root.contains_key("replay_engine") && root.contains_key("replayEngine")),
        "selected summary duplicate replay engine aliases"
    );
    for key in ["replay_engine", "replayEngine"] {
        if let Some(engine) = root.get(key) {
            ensure!(
                matches!(engine.as_str(), Some("trajectory" | "graph")),
                "selected summary native replay engine is unsupported"
            );
            // The pinned authoring schema has no native replay engine selector.
            // Preserve its exact spelling and value without changing the dataset.
            retain(root, key, format!("/{key}"), &mut residual);
        }
    }
    if let Some(export) = root.get("export") {
        ensure!(
            export.is_object(),
            "selected summary native export policy must be an object"
        );
        // The already-public native sink policy has no pinned root property.
        // Keep its exact sparse authoring; it grants no sink/capture authority
        // and cannot be inferred as an old artifacts.summary selection.
        retain(root, "export", "/export".to_owned(), &mut residual);
    }
    if let Some(runtime) = root.get_mut("runtime").and_then(Value::as_object_mut) {
        if let Some(dispatch) = runtime.get("dispatch") {
            ensure!(
                matches!(dispatch.as_str(), Some("independent" | "centralized")),
                "selected summary native runtime dispatch is unsupported"
            );
            // Native serializes the resolved closed spelling. The pinned
            // runtime has no admission-strategy field; never map it to workers.
            retain(
                runtime,
                "dispatch",
                "/runtime/dispatch".to_owned(),
                &mut residual,
            );
        }
        // Native Runtime serializes worker_groups; the pinned runtime has no
        // corresponding worker-group field. Preserve the exact public placement
        // and value, never reinterpret groups as workers or another old field.
        ensure!(
            !(runtime.contains_key("worker_groups") && runtime.contains_key("workerGroups")),
            "selected summary duplicate runtime worker-group aliases"
        );
        for key in ["worker_groups", "workerGroups"] {
            retain(runtime, key, format!("/runtime/{key}"), &mut residual);
        }
    }
    ensure!(
        admits_shape(&config, &SHAPE["definitions"]["BenchmarkConfig"], 0),
        "selected summary input_config shape is unsupported; owning projection disposition required"
    );
    let config = order_shape(config, &SHAPE["definitions"]["BenchmarkConfig"], 0);
    Ok(AuthoringProjection {
        config,
        residual,
        relocations,
        derived,
    })
}

fn camel_name(name: &str) -> String {
    let mut words = name.split('_');
    let mut result = words.next().unwrap_or_default().to_owned();
    for word in words {
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            result.extend(first.to_uppercase());
        }
        result.extend(chars);
    }
    result
}

fn admits_shape(value: &Value, schema: &Value, depth: usize) -> bool {
    if depth > 128 || schema == &Value::Bool(false) {
        return false;
    }
    if schema == &Value::Bool(true) {
        return true;
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        let Some(name) = reference.strip_prefix("#/$defs/") else {
            return false;
        };
        let Some(node) = SHAPE["definitions"].get(name) else {
            return false;
        };
        return admits_shape(value, node, depth + 1);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(options) = schema.get(key).and_then(Value::as_array) {
            return options
                .iter()
                .any(|option| admits_shape(value, option, depth + 1));
        }
    }
    if schema
        .get("const")
        .is_some_and(|expected| value != expected)
    {
        return false;
    }
    if schema
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(|options| !options.contains(value))
    {
        return false;
    }
    if let Some(kind) = schema.get("type").and_then(Value::as_str) {
        let admitted = match kind {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "boolean" => value.is_boolean(),
            "integer" => value.is_i64() || value.is_u64(),
            "number" => value.is_number(),
            "null" => value.is_null(),
            _ => false,
        };
        if !admitted {
            return false;
        }
    }
    if let Some(number) = value.as_f64() {
        // Configuration admission only: original numeric values/kinds are never
        // rewritten, and metric/report integers never enter this path.
        if schema
            .get("minimum")
            .and_then(Value::as_f64)
            .is_some_and(|bound| number < bound)
            || schema
                .get("maximum")
                .and_then(Value::as_f64)
                .is_some_and(|bound| number > bound)
            || schema
                .get("exclusiveMinimum")
                .and_then(Value::as_f64)
                .is_some_and(|bound| number <= bound)
            || schema
                .get("exclusiveMaximum")
                .and_then(Value::as_f64)
                .is_some_and(|bound| number >= bound)
        {
            return false;
        }
    }
    if let Some(text) = value.as_str() {
        let length = text.chars().count() as u64;
        if schema
            .get("minLength")
            .and_then(Value::as_u64)
            .is_some_and(|bound| length < bound)
            || schema
                .get("maxLength")
                .and_then(Value::as_u64)
                .is_some_and(|bound| length > bound)
        {
            return false;
        }
    }
    if let Some(array) = value.as_array() {
        let length = array.len() as u64;
        if schema
            .get("minItems")
            .and_then(Value::as_u64)
            .is_some_and(|bound| length < bound)
            || schema
                .get("maxItems")
                .and_then(Value::as_u64)
                .is_some_and(|bound| length > bound)
        {
            return false;
        }
    }
    if let Some(object) = value.as_object() {
        let properties = schema.get("properties").and_then(Value::as_object);
        let mut observed = BTreeSet::new();
        for (key, child) in object {
            let alias = camel_name(key);
            let property = properties
                .and_then(|properties| properties.get(key).or_else(|| properties.get(&alias)));
            if let Some(property) = property {
                // Validation-only/private aliases are not stable dump fields.
                if key.starts_with('_') {
                    return false;
                }
                let canonical = if properties.is_some_and(|p| p.contains_key(key)) {
                    key.clone()
                } else {
                    alias
                };
                // Both spellings still represent two authored members. Neither
                // equality nor precedence permits silently losing one in a dump.
                if !observed.insert(canonical) {
                    return false;
                }
                if !admits_shape(child, property, depth + 1) {
                    return false;
                }
            } else if let Some(additional) = schema.get("additionalProperties") {
                if !admits_shape(child, additional, depth + 1) {
                    return false;
                }
            } else if properties.is_some() {
                // A declared model without explicit extra retention is not an
                // opaque user bag. Do not admit fields a normal dump may drop.
                return false;
            }
        }
        if let Some(required) = schema.get("required").and_then(Value::as_array)
            && required
                .iter()
                .filter_map(Value::as_str)
                .any(|key| !observed.contains(key))
        {
            return false;
        }
    }
    if let (Some(array), Some(items)) = (value.as_array(), schema.get("items")) {
        return array
            .iter()
            .all(|item| admits_shape(item, items, depth + 1));
    }
    true
}

fn order_shape(value: Value, schema: &Value, depth: usize) -> Value {
    if depth > 128 {
        return value;
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str)
        && let Some(name) = reference.strip_prefix("#/$defs/")
        && let Some(node) = SHAPE["definitions"].get(name)
    {
        return order_shape(value, node, depth + 1);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(options) = schema.get(key).and_then(Value::as_array)
            && let Some(option) = options
                .iter()
                .find(|node| admits_shape(&value, node, depth + 1))
        {
            return order_shape(value, option, depth + 1);
        }
    }
    match value {
        Value::Object(mut object) => {
            if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
                let mut ordered = Map::new();
                for (alias, field) in properties {
                    let key = object
                        .keys()
                        .find(|key| {
                            key.as_str() == alias.as_str()
                                || camel_name(key).as_str() == alias.as_str()
                        })
                        .cloned();
                    if let Some(key) = key
                        && let Some(value) = object.shift_remove(&key)
                    {
                        ordered.insert(key, order_shape(value, field, depth + 1));
                    }
                }
                ordered.extend(object);
                Value::Object(ordered)
            } else if let Some(additional) = schema
                .get("additionalProperties")
                .filter(|node| node.is_object())
            {
                Value::Object(
                    object
                        .into_iter()
                        .map(|(key, value)| (key, order_shape(value, additional, depth + 1)))
                        .collect(),
                )
            } else {
                Value::Object(object)
            }
        }
        Value::Array(values) => {
            if let Some(items) = schema.get("items") {
                Value::Array(
                    values
                        .into_iter()
                        .map(|value| order_shape(value, items, depth + 1))
                        .collect(),
                )
            } else {
                Value::Array(values)
            }
        }
        other => other,
    }
}

fn metric_shaped(value: &Value) -> bool {
    value.get("unit").is_some_and(Value::is_string)
}

pub(crate) fn apply(
    root: &mut Map<String, Value>,
    envelope: &GenaiPerfEnvelope,
    summary: &ReportSummary,
    presentation: [(&str, bool); 2],
) -> Result<()> {
    let mut metadata = match root.get_mut("metadata").map(std::mem::take) {
        None => Map::new(),
        Some(Value::Object(metadata)) => metadata,
        Some(_) => bail!("selected summary metadata must be an object"),
    };
    ensure!(
        !metadata.contains_key("aiperf_native"),
        "selected summary reserved metadata namespace collision"
    );
    let mut native = Map::new();
    native.insert(
        "profile_artifact_contract".to_owned(),
        Value::String(envelope.profile_contract.as_str().to_owned()),
    );
    if let Some(input) = root.get_mut("input_config").map(std::mem::take) {
        let context = envelope
            .profile_summary_context
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("selected summary typed projection context missing"))?;
        let projected = project_input_config(input, context)?;
        root.insert("input_config".to_owned(), projected.config);
        native.insert(
            "input_config_residual".to_owned(),
            Value::Object(projected.residual),
        );
        native.insert(
            "input_config_relocations".to_owned(),
            Value::Object(projected.relocations),
        );
        native.insert(
            "input_config_derived".to_owned(),
            Value::Object(projected.derived),
        );
    }
    let reason = summary.effective_incomplete_reason();
    native.insert("is_complete".to_owned(), Value::Bool(reason.is_none()));
    if let Some(reason) = reason {
        native.insert(
            "incomplete_reason".to_owned(),
            Value::String(reason.to_owned()),
        );
    }
    native.insert(
        "runtime_submission_invalid_reasons".to_owned(),
        serde_json::to_value(&envelope.runtime_submission_invalid_reasons)?,
    );
    // The 1.6 collection-failure summary is a native envelope addition too: the
    // pinned 1.4 projection declares no such key, so it moves into the native
    // metadata beside the other post-1.4 envelope fields rather than riding a
    // `schema_version: "1.4"` document as an undeclared key.
    if let Some(errors) = root.get("server_metrics_error_summary") {
        native.insert("server_metrics_error_summary".to_owned(), errors.clone());
    }
    // Preserve the pinned branch counter set and its declaration order.
    if let Some(stats) = root.get_mut("branch_stats").and_then(Value::as_object_mut)
        && let Some(count) = stats.shift_remove("joins_abandoned")
    {
        native.insert("joins_abandoned".to_owned(), count);
    }
    // The 1.7 truncation early-end counters are the same kind of post-1.4
    // envelope addition: the pinned 1.4 projection declares neither key, so
    // they move into the native metadata instead of riding a
    // `schema_version: "1.4"` document as undeclared keys.
    for key in [
        "conversations_ended_on_truncation",
        "turns_skipped_on_truncation",
    ] {
        if let Some(value) = root.get(key) {
            native.insert(key.to_owned(), value.clone());
        }
    }
    for key in [
        "is_complete",
        "incomplete_reason",
        "runtime_submission_invalid_reasons",
        "server_metrics_error_summary",
        "conversations_ended_on_truncation",
        "turns_skipped_on_truncation",
    ] {
        if !root.get(key).is_some_and(metric_shaped) {
            root.shift_remove(key);
        }
    }
    let mut residual = Map::new();
    for (key, owned) in presentation {
        if owned {
            ensure!(
                !root.get(key).is_some_and(metric_shaped),
                "selected summary metric/presentation collision requires source-owner disposition"
            );
            if let Some(value) = root.shift_remove(key) {
                residual.insert(format!("/{key}"), value);
            }
        }
    }
    native.insert("summary_residual".to_owned(), Value::Object(residual));
    metadata.insert("aiperf_native".to_owned(), Value::Object(native));
    root.insert("metadata".to_owned(), Value::Object(metadata));
    root.insert("schema_version".to_owned(), Value::String("1.4".to_owned()));
    Ok(())
}

/// Whether a selected JSON metric or CSV row has its required phase population.
pub(crate) fn is_agentx_metric_present(
    tag: &str,
    requests: Option<f64>,
    errors: Option<f64>,
) -> bool {
    match tag {
        "adj_effective_latency" => false,
        "completed_request_count" => requests.is_some() && errors.is_some(),
        "request_error_rate" => requests
            .zip(errors)
            .is_some_and(|(requests, errors)| requests + errors > 0.0),
        _ if crate::export::is_error_adjusted_latency(tag) => {
            errors.is_some_and(|errors| errors > 0.0)
        }
        _ => true,
    }
}

/// AgentX 1.0.12 metric-presence contract, applied to the selected arm only.
///
/// Four distinct pinned-oracle rules (`derive_value` → `_check_metrics` →
/// `NoMetricValue` on a missing required tag; `_resolve_derived_metrics` /
/// `inject_adjusted_latency_metrics`; the request-error-rate and
/// derived-latency metrics; the metrics JSON export):
///
/// 1. Dependency PRESENCE: `request_error_rate` and `completed_request_count`
///    both require `request_count` AND `error_request_count`. A phase missing
///    either dependency omits both derived metrics — a zero-error phase lacks
///    `error_request_count`; an all-error phase lacks `request_count`.
///    Presence is by key, not value: a resolved zero still admits.
/// 2. Formula applicability: with both dependencies present, the rate derives
///    only when `request_count + error_request_count > 0`; at a 0/0 total the
///    oracle omits the rate while the completed count still resolves to zero.
/// 3. Positive error count: the `adj_*` latency family is injected only when
///    the masked error count is nonzero.
/// 4. Adjusted std absence: the `adj_*` family never carries a computed std
///    (the adjusted `MetricResult` clamps it to `None`, and the exporter's
///    `exclude_none` drops the key), so a surviving adjusted metric's null
///    `std` is omitted rather than exported. A finite std (zero included) and
///    genuine non-finite nulls on every other statistic and metric stay.
///
/// The Native envelope keeps every computed metric; nothing here drops
/// zero-valued or unobserved metrics beyond these established rules.
pub(crate) fn gate_agentx_metric_presence(root: &mut Map<String, Value>) {
    fn gate(section: &mut Map<String, Value>) {
        let count = |key: &str| {
            section
                .get(key)
                .and_then(|metric| metric.get("avg"))
                .and_then(Value::as_f64)
        };
        let requests = count("request_count");
        let errors = count("error_request_count");
        section.retain(|tag, _| is_agentx_metric_present(tag, requests, errors));
        // Rule 4: a surviving adjusted metric's null `std` is the oracle's
        // uncomputed `None`, which its exporter omits. Only the `std` key of
        // `adj_*` metrics is shaped; genuine non-finite nulls elsewhere
        // (avg/percentiles, non-adjusted std) keep their explicit null.
        for key in section
            .keys()
            .filter(|key| crate::export::is_error_adjusted_latency(key))
            .cloned()
            .collect::<Vec<_>>()
        {
            if let Some(metric) = section.get_mut(&key).and_then(Value::as_object_mut)
                && metric.get("std") == Some(&Value::Null)
            {
                metric.shift_remove("std");
            }
        }
    }
    gate(root);
    if let Some(warmup) = root
        .get_mut("warmup_metrics")
        .and_then(Value::as_object_mut)
    {
        gate(warmup);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn section(request_count: Option<f64>, error_count: Option<f64>) -> Map<String, Value> {
        let mut section = Map::new();
        if let Some(value) = request_count {
            section.insert(
                "request_count".into(),
                json!({"unit": "requests", "avg": value}),
            );
        }
        if let Some(value) = error_count {
            section.insert(
                "error_request_count".into(),
                json!({"unit": "requests", "avg": value}),
            );
        }
        section.insert(
            "request_error_rate".into(),
            json!({"unit": "%", "avg": 0.0}),
        );
        section.insert(
            "completed_request_count".into(),
            json!({"unit": "requests", "avg": 0.0}),
        );
        section.insert(
            "adj_request_latency".into(),
            json!({"unit": "ms", "avg": 1.0}),
        );
        section
    }

    #[test]
    fn adjusted_null_std_is_omitted_while_genuine_nulls_stay() {
        // Surviving adjusted metric (positive error count): the oracle clamps
        // adjusted std to None and its exporter drops the key, so the null
        // `std` is omitted; a genuine non-finite percentile null stays.
        let mut root = section(Some(2.0), Some(1.0));
        root.insert(
            "adj_request_latency".into(),
            json!({"unit": "ms", "avg": 1.5, "p99": null, "std": null, "count": 3}),
        );
        root.insert(
            "request_latency".into(),
            json!({"unit": "ms", "avg": 1.0, "std": null, "count": 2}),
        );
        gate_agentx_metric_presence(&mut root);
        let adjusted = &root["adj_request_latency"];
        assert!(adjusted.get("std").is_none());
        assert_eq!(adjusted.get("p99"), Some(&Value::Null));
        // A non-adjusted metric's null std is a genuine non-finite scrub and
        // stays (the oracle's own nonfinite golden keeps request_latency.std).
        assert_eq!(root["request_latency"].get("std"), Some(&Value::Null));
    }

    #[test]
    fn adjusted_finite_zero_std_is_preserved() {
        let mut root = section(Some(2.0), Some(1.0));
        root.insert(
            "adj_request_latency".into(),
            json!({"unit": "ms", "avg": 1.5, "std": 0.0, "count": 3}),
        );
        gate_agentx_metric_presence(&mut root);
        assert_eq!(root["adj_request_latency"].get("std"), Some(&json!(0.0)));
    }

    #[test]
    fn adjusted_std_omission_applies_to_warmup_section() {
        let mut root = section(Some(1.0), Some(0.0));
        let mut warmup = section(Some(1.0), Some(2.0));
        warmup.insert(
            "adj_request_latency".into(),
            json!({"unit": "ms", "avg": 2.5, "std": null}),
        );
        root.insert("warmup_metrics".into(), Value::Object(warmup));
        gate_agentx_metric_presence(&mut root);
        // Zero errors at root: the whole adjusted family drops there.
        assert!(root.get("adj_request_latency").is_none());
        let warmup = &root["warmup_metrics"];
        assert!(warmup["adj_request_latency"].get("std").is_none());
        assert!(warmup["adj_request_latency"].get("avg").is_some());
    }

    #[test]
    fn agentx_presence_gate_zero_error_and_all_error_sections() {
        // Zero-error profiling: error_request_count absent — both scalars and
        // adj_* drop. All-error warmup: request_count absent — both scalars
        // drop (dependency presence) while adj_* stay (positive error count).
        let mut root = section(Some(2.0), None);
        root.insert(
            "warmup_metrics".into(),
            Value::Object(section(None, Some(2.0))),
        );
        gate_agentx_metric_presence(&mut root);
        assert!(root.get("request_error_rate").is_none());
        assert!(root.get("completed_request_count").is_none());
        assert!(root.get("adj_request_latency").is_none());
        assert!(root.get("request_count").is_some());
        let warmup = root["warmup_metrics"].as_object().unwrap();
        assert!(warmup.get("request_error_rate").is_none());
        assert!(warmup.get("completed_request_count").is_none());
        assert!(warmup.get("adj_request_latency").is_some());
    }

    #[test]
    fn agentx_presence_gate_formula_applicability() {
        // 0/0: rate omitted (NoMetricValue), completed count resolves to zero.
        let mut zero_zero = section(Some(0.0), Some(0.0));
        gate_agentx_metric_presence(&mut zero_zero);
        assert!(zero_zero.get("request_error_rate").is_none());
        assert!(zero_zero.get("completed_request_count").is_some());
        assert!(zero_zero.get("adj_request_latency").is_none());
        // positive/0: the rate legitimately resolves to zero; adj_* need errors.
        let mut pos_zero = section(Some(2.0), Some(0.0));
        gate_agentx_metric_presence(&mut pos_zero);
        assert_eq!(pos_zero["request_error_rate"]["avg"], 0.0);
        assert!(pos_zero.get("completed_request_count").is_some());
        assert!(pos_zero.get("adj_request_latency").is_none());
        // 0/positive: both scalars stay, adj_* stay.
        let mut zero_pos = section(Some(0.0), Some(1.0));
        gate_agentx_metric_presence(&mut zero_pos);
        assert!(zero_pos.get("request_error_rate").is_some());
        assert!(zero_pos.get("completed_request_count").is_some());
        assert!(zero_pos.get("adj_request_latency").is_some());
    }

    #[test]
    fn agentx_presence_gate_missing_each_dependency_drops_both_scalars() {
        for dropped in ["request_count", "error_request_count"] {
            let mut root = section(Some(2.0), Some(1.0));
            root.shift_remove(dropped);
            gate_agentx_metric_presence(&mut root);
            assert!(root.get("request_error_rate").is_none(), "{dropped}");
            assert!(root.get("completed_request_count").is_none(), "{dropped}");
        }
    }
}
