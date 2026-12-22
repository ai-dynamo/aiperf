// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Key order of the exported `input_config` block.
//!
//! The Python reference dumps its pydantic `BenchmarkConfig` with fields in
//! declaration order. `input_config_order.json` records that order for every
//! nested model (generated from the pinned oracle's model classes); a
//! discriminated union (datasets, phases) selects its variant by the object's
//! `type`. [`order_like_reference`] rewrites a config value so keys the
//! reference model declares come first in its order and every other key
//! (native-only configuration) follows in its existing order. Values are never
//! changed.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use crate::fsio::raw_json::RawJsonSelection;
use serde::Deserialize;
use serde_json::{Map, Value};

/// One node of the reference key-order schema.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct OrderNode {
    /// Declared keys of a model, in declaration order.
    #[serde(default)]
    keys: Vec<String>,
    /// Schema of nested model fields by key.
    #[serde(default)]
    fields: std::collections::HashMap<String, OrderNode>,
    /// Element schema of a list field.
    #[serde(default)]
    items: Option<Box<OrderNode>>,
    /// Value schema of a mapping field.
    #[serde(default)]
    values: Option<Box<OrderNode>>,
    /// Discriminator key of a tagged union.
    #[serde(default)]
    tag: Option<String>,
    /// Variant schemas of a tagged union by discriminator value.
    #[serde(default)]
    variants: std::collections::HashMap<String, OrderNode>,
}

#[expect(
    clippy::expect_used,
    reason = "invariant: the order schema is a compile-time asset checked by reference_order_schema_parses"
)]
static REFERENCE_ORDER: LazyLock<OrderNode> = LazyLock::new(|| {
    serde_json::from_str(include_str!("input_config_order.json"))
        .expect("embedded input_config order schema is valid")
});

/// One actually retained records member, traced by the selection traversal.
#[derive(Debug)]
pub struct RecordsProjection {
    /// Typed dataset position before selection compacts the array.
    pub source_index: usize,
    /// Dataset position in the projected array.
    pub projected_index: usize,
    /// Exact structural selection within the source records member.
    pub selection: RawJsonSelection,
}

/// Ordinary authored display view and its independently traced record selection.
#[derive(Debug)]
pub struct AuthoredProjection {
    /// Decoded display policy view, not raw-record serialization authority.
    pub view: Value,
    /// Retained record members and their actual source-to-output mapping.
    pub records: Vec<RecordsProjection>,
}

/// Dataset sub-blocks whose exported view retains the whole materialized
/// subtree once any field within them was authored. Distributions
/// materialize engine-required defaults (a mean-only normal carries
/// stddev 0.0) and the synthesis block carries its finalized trajectory
/// window; the summary export's input_config contract shows
/// the merged block. The sparse authored projection stays the kube CR
/// payload's view (kube::encode), where re-materialization must see only
/// authored fields.
/// `osl` (no `prompts.` prefix) is the dataset-level output-length field
/// that file/public datasets carry; synthetic datasets carry
/// `prompts.osl`.
const MATERIALIZED_DATASET_BLOCKS: &[&str] =
    &["prompts.isl", "prompts.osl", "osl", "rankings", "synthesis"];

fn pointer_mut<'a>(mut node: &'a mut Value, block: &str) -> Option<&'a mut Value> {
    for part in block.split('.') {
        node = node.as_object_mut()?.get_mut(part)?;
    }
    Some(node)
}

/// Reattach each materialized dataset block's full form wherever the
/// authored projection kept any part of it (i.e. something inside was
/// authored). Blocks absent from the view were not authored and stay absent.
/// Multi-dataset views match by name, falling back to position only when
/// the projection kept every dataset (arrays otherwise compact).
///
/// The reattached block keeps the projection's null-omission contract
/// (`project_node`: null model members are omitted outside open user
/// dictionaries, and these typed blocks contain none): a never-set
/// `Option` member (`idle_gap_cap_seconds`, `max_osl`) stays absent rather
/// than surfacing as an explicit null — matching the oracle's
/// `exclude_unset` materialized dump, which likewise shows only the
/// defaults the materializer actually set.
pub fn reattach_materialized_dataset_blocks(full: &Value, view: &mut Value) {
    let (Some(full_datasets), Some(view_datasets)) = (
        full.get("datasets").and_then(Value::as_array),
        view.get_mut("datasets").and_then(Value::as_array_mut),
    ) else {
        return;
    };
    let by_name = full_datasets.len() != view_datasets.len();
    for (index, view_dataset) in view_datasets.iter_mut().enumerate() {
        let full_dataset = if by_name {
            let name = view_dataset.get("name").and_then(Value::as_str);
            name.and_then(|name| {
                full_datasets
                    .iter()
                    .find(|candidate| candidate.get("name").and_then(Value::as_str) == Some(name))
            })
        } else {
            full_datasets.get(index)
        };
        let Some(full_dataset) = full_dataset else {
            continue;
        };
        for block in MATERIALIZED_DATASET_BLOCKS {
            let full_block = block
                .split('.')
                .try_fold(full_dataset, |node, part| node.get(part));
            if let Some(full_block) = full_block
                && let Some(view_block) = pointer_mut(view_dataset, block)
            {
                let mut block_value = full_block.clone();
                strip_null_members(&mut block_value);
                *view_block = block_value;
            }
        }
    }
}

/// Remove null object members throughout `value`, mirroring `project_node`'s
/// omission of null typed-model members. Array elements are never members —
/// a `[null]` payload is authored content and is kept (the oracle's
/// `exclude_unset` also drops only unset fields, never array items).
fn strip_null_members(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.retain(|_, member| !member.is_null());
            for member in map.values_mut() {
                strip_null_members(member);
            }
        }
        Value::Array(items) => {
            for item in items {
                strip_null_members(item);
            }
        }
        _ => {}
    }
}

/// Build the artifact-only view and source trace in ONE selection traversal.
/// Null model members are omitted; open user dictionaries retain their nulls.
/// Provenance itself never appears in the exported configuration.
pub fn project_authored(config: Value, fields: Option<&BTreeSet<String>>) -> AuthoredProjection {
    let mut config = config;
    if let Some(root) = config.as_object_mut() {
        root.remove("input_config_fields");
        if let Some(Value::Object(paths)) = root.remove("input_config_datasets")
            && let Some(datasets) = root.get_mut("datasets").and_then(Value::as_array_mut)
        {
            for (index, authored) in paths {
                if let Ok(index) = index.parse::<usize>()
                    && let Some(dataset) = datasets.get_mut(index).and_then(Value::as_object_mut)
                {
                    if let Some(name) = authored.get("name").filter(|value| value.is_string()) {
                        dataset.insert("name".to_owned(), name.clone());
                    }
                    if dataset.get("type").and_then(Value::as_str) == Some("file")
                        && dataset.get("path").is_some_and(Value::is_string)
                        && let Some(path) = authored.get("path").filter(|value| value.is_string())
                    {
                        dataset.insert("path".to_owned(), path.clone());
                    }
                }
            }
        }
        if let Some(artifacts) = root.get_mut("artifacts").and_then(Value::as_object_mut) {
            let outputs = artifacts
                .get("outputs_path")
                .is_some_and(|value| !value.is_null());
            artifacts.insert("export_outputs_json".to_owned(), Value::Bool(outputs));
        }
    }
    let owned_paths: Vec<Vec<String>> = fields
        .into_iter()
        .flat_map(|fields| fields.iter())
        .map(|field| split_field_path(field))
        .collect();
    let paths: Vec<Vec<&str>> = owned_paths
        .iter()
        .map(|parts| parts.iter().map(String::as_str).collect())
        .collect();
    let (view, trace) = project_node(&config, &paths, fields.is_none(), "").unwrap_or_else(|| {
        (
            Value::Object(Map::new()),
            RawJsonSelection::Object(Vec::new()),
        )
    });
    let mut records = Vec::new();
    if let RawJsonSelection::Object(root) = trace
        && let Some((_, RawJsonSelection::Array(datasets))) =
            root.into_iter().find(|(key, _)| key == "datasets")
    {
        for (projected_index, (source_index, dataset)) in datasets.into_iter().enumerate() {
            if let RawJsonSelection::Object(fields) = dataset
                && let Some((_, selection)) = fields.into_iter().find(|(key, _)| key == "records")
            {
                records.push(RecordsProjection {
                    source_index,
                    projected_index,
                    selection,
                });
            }
        }
    }
    AuthoredProjection { view, records }
}

/// Declared open JSON payloads, as distinct from typed model objects.
/// A null model member itself is still omitted before entering its payload.
pub fn is_user_dictionary_path(path: &str) -> bool {
    matches!(
        path,
        "endpoint.extra"
            | "endpoint.headers"
            | "endpoint.template"
            | "endpoint.server_profiler.start_body"
            | "endpoint_profiles"
            | "metrics.slos"
    ) || [
        "tags",
        "params",
        "resource_attributes",
        "options",
        "records",
        "source",
        "engine",
        "prefill_engine",
        "decode_engine",
        "provider_payload",
        "parameters",
        "config",
    ]
    .iter()
    .any(|field| path.ends_with(&format!(".{field}")))
}

fn split_field_path(field: &str) -> Vec<String> {
    let mut parts = vec![String::new()];
    let mut chars = field.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '.' {
            parts.push(String::new());
        } else if let Some(part) = parts.last_mut() {
            if ch == '\\' && chars.peek().is_some_and(|next| matches!(next, '.' | '\\')) {
                if let Some(escaped) = chars.next() {
                    part.push(escaped);
                }
            } else {
                part.push(ch);
            }
        }
    }
    parts
}

fn is_inside_user_dictionary(path: &str) -> bool {
    path.match_indices('.')
        .any(|(index, _)| is_user_dictionary_path(&path[..index]))
}

fn project_node(
    value: &Value,
    paths: &[Vec<&str>],
    selected: bool,
    path: &str,
) -> Option<(Value, RawJsonSelection)> {
    let selected = selected || paths.iter().any(Vec::is_empty);
    if value.is_null() {
        return (selected && is_inside_user_dictionary(path))
            .then_some((Value::Null, RawJsonSelection::Keep));
    }
    // A selected subtree inside an open payload retains every child/null just
    // like the recursive policy; its trace can therefore preserve the full span.
    if selected && (is_user_dictionary_path(path) || is_inside_user_dictionary(path)) {
        return Some((value.clone(), RawJsonSelection::Keep));
    }
    if !selected && paths.is_empty() {
        return None;
    }
    match value {
        Value::Object(object) => {
            let mut out = Map::new();
            let mut trace = Vec::new();
            for (key, value) in object {
                let children: Vec<Vec<&str>> = paths
                    .iter()
                    .filter(|parts| parts.first().is_some_and(|part| *part == key))
                    .map(|parts| parts[1..].to_vec())
                    .collect();
                let next = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                if let Some((value, selection)) = project_node(value, &children, selected, &next) {
                    out.insert(key.clone(), value);
                    trace.push((key.clone(), selection));
                }
            }
            Some((Value::Object(out), RawJsonSelection::Object(trace)))
        }
        Value::Array(items) => {
            let mut out = Vec::new();
            let mut trace = Vec::new();
            for (source_index, item) in items.iter().enumerate() {
                let index = source_index.to_string();
                let children: Vec<Vec<&str>> = paths
                    .iter()
                    .filter(|parts| {
                        parts.first().is_some_and(|part| {
                            *part == "*"
                                || *part == index
                                || part.strip_prefix('@').is_some_and(|role| {
                                    item.get("kind").and_then(Value::as_str) == Some(role)
                                        || item.get("name").and_then(Value::as_str) == Some(role)
                                })
                        })
                    })
                    .map(|parts| parts[1..].to_vec())
                    .collect();
                // Only retained items are pushed; record their SOURCE position
                // alongside the actual compacted output order.
                if let Some((value, selection)) =
                    project_node(item, &children, selected, &format!("{path}.{index}"))
                {
                    out.push(value);
                    trace.push((source_index, selection));
                }
            }
            Some((Value::Array(out), RawJsonSelection::Array(trace)))
        }
        _ if selected => Some((value.clone(), RawJsonSelection::Keep)),
        _ => None,
    }
}

/// Add the keys the reference config dump always carries for a CLI-authored
/// run, valued from the native resolved config. Existing keys are never
/// replaced and native keys are untouched:
///
/// - `datasets[0].name`: the reference CLI converter names its one dataset
///   `main`; only a lone unnamed dataset is named.
/// - `datasets[i].random_seed`: the authored `--random-seed` (the reference
///   copies it only when authored).
/// - `artifacts.dir`: the resolved absolute artifact directory, which the
///   reference `ArtifactDirResolver` always stamps.
/// - `otel` / `mlflow` / `wandb`: the reference first-class sections, `{}` when
///   the sink is not configured, else the authored fields mapped from the
///   native `export.*` sink (already redacted) per `REFERENCE_SINKS`.
pub fn add_reference_keys(config: &mut Value, artifact_dir: &str, authored_seed: Option<u64>) {
    let Some(root) = config.as_object_mut() else {
        return;
    };
    name_and_seed_datasets(root, authored_seed);
    stamp_artifact_dir(root, artifact_dir);
    let sections: Vec<(&str, Value)> = REFERENCE_SINKS
        .iter()
        .map(|sink| (sink.section, sink.project(native_sink(root, sink.native))))
        .collect();
    for (section, value) in sections {
        root.entry(section).or_insert(value);
    }
}

/// One reference first-class sink section and the native export sink it is
/// projected from.
struct ReferenceSink {
    /// Reference `BenchmarkConfig` section (`otel`, `mlflow`, `wandb`).
    section: &'static str,
    /// Native `export.<native>` sink.
    native: &'static str,
    /// `(native field, reference field)` pairs copied when set.
    fields: &'static [(&'static str, &'static str)],
    /// Authored native boolean fields projected without dropping true defaults.
    /// The CLI converter authors both domains together when --stream is set.
    domain_flags: &'static [&'static str],
}

/// Reference sections in `BenchmarkConfig` order.
const REFERENCE_SINKS: [ReferenceSink; 3] = [
    ReferenceSink {
        section: "otel",
        native: "otel",
        fields: &[
            ("endpoint", "metrics_url"),
            ("resource_attributes", "custom_resource_attributes"),
            ("provider", "gen_ai_provider"),
        ],
        domain_flags: &["stream_metrics_enabled", "stream_timing_enabled"],
    },
    ReferenceSink {
        section: "mlflow",
        native: "mlflow",
        fields: &[
            ("tracking_uri", "tracking_uri"),
            ("experiment", "experiment"),
            ("run_name", "run_name"),
            ("tags", "tags"),
            ("parent_run_id", "parent_run_id"),
            ("artifact_globs", "artifact_globs"),
        ],
        domain_flags: &[],
    },
    ReferenceSink {
        section: "wandb",
        native: "wandb",
        fields: &[
            ("project", "project"),
            ("entity", "entity"),
            ("run_name", "run_name"),
            ("tags", "tags"),
        ],
        domain_flags: &[],
    },
];

impl ReferenceSink {
    /// The reference section for `native` (`{}` when the sink is absent).
    fn project(&self, native: Option<&Map<String, Value>>) -> Value {
        let mut out = Map::new();
        let Some(native) = native else {
            return Value::Object(out);
        };
        for (field, reference) in self.fields {
            if let Some(value) = native.get(*field).filter(|value| !value.is_null()) {
                out.insert((*reference).to_owned(), value.clone());
            }
        }
        for flag in self.domain_flags {
            if let Some(value) = native.get(*flag).filter(|value| !value.is_null()) {
                out.insert((*flag).to_owned(), value.clone());
            }
        }
        Value::Object(out)
    }
}

fn native_sink<'a>(root: &'a Map<String, Value>, sink: &str) -> Option<&'a Map<String, Value>> {
    root.get("export")?.get(sink)?.as_object()
}

fn name_and_seed_datasets(root: &mut Map<String, Value>, authored_seed: Option<u64>) {
    let Some(Value::Array(datasets)) = root.get_mut("datasets") else {
        return;
    };
    let lone = datasets.len() == 1;
    for dataset in datasets.iter_mut().filter_map(Value::as_object_mut) {
        if lone {
            dataset
                .entry("name")
                .or_insert_with(|| Value::String("main".to_owned()));
        }
        if let Some(seed) = authored_seed {
            dataset.entry("random_seed").or_insert(Value::from(seed));
        }
    }
}

fn stamp_artifact_dir(root: &mut Map<String, Value>, artifact_dir: &str) {
    if let Some(artifacts) = root
        .entry("artifacts")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
    {
        artifacts
            .entry("dir")
            .or_insert_with(|| Value::String(artifact_dir.to_owned()));
    }
}

/// Reorder `config` in place to the reference `BenchmarkConfig` key order.
pub fn order_like_reference(config: &mut Value) {
    reorder(config, &REFERENCE_ORDER);
}

fn reorder(value: &mut Value, node: &OrderNode) {
    match value {
        Value::Array(items) => {
            if let Some(item_node) = node.items.as_deref() {
                for item in items {
                    reorder(item, item_node);
                }
            }
        }
        Value::Object(object) => {
            if let Some(tag) = &node.tag {
                let variant = object
                    .get(tag)
                    .and_then(Value::as_str)
                    .and_then(|kind| node.variants.get(kind));
                if let Some(variant) = variant {
                    reorder(value, variant);
                }
                return;
            }
            if let Some(value_node) = node.values.as_deref() {
                for entry in object.values_mut() {
                    reorder(entry, value_node);
                }
                return;
            }
            let mut taken: Vec<Option<(String, Value)>> =
                std::mem::take(object).into_iter().map(Some).collect();
            let mut ordered = Map::with_capacity(taken.len());
            for key in &node.keys {
                if let Some(slot) = taken
                    .iter_mut()
                    .find(|slot| slot.as_ref().is_some_and(|(name, _)| name == key))
                    && let Some((name, entry)) = slot.take()
                {
                    ordered.insert(name, entry);
                }
            }
            ordered.extend(taken.into_iter().flatten());
            for (key, entry) in ordered.iter_mut() {
                if let Some(child) = node.fields.get(key) {
                    reorder(entry, child);
                }
            }
            *object = ordered;
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn authored_projection_drops_null_models_but_keeps_opaque_payload_nulls() {
        let fields = [
            "endpoint.extra",
            "endpoint.template",
            "endpoint.server_profiler.start_body",
            "metadata",
            "datasets.0.records",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let input = project_authored(
            json!({
                "endpoint": {"extra": null,
                    "template": {"literal": null, "nested": {"literal": null}, "items": [null]},
                    "server_profiler": {"start_body": {"nested": {"literal": null}, "items": [null]}},
                    "response_field": null},
                "metadata": null,
                "datasets": [{"records": [{"literal": null, "nested": {"literal": null}}]}]
            }),
            Some(&fields),
        )
        .view;
        assert!(input["endpoint"].get("extra").is_none());
        assert!(input.get("metadata").is_none());
        assert!(input["endpoint"].get("response_field").is_none());
        assert_eq!(
            input["endpoint"]["template"],
            json!({"literal": null, "nested": {"literal": null}, "items": [null]})
        );
        assert_eq!(
            input["datasets"][0]["records"],
            json!([{"literal": null, "nested": {"literal": null}}])
        );
        assert!(input["endpoint"]["template"]["literal"].is_null());
        assert!(input["endpoint"]["template"]["nested"]["literal"].is_null());
        assert!(input["endpoint"]["template"]["items"][0].is_null());
        assert_eq!(
            input["endpoint"]["server_profiler"]["start_body"],
            json!({"nested": {"literal": null}, "items": [null]})
        );
        assert!(input["datasets"][0]["records"][0]["nested"]["literal"].is_null());
    }

    #[test]
    fn authored_records_trace_tracks_compacted_dataset_and_record_indices() {
        let raw = r#"[0, {"id":18446744073709551617,"drop":"private-unselected"}]"#;
        let fields = BTreeSet::from(["datasets.1.records.1.id".to_owned()]);
        let projected = project_authored(
            json!({"datasets":[{"records":[9]}, {"records":serde_json::from_str::<Value>(raw).unwrap()}]}),
            Some(&fields),
        );
        assert_eq!(projected.view["datasets"].as_array().unwrap().len(), 1);
        assert_eq!(projected.records.len(), 1);
        let trace = &projected.records[0];
        assert_eq!((trace.source_index, trace.projected_index), (1, 0));
        let text = crate::fsio::raw_json::project_selected(
            raw,
            &trace.selection,
            crate::model::report::export_config::PROJECTED_CONFIG_LIMITS,
        )
        .unwrap();
        assert_eq!(text.get(), r#"[{"id":18446744073709551617}]"#);
        assert_eq!(
            serde_json::from_str::<Value>(text.get()).unwrap(),
            projected.view["datasets"][0]["records"]
        );
    }

    #[test]
    fn authored_records_wildcard_trace_keeps_relevant_empty_objects_and_source_tokens() {
        let raw = r#"[0,{"id":18446744073709551617,"drop":1},null,{}]"#;
        let projected = project_authored(
            json!({"datasets":[{"records":serde_json::from_str::<Value>(raw).unwrap()}]}),
            Some(&BTreeSet::from(["datasets.*.records.*.id".to_owned()])),
        );
        let text = crate::fsio::raw_json::project_selected(
            raw,
            &projected.records[0].selection,
            crate::model::report::export_config::PROJECTED_CONFIG_LIMITS,
        )
        .unwrap();
        assert_eq!(text.get(), r#"[{"id":18446744073709551617},{}]"#);
        assert_eq!(
            serde_json::from_str::<Value>(text.get()).unwrap(),
            projected.view["datasets"][0]["records"]
        );
    }

    #[test]
    fn authored_records_partial_trace_keeps_role_null_and_scalar_policy() {
        let raw = r#"[0,{"kind":"wanted","id":18446744073709551617,"nil":null},{"name":"wanted","id":1e2,"nil":null}]"#;
        let fields = BTreeSet::from([
            "datasets.@chosen.records.@wanted.id".to_owned(),
            "datasets.@chosen.records.@wanted.nil".to_owned(),
        ]);
        let projected = project_authored(
            json!({"datasets":[{"name":"skip","records":[1]}, {"name":"chosen","records":serde_json::from_str::<Value>(raw).unwrap()}]}),
            Some(&fields),
        );
        let trace = &projected.records[0];
        assert_eq!((trace.source_index, trace.projected_index), (1, 0));
        let text = crate::fsio::raw_json::project_selected(
            raw,
            &trace.selection,
            crate::model::report::export_config::PROJECTED_CONFIG_LIMITS,
        )
        .unwrap();
        assert_eq!(
            text.get(),
            r#"[{"id":18446744073709551617,"nil":null},{"id":1e2,"nil":null}]"#
        );
        for (value, field, expected) in [
            (json!(null), "datasets.0.records", None),
            (json!(1), "datasets.0.records.missing", None),
            (json!({}), "datasets.0.records.missing", Some(json!({}))),
            (json!([]), "datasets.0.records.4", Some(json!([]))),
        ] {
            let projected = project_authored(
                json!({"datasets":[{"records":value}]}),
                Some(&BTreeSet::from([field.to_owned()])),
            );
            assert_eq!(
                projected.view.pointer("/datasets/0/records"),
                expected.as_ref()
            );
            assert_eq!(projected.records.is_empty(), expected.is_none());
        }
    }

    #[test]
    fn authored_records_trace_reuses_escaped_field_grammar_and_winning_duplicate() {
        let raw = r#"{"a.b":{"x\\y":18446744073709551616,"drop":1},"\u0061.b":{"x\\y":18446744073709551617,"drop":2}}"#;
        let fields = BTreeSet::from([r"datasets.0.records.a\.b.x\\y".to_owned()]);
        let projected = project_authored(
            json!({"datasets":[{"records":serde_json::from_str::<Value>(raw).unwrap()}]}),
            Some(&fields),
        );
        let trace = &projected.records[0];
        let text = crate::fsio::raw_json::project_selected(
            raw,
            &trace.selection,
            crate::model::report::export_config::PROJECTED_CONFIG_LIMITS,
        )
        .unwrap();
        assert_eq!(text.get(), r#"{"\u0061.b":{"x\\y":18446744073709551617}}"#);
        assert_eq!(
            serde_json::from_str::<Value>(text.get()).unwrap(),
            projected.view["datasets"][0]["records"]
        );
        let whole = project_authored(
            json!({"datasets":[{"records":serde_json::from_str::<Value>(raw).unwrap()}]}),
            None,
        );
        assert!(matches!(whole.records[0].selection, RawJsonSelection::Keep));
        assert!(
            project_authored(
                json!({"datasets":[{"records":[1]}]}),
                Some(&BTreeSet::from(["endpoint".to_owned()]))
            )
            .records
            .is_empty()
        );
    }

    #[test]
    fn authored_projection_preserves_dataset_name_and_relative_path() {
        let fields = ["datasets.0.name", "datasets.0.type", "datasets.0.path"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert_eq!(
            project_authored(
                json!({
                    "input_config_datasets": {"0": {"name": "custom", "path": "relative.jsonl"}},
                    "datasets": [{"type": "file", "path": "/resolved/relative.jsonl", "sampling": "sequential"}]
                }),
                Some(&fields)
            ).view,
            json!({"datasets": [{"name": "custom", "type": "file", "path": "relative.jsonl"}]})
        );
    }

    #[test]
    fn authored_reference_sinks_preserve_true_defaults_and_empty_dicts() {
        let mut input = json!({"export": {"otel": {"endpoint": "http://localhost:4318/v1/metrics",
            "resource_attributes": {}, "stream_metrics_enabled": true, "stream_timing_enabled": true},
            "mlflow": {"tracking_uri": "http://localhost:5000", "tags": {}}}});
        add_reference_keys(&mut input, "/artifacts", None);
        assert_eq!(
            input["otel"],
            json!({"metrics_url": "http://localhost:4318/v1/metrics",
            "custom_resource_attributes": {}, "stream_metrics_enabled": true, "stream_timing_enabled": true})
        );
        assert_eq!(input["mlflow"]["tags"], json!({}));
    }

    #[test]
    fn authored_projection_preserves_explicit_defaults_and_open_dict_nulls() {
        let cfg = json!({
            "input_config_fields": ["must not leak"],
            "models": {"strategy": "round_robin", "items": [{"name": "m", "weight": null}]},
            "endpoint": {"urls": ["http://localhost:8000"], "streaming": false, "api_key": null,
                "extra": {"literal_null": null, "nested": {"null": null, "number": 0}}},
            "tokenizer": {"name": "derived", "trust_remote_code": false},
            "accuracy": null,
        });
        let fields = [
            "models.items.*.name",
            "endpoint.urls",
            "endpoint.streaming",
            "endpoint.api_key",
            "endpoint.extra",
            "tokenizer.",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(
            project_authored(cfg, Some(&fields)).view,
            json!({
                "models": {"items": [{"name": "m"}]},
                "endpoint": {"urls": ["http://localhost:8000"], "streaming": false,
                    "extra": {"literal_null": null, "nested": {"null": null, "number": 0}}},
                "tokenizer": {},
            })
        );
    }

    #[test]
    fn authored_phase_paths_do_not_broadcast_between_roles() {
        let fields = [
            "phases.*.name",
            "phases.*.kind",
            "phases.@profiling.concurrency",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(
            project_authored(
                json!({"phases": [
                    {"name": "warmup", "kind": "warmup", "concurrency": 1},
                    {"name": "profiling", "kind": "profiling", "concurrency": 1}
                ]}),
                Some(&fields)
            )
            .view,
            json!({"phases": [
                {"name": "warmup", "kind": "warmup"},
                {"name": "profiling", "kind": "profiling", "concurrency": 1}
            ]})
        );
    }

    #[test]
    fn reference_order_schema_parses() {
        assert!(!REFERENCE_ORDER.keys.is_empty());
    }

    #[test]
    fn shared_keys_follow_reference_order_and_native_keys_trail() {
        let mut config = json!({
            "models": {"strategy": "round_robin", "items": [{"name": "m"}]},
            "endpoint": {"urls": ["http://x"], "native_only": 1, "type": "chat", "streaming": true},
            "tokenizer": {"name": "t"},
            "runtime": {"ui": "none"},
            "transport": {"type": "http"},
            "artifacts": {"auto_plot": false},
            "datasets": [{"type": "synthetic", "prompts": {"isl": {"mean": 1.0}}, "entries": 4}],
            "phases": [{"name": "profiling", "kind": "profiling", "requests": 4, "type": "concurrency", "concurrency": 2}],
            "gpu_telemetry": {"enabled": false},
        });
        order_like_reference(&mut config);
        let keys = |value: &Value| {
            value
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(
            keys(&config),
            [
                "models",
                "endpoint",
                "datasets",
                "phases",
                "artifacts",
                "tokenizer",
                "gpu_telemetry",
                "runtime",
                "transport"
            ]
        );
        assert_eq!(
            keys(&config["endpoint"]),
            ["urls", "type", "streaming", "native_only"]
        );
        assert_eq!(keys(&config["datasets"][0]), ["type", "entries", "prompts"]);
        assert_eq!(
            keys(&config["phases"][0]),
            ["name", "kind", "type", "requests", "concurrency"]
        );
        assert_eq!(keys(&config["models"]), ["strategy", "items"]);
    }

    #[test]
    fn reference_keys_are_added_from_resolved_config() {
        let mut config = json!({
            "datasets": [{"type": "synthetic", "entries": 4}],
            "artifacts": {"auto_plot": false},
            "export": {"mlflow": {"enabled": true, "tracking_uri": "http://m", "tags": {}, "params": {}, "artifact_globs": []}},
        });
        add_reference_keys(&mut config, "/abs/artifacts", Some(42));
        order_like_reference(&mut config);
        assert_eq!(config["datasets"][0]["name"], "main");
        assert_eq!(config["datasets"][0]["random_seed"], 42);
        assert_eq!(config["artifacts"]["dir"], "/abs/artifacts");
        assert_eq!(config["otel"], json!({}));
        assert_eq!(config["wandb"], json!({}));
        assert_eq!(
            config["mlflow"],
            json!({"tracking_uri": "http://m", "tags": {}, "artifact_globs": []})
        );
        let keys = config
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(
            keys,
            ["datasets", "artifacts", "otel", "mlflow", "wandb", "export"]
        );
        assert_eq!(
            config["datasets"][0]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect::<Vec<_>>(),
            ["name", "type", "entries", "random_seed"]
        );

        let mut unseeded = json!({"datasets": [{"type": "synthetic"}]});
        add_reference_keys(&mut unseeded, "/a", None);
        assert!(unseeded["datasets"][0].get("random_seed").is_none());
    }

    #[test]
    fn reattached_materialized_blocks_omit_null_members_but_keep_defaults() {
        // The merged-block restoration must not leak
        // never-set Option members as explicit nulls — the authored
        // projection omits them (project_node) and the oracle's
        // exclude_unset dump never shows them. Materialized defaults and
        // authored array nulls (not members) survive.
        let full = json!({"datasets": [{"name": "d", "synthesis": {
            "speedup_ratio": 1.0,
            "idle_gap_cap_seconds": null,
            "max_osl": null,
            "t_star_random_seed": 0,
            "corpus": "sonnet",
            "nested": {"set": 1, "unset": null},
            "items": [null, 2]
        }}]});
        let mut view = json!({"datasets": [{"name": "d", "synthesis": {
            "speedup_ratio": 1.0,
            "corpus": "sonnet"
        }}]});
        reattach_materialized_dataset_blocks(&full, &mut view);
        let synthesis = &view["datasets"][0]["synthesis"];
        assert!(synthesis.get("idle_gap_cap_seconds").is_none());
        assert!(synthesis.get("max_osl").is_none());
        assert!(synthesis["nested"].get("unset").is_none());
        assert_eq!(synthesis["t_star_random_seed"], json!(0));
        assert_eq!(synthesis["nested"]["set"], json!(1));
        assert_eq!(synthesis["items"], json!([null, 2]));
        // A dataset whose block was not authored is untouched.
        let mut untouched = json!({"datasets": [{"name": "d"}]});
        reattach_materialized_dataset_blocks(&full, &mut untouched);
        assert!(untouched["datasets"][0].get("synthesis").is_none());
    }
}
