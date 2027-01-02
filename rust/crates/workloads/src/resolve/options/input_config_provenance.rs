// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Authorship paths retained separately from default-filled execution policy.

use crate::resolve::options::canonical_plan::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

mod source_shape;

fn add(fields: &mut BTreeSet<String>, path: impl Into<String>) {
    fields.insert(path.into());
}

/// Rewrite an adaptive-search path's list segments into the projection's
/// `@selector` spelling.
///
/// The export's path matcher resolves a list segment only as `*`, a numeric
/// index, or `@name`/`@kind`; a bare `phases.profiling.requests` would never
/// match, so the swept field would silently disappear from the exported
/// input-config view.
pub(crate) fn adaptive_provenance_path(path: &str) -> String {
    let mut segments = path.split('.').peekable();
    let mut spelled = Vec::new();
    while let Some(segment) = segments.next() {
        let is_list_parent = matches!(segment, "phases" | "datasets")
            || (segment == "items" && spelled.last().is_some_and(|last| last == "models"));
        spelled.push(segment.to_owned());
        if is_list_parent
            && let Some(selector) = segments.peek()
            && !selector.starts_with('@')
        {
            // A positional index is already the spelling the matcher
            // compares against the source index; `@0` would be read as a
            // name or kind and never match.
            if selector.parse::<usize>().is_ok() {
                spelled.push((*selector).to_owned());
            } else {
                spelled.push(format!("@{selector}"));
            }
            segments.next();
        }
    }
    spelled.join(".")
}

/// Capture shape, never credential-bearing values, before typed YAML defaults.
fn config_fields(document: &Value) -> BTreeSet<String> {
    let mut fields = BTreeSet::new();
    let document = source_shape::normalize(document);
    if let Some(benchmark) = document.get("benchmark") {
        collect_source(benchmark, "", "", &mut fields);
        if benchmark
            .get("phases")
            .is_some_and(|value| !value.is_null())
        {
            // Lowering resolves phase identity and role; warmup additionally
            // stamps exclusion without authoring the profiling false default.
            add(&mut fields, "phases.*.name");
            add(&mut fields, "phases.*.kind");
            add(&mut fields, "phases.@warmup.exclude_from_results");
        }
    }
    if let Some(runtime) = document.get("runtime") {
        collect_source(runtime, "runtime", "runtime", &mut fields);
    }
    fields
}

/// The authored paths of a Config-v2 document's YAML-layer operations: each
/// operation's key (one or more `, `-separated document paths) selects its
/// authored fragments, and only those fragments project through the declared
/// document-to-wire placement. A document key no operation consumed authors
/// nothing.
pub fn yaml_fields<'a>(
    document: &Value,
    keys: impl IntoIterator<Item = &'a str>,
) -> BTreeSet<String> {
    let mut selected = Value::Object(serde_json::Map::new());
    for key in keys.into_iter().flat_map(|key| key.split(", ")) {
        copy_fragment(document, &mut selected, key);
    }
    config_fields(&selected)
}

/// Copy the fragment `key` (a dotted document path, either case spelling)
/// selects from `document` into `selected`, keeping the authored spellings.
fn copy_fragment(document: &Value, selected: &mut Value, key: &str) {
    let mut source = document;
    let mut target = selected;
    let mut segments = key.split('.').peekable();
    while let Some(segment) = segments.next() {
        let Some((spelling, child)) = source.as_object().and_then(|map| {
            map.iter()
                .find(|(authored, _)| snake(authored) == snake(segment))
        }) else {
            return;
        };
        let Some(target_map) = target.as_object_mut() else {
            return;
        };
        if segments.peek().is_none() {
            target_map.insert(spelling.clone(), child.clone());
            return;
        }
        source = child;
        target = target_map
            .entry(spelling.clone())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
    }
}

/// Retain plan names and paths before execution-only lowering drops/normalizes them.
pub fn config_datasets(
    document: &Value,
) -> BTreeMap<usize, aiperf_core::config::model::config::InputConfigDataset> {
    let Some(benchmark) = document.get("benchmark") else {
        return BTreeMap::new();
    };
    let datasets: Vec<&Value> = if let Some(dataset) = benchmark.get("dataset") {
        vec![dataset]
    } else {
        benchmark
            .get("datasets")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .collect()
    };
    datasets
        .into_iter()
        .enumerate()
        .filter_map(|(index, dataset)| {
            let name = dataset
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let path = dataset
                .get("path")
                .and_then(Value::as_str)
                .map(PathBuf::from);
            (name.is_some() || path.is_some()).then_some((
                index,
                aiperf_core::config::model::config::InputConfigDataset { name, path },
            ))
        })
        .collect()
}

fn snake(key: &str) -> String {
    let mut out = String::new();
    for ch in key.chars() {
        if ch.is_ascii_uppercase() {
            out.push('_');
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// Declared document-to-wire placement, from the descriptor inventory: each
/// declared option's Config-v2 document path (and alias spellings, snake
/// case, below `benchmark`) maps to its declared wire store; a document
/// section maps to a wire section when every declared option under it
/// agrees (`otel` -> `export.otel`).
fn declared_placement() -> &'static (BTreeMap<String, String>, BTreeMap<String, String>) {
    static PLACEMENT: std::sync::OnceLock<(BTreeMap<String, String>, BTreeMap<String, String>)> =
        std::sync::OnceLock::new();
    PLACEMENT.get_or_init(|| {
        let mut leaves = BTreeMap::new();
        let mut sections: BTreeMap<String, Option<String>> = BTreeMap::new();
        for descriptor in crate::resolve::options::canonical_options::canonical_option_inventory() {
            let (Some(wire), Some(yaml)) = (descriptor.wire, descriptor.yaml) else {
                continue;
            };
            let Some(document) = descriptor.path.strip_prefix("benchmark.") else {
                continue;
            };
            let Some((document_parent, _)) = document.rsplit_once('.') else {
                continue;
            };
            let Some((wire_parent, _)) = wire.rsplit_once('.') else {
                continue;
            };
            leaves.insert(document.to_owned(), wire.to_owned());
            for alias in yaml.aliases {
                let alias = snake(alias.rsplit('.').next().unwrap_or(alias));
                leaves
                    .entry(format!("{document_parent}.{alias}"))
                    .or_insert_with(|| wire.to_owned());
            }
            if !document_parent.contains('.') {
                sections
                    .entry(document_parent.to_owned())
                    .and_modify(|agreed| {
                        if agreed.as_deref() != Some(wire_parent) {
                            *agreed = None;
                        }
                    })
                    .or_insert_with(|| Some(wire_parent.to_owned()));
            }
        }
        let sections = sections
            .into_iter()
            .filter_map(|(document, wire)| Some((document, wire?)))
            .collect();
        (leaves, sections)
    })
}

fn collect_source(value: &Value, path: &str, document: &str, fields: &mut BTreeSet<String>) {
    if value.is_null() {
        return;
    }
    if aiperf_core::model::report::input_config::is_user_dictionary_path(path) {
        if (path.ends_with(".options") || path.ends_with(".source"))
            && let Some(map) = value.as_object()
        {
            // These owners also receive lowered authoring members. Selecting
            // their whole resolved dictionary would include derived entries.
            // A child selection is opaque: user keys and nested nulls survive.
            add(fields, format!("{path}."));
            for key in map.keys() {
                let key = key.replace('\\', "\\\\").replace('.', "\\.");
                add(fields, format!("{path}.{key}"));
            }
        } else {
            add(fields, path);
        }
        return;
    }
    if path.starts_with("phases.") && path.ends_with(".rate_series") {
        collect_rate_series(value, path, fields);
        return;
    }
    match value {
        Value::Object(map) if !map.is_empty() => {
            if !path.is_empty() {
                add(fields, format!("{path}."));
            }
            for (key, value) in map {
                let key = snake(key);
                let document_next = if document.is_empty() {
                    key.clone()
                } else {
                    format!("{document}.{key}")
                };
                let (leaves, sections) = declared_placement();
                if let Some(wire) = leaves
                    .get(&document_next)
                    .or_else(|| sections.get(&document_next))
                {
                    collect_source(value, wire, &document_next, fields);
                    continue;
                }
                // Keys without a declared store: the structural model and
                // singular-dataset shorthands and the still hand-owned leaves.
                let key = match (path, key.as_str()) {
                    ("", "model") => "models.items.*.name",
                    ("", "dataset") => "datasets.0",
                    ("export.otel", "custom_resource_attributes") => "resource_attributes",
                    ("endpoint", "url") => "urls",
                    ("artifacts", "profile_export_prefix") => "export_stem",
                    ("", "slos") => "metrics.slos",
                    _ => &key,
                };
                let next = if path.is_empty() {
                    key.to_owned()
                } else {
                    format!("{path}.{key}")
                };
                if next == "models" && (value.is_array() || value.is_string()) {
                    add(fields, "models.items.*.name");
                } else if next == "phases" && value.is_object() {
                    collect_source(value, "phases.0", &document_next, fields);
                } else {
                    collect_source(value, &next, &document_next, fields);
                }
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                add(fields, path);
            }
            for (index, item) in items.iter().enumerate() {
                collect_source(
                    item,
                    &format!("{path}.{index}"),
                    &format!("{document}[]"),
                    fields,
                );
            }
        }
        Value::Object(_) => {
            add(fields, format!("{path}."));
        }
        _ => {
            add(fields, path);
        }
    }
}

fn collect_rate_series(value: &Value, path: &str, fields: &mut BTreeSet<String>) {
    // Source filenames lower to validated points, never to a serialized path.
    // Select only that typed owner rather than widening the projection policy.
    let points_path = format!("{path}.points");
    if value.is_string() || value.get("path").is_some_and(|value| !value.is_null()) {
        add(fields, points_path);
        return;
    }
    let points = value.as_array().or_else(|| value.get("points")?.as_array());
    let Some(points) = points else {
        return;
    };
    for (index, point) in points.iter().enumerate() {
        let point_path = format!("{points_path}.{index}");
        if let Some(pair) = point.as_array() {
            for (value, name) in pair.iter().zip(["time_s", "qps"]) {
                collect_source(value, &format!("{point_path}.{name}"), "", fields);
            }
        } else {
            collect_source(point, &point_path, "", fields);
        }
    }
}

pub fn capture_overlay(fields: &mut BTreeSet<String>, overlay: &CanonicalOverlay) {
    use CanonicalOverlay::*;
    let path = match overlay {
        ArtifactDir(_) | Trial(_) | RandomSeed(_) | Variation(_) | SweepId(_) | BenchmarkId(_) => {
            return;
        }
        ModelItems(_) => "models.items.*.name",
        ModelStrategy(_) => "models.strategy",
        TokenizerName(_) => "tokenizer.name",
        TokenizerRevision(_) => "tokenizer.revision",
        TokenizerTrustRemoteCode(_) => "tokenizer.trust_remote_code",
        TokenizerApplyChatTemplate(_) => "tokenizer.apply_chat_template",
        TokenizerServerUrl(_) => "tokenizer.server_url",
        Transport(_) => "transport",
        GpuTelemetry(_) => {
            for field in ["enabled", "urls", "collector", "mode", "metrics_file"] {
                add(fields, format!("gpu_telemetry.{field}"));
            }
            return;
        }
        GpuTelemetryEnabled(_) => "gpu_telemetry.enabled",
        ServerMetricsUrls(_) => "server_metrics.urls",
        ServerMetricsFormats(_) => "server_metrics.formats",
        ServerMetricsEnabled(_) => "server_metrics.enabled",
        ServerMetricsDiscovery(discovery) => {
            // The whole policy rides one overlay, so record only the members it
            // actually carries: `mode` is always present, and the optional
            // filters are authored fields only when set. Recording a null
            // `namespace` as authored would claim the user wrote it. The
            // current producer is the YAML layer, which also records the exact
            // authored leaves in the document walk; a future CLI flag producing
            // this overlay must carry its authored-field set instead of
            // relying on this arm. `timeoutSeconds` never reaches here: it is
            // refused in `into_wire`.
            add(fields, "server_metrics.discovery.mode".to_owned());
            if discovery.namespace.is_some() {
                add(fields, "server_metrics.discovery.namespace".to_owned());
            }
            if discovery.label_selector.is_some() {
                add(fields, "server_metrics.discovery.label_selector".to_owned());
            }
            return;
        }
        Benchmark(op) => op.wire(),
        IgnoreTraceDelays(_) => "ignore_trace_delays",
        // An adaptive suggestion on a non-axis path names the authored field
        // it writes. Its list segments take the projection's `@selector`
        // spelling so the export's path matcher resolves them against the
        // entry's `name` or `kind`, exactly like the typed phase overlays.
        DynamicPath { path, .. } => return add(fields, adaptive_provenance_path(path)),
        // The CLI phase layer captures its provenance as it lowers.
        PhaseField(_) | PhaseCliContext(_) | DatasetField(_) | DatasetCliContext(_) => return,
        RemoveWarmupPhases => return,
        // The document walk records the authored list's fields.
        PhaseItems { .. } | DatasetItems { .. } | Document(_) => return,
        Endpoint(value) => {
            capture_endpoint(fields, value);
            return;
        }
        Logging(_) => {
            add(fields, "logging.level".to_owned());
            return;
        }
        RuntimeField(value) => {
            add(
                fields,
                match value {
                    RuntimeOverlay::Field(op) => op.wire(),
                    RuntimeOverlay::Section => "runtime",
                    RuntimeOverlay::WorkersMax(_) => "runtime.workers_max",
                },
            );
            return;
        }
        MetricsField(value) => {
            add(fields, metrics_field(value));
            return;
        }
        MetricVisibility(_) => return,
        ArtifactsField(value) => {
            let path = match value {
                ArtifactsOverlay::Field(op) => op.wire(),
                ArtifactsOverlay::OutputsJson(_) => "artifacts.export_outputs_json",
                ArtifactsOverlay::Raw(_) => "artifacts.raw_path",
                ArtifactsOverlay::ExportLevel(level) => {
                    for member in source_shape::artifact_level_members(level) {
                        add(fields, format!("artifacts.{member}"));
                    }
                    return;
                }
                ArtifactsOverlay::ProfileExportPrefix(..)
                | ArtifactsOverlay::ConfigProfileExportPrefix(..) => "artifacts.export_stem",
                ArtifactsOverlay::ProfileContract(..) => "artifacts.profile_contract",
            };
            add(fields, path);
            return;
        }
        OtelField(value) => {
            add(fields, otel_field(value));
            return;
        }
        MlflowField(value) => {
            add(
                fields,
                match value {
                    MlflowOverlay::Section => "export.mlflow",
                    MlflowOverlay::Field(op) => op.wire(),
                    MlflowOverlay::Tags(_) => "export.mlflow.tags",
                    MlflowOverlay::ArtifactGlobs(_) => "export.mlflow.artifact_globs",
                },
            );
            return;
        }
        WandbField(WandbOverlay::Field(op)) => {
            add(fields, op.wire());
            return;
        }
        WandbField(WandbOverlay::Section) => {
            add(fields, "export.wandb");
            return;
        }
        Dataset(value) => {
            // Kubernetes needs the resolved format in its executable publication
            // projection. Membership here is not authoritative authorship or
            // inference evidence for archive compatibility: protocol senders
            // control input_config_fields.
            value.authored_paths(fields);
            return;
        }
        Phase(value) => {
            value.authored_paths(fields);
            return;
        }
        Accuracy(AccuracyOverlay::Field(op)) => {
            add(fields, op.wire());
            return;
        }
        NetworkLatency(value) => {
            let path = match value {
                NetworkLatencyOverlay::Automatic(_) => "enabled",
                NetworkLatencyOverlay::MeanMs(_) => "mean_ms",
                NetworkLatencyOverlay::PingInterval(_) => "ping_interval",
                NetworkLatencyOverlay::Enabled(_) => "enabled",
                NetworkLatencyOverlay::MeanMsExact(_) => "mean_ms",
            };
            add(fields, format!("network_latency.{path}"));
            return;
        }
        ContentServer(value) => {
            match value {
                ContentServerOverlay::Section => add(fields, "content_server".to_owned()),
                ContentServerOverlay::Field(op) => add(fields, op.wire()),
                ContentServerOverlay::Enabled(_) => {
                    add(fields, "content_server.enabled".to_owned())
                }
                ContentServerOverlay::Dir(_) => {
                    add(fields, "content_server.content_dir".to_owned())
                }
                ContentServerOverlay::Host(_) => add(fields, "content_server.host".to_owned()),
                ContentServerOverlay::Port(_) => add(fields, "content_server.port".to_owned()),
                ContentServerOverlay::MaxTrackedRecords(_) => {
                    add(fields, "content_server.max_tracked_records".to_owned());
                }
            }
            return;
        }
    };
    add(fields, path);
}

/// The provenance of a CLI-created warmup phase prepended to a config's
/// phase list: the warmup's own fields as the CLI lowering authored them.
pub(crate) fn capture_prepended_warmup(
    fields: &mut BTreeSet<String>,
    phase: &aiperf_core::config::model::phase::Phase,
) {
    for field in [
        "name",
        "kind",
        "type",
        "exclude_from_results",
        "concurrency",
        "rate",
        "smoothness",
        "cluster_size",
        "cluster_span",
        "intensity_shape",
        "intensity_interval",
    ] {
        add(fields, format!("phases.@warmup.{field}"));
    }
    for (field, present) in [
        ("requests", phase.common.requests.is_some()),
        ("sessions", phase.common.sessions.is_some()),
        ("duration", phase.common.duration.is_some()),
        (
            "prefill_concurrency",
            phase.common.prefill_concurrency.is_some(),
        ),
        ("grace_period", phase.common.grace_period.is_some()),
        ("concurrency_ramp", phase.common.concurrency_ramp.is_some()),
        ("prefill_ramp", phase.common.prefill_ramp.is_some()),
        ("rate_ramp", phase.common.rate_ramp.is_some()),
    ] {
        if present {
            add(fields, format!("phases.@warmup.{field}"));
        }
    }
}

fn capture_endpoint(fields: &mut BTreeSet<String>, overlay: &EndpointOverlay) {
    use EndpointOverlay::*;
    let path = match overlay {
        Field(op) => {
            add(fields, op.wire());
            return;
        }
        Urls(_) => "urls",
        Type(_) => "type",
        Headers(_) => "headers",
        // Captured during materialization, where the lift is decided.
        CliExtra(_) => return,
        ResetKvCache(_) => "reset_kv_cache",
        ServerProfiler(_) => "server_profiler",
        SageMaker(_) => "sagemaker",
        Template { .. } => "template",
        Extra(_) => "extra",
    };
    add(fields, format!("endpoint.{path}"));
}

fn metrics_field(value: &MetricsOverlay) -> &'static str {
    use MetricsOverlay::*;
    match value {
        Field(op) => op.wire(),
        SteadyStateSection => "metrics.steady_state",
        SteadyStateEnabled(_) => "metrics.steady_state.enabled",
        SteadyStateFraction(_) => "metrics.steady_state.fraction",
        SteadyStateHybridLatency(_) => "metrics.steady_state.hybrid_latency",
        SliceDurationSeconds(_) => "metrics.slice_duration_seconds",
        Slos(_) => "metrics.slos",
        TdigestCompression(_) => "metrics.tdigest_compression",
    }
}
fn otel_field(value: &OtelOverlay) -> &'static str {
    use OtelOverlay::*;
    match value {
        Section => "export.otel",
        Field(op) => op.wire(),
        ResourceAttributes(_) => "export.otel.resource_attributes",
        StreamMetricsEnabled(_) => "export.otel.stream_metrics_enabled",
        StreamTimingEnabled(_) => "export.otel.stream_timing_enabled",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn remote_manifest_publication_path_does_not_itself_establish_inference() {
        let discovered = CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay: DatasetOverlay::ResolvedRemoteFormat {
                source: "https://example.invalid/trace.jsonl".to_owned(),
                format: "mooncake_trace".to_owned(),
            },
        });
        for dataset in [
            json!({"type": "file", "path": "https://example.invalid/trace.jsonl"}),
            json!({"type": "file", "path": "https://example.invalid/trace.jsonl", "format": "single_turn"}),
        ] {
            let has_explicit_format = dataset.get("format").is_some();
            let document = json!({"benchmark": {"dataset": dataset}});
            let mut fields = yaml_fields(&document, ["benchmark.dataset"]);
            assert!(fields.contains("datasets.0.path"));
            assert_eq!(fields.contains("datasets.0.format"), has_explicit_format);
            let mut published = fields.clone();
            published.insert("datasets.0.format".to_owned());
            capture_overlay(&mut fields, &discovered);
            assert_eq!(
                fields, published,
                "discovery must publish the resolved format"
            );
        }
        // A coordinate can explicitly select a format even when YAML omitted
        // it. Discovery must retain that intent regardless of capture order.
        let explicit = CanonicalOverlay::DynamicPath {
            path: "datasets.0.format".to_owned(),
            value: json!("single_turn"),
        };
        for operations in [[&explicit, &discovered], [&discovered, &explicit]] {
            let mut fields = BTreeSet::new();
            for operation in operations {
                capture_overlay(&mut fields, operation);
            }
            assert_eq!(fields, BTreeSet::from(["datasets.0.format".to_owned()]));
        }
    }

    #[test]
    fn dynamic_paths_capture_the_projection_selector_spelling() {
        let mut fields = BTreeSet::new();
        capture_overlay(
            &mut fields,
            &CanonicalOverlay::DynamicPath {
                path: "phases.profiling.rate_ramp".to_owned(),
                value: json!(0.5),
            },
        );
        assert!(fields.contains("phases.@profiling.rate_ramp"), "{fields:?}");

        let mut fields = BTreeSet::new();
        capture_overlay(
            &mut fields,
            &CanonicalOverlay::DynamicPath {
                path: "datasets.main.prompts.osl".to_owned(),
                value: json!(16),
            },
        );
        assert!(fields.contains("datasets.@main.prompts.osl"), "{fields:?}");

        // A path with no list segment is captured verbatim.
        let mut fields = BTreeSet::new();
        capture_overlay(
            &mut fields,
            &CanonicalOverlay::DynamicPath {
                path: "endpoint.timeout_seconds".to_owned(),
                value: json!(5),
            },
        );
        assert!(fields.contains("endpoint.timeout_seconds"), "{fields:?}");
    }

    #[test]
    fn yaml_phase_collections_keep_resolved_names_without_default_policy() {
        for benchmark in [
            json!({"profiling": {"type": "concurrency", "concurrency": 2, "duration": 900}}),
            json!({"phases": [
                {"type": "concurrency", "kind": "warmup", "requests": 1},
                {"type": "concurrency", "kind": "profiling", "duration": 900}
            ]}),
        ] {
            let count = if benchmark.get("phases").is_some() {
                2
            } else {
                1
            };
            let fields = config_fields(&json!({"benchmark": benchmark}));
            let phases: Vec<_> = (0..count)
                .map(|index| {
                    json!({
                        "name": format!("resolved-{index}"), "kind": "profiling",
                        "type": "concurrency", "concurrency": 2, "duration": 900,
                        "seamless": false
                    })
                })
                .collect();
            let projected = aiperf_core::model::report::input_config::project_authored(
                json!({"phases": phases}),
                Some(&fields),
            )
            .view;
            for index in 0..count {
                assert_eq!(
                    projected["phases"][index]["name"],
                    format!("resolved-{index}")
                );
                assert!(projected["phases"][index].get("seamless").is_none());
            }
        }
    }

    /// The explicitly selected profile artifact contract records its authored
    /// provenance path from either surface — explicit `native` stays explicit
    /// in the authored provenance while absence records nothing.
    #[test]
    fn profile_contract_overlay_records_its_authored_path() {
        for label in ["--profile-artifact-contract", "artifacts.profile_contract"] {
            let mut fields = BTreeSet::new();
            capture_overlay(
                &mut fields,
                &CanonicalOverlay::ArtifactsField(ArtifactsOverlay::ProfileContract(
                    "native".to_owned(),
                    label,
                )),
            );
            assert!(
                fields.contains("artifacts.profile_contract"),
                "{label} must record the contract path: {fields:?}"
            );
        }
    }

    #[test]
    fn public_selector_uses_identity_owner_and_preserves_display_name() {
        for name in [None, Some("display-name")] {
            let mut dataset = json!({"type": "public", "dataset": "sharegpt"});
            if let Some(name) = name {
                dataset["name"] = json!(name);
            }
            let fields = config_fields(&json!({"benchmark": {"dataset": dataset}}));
            let input = aiperf_core::model::report::input_config::project_authored(
                json!({
                    "datasets": [{"type": "public", "name": "sharegpt"}],
                    "input_config_datasets": {"0": {"name": name}}
                }),
                Some(&fields),
            )
            .view;
            assert_eq!(input["datasets"][0]["name"], name.unwrap_or("sharegpt"));
        }
    }

    #[test]
    fn artifact_format_shorthands_select_only_resolved_output_leaves() {
        let fields = config_fields(&json!({"benchmark": {"artifacts": {
            "records": ["csv", "parquet"], "raw": true, "summary": false
        }}}));
        let artifacts = aiperf_core::config::model::artifacts::Artifacts {
            records_path: Some("unselected.jsonl".to_owned()),
            records_csv_path: Some("records.csv".to_owned()),
            records_parquet_path: Some("records.parquet".to_owned()),
            raw_path: Some("raw.jsonl".to_owned()),
            ..Default::default()
        };
        let genai_perf = aiperf_core::config::model::export::GenaiPerf {
            enabled: true,
            json: false,
            csv: true,
        };
        let input = aiperf_core::model::report::input_config::project_authored(
            json!({"artifacts": artifacts, "export": {"genai_perf": genai_perf}}),
            Some(&fields),
        )
        .view;
        assert_eq!(
            input,
            json!({
                "artifacts": {"records_csv_path": "records.csv", "records_parquet_path": "records.parquet", "raw_path": "raw.jsonl"},
                "export": {"genai_perf": {"json": false}}
            })
        );
    }

    #[test]
    fn artifact_levels_and_trace_aliases_select_actual_wire_members() {
        for level in ["summary", "records", "raw"] {
            let artifacts = aiperf_core::config::model::artifacts::Artifacts {
                records_path: (level != "summary").then(|| "records.jsonl".to_owned()),
                raw_path: (level == "raw").then(|| "raw.jsonl".to_owned()),
                outputs_path: (level == "raw").then(|| "outputs.json".to_owned()),
                ..Default::default()
            };
            let expected = match level {
                "raw" => json!({"records_path": "records.jsonl", "raw_path": "raw.jsonl"}),
                "records" => json!({"records_path": "records.jsonl"}),
                _ => json!({}),
            };
            let resolved = json!({"artifacts": artifacts});
            let fields = config_fields(&json!({"benchmark": {"artifacts": {
                "exportLevel": level, "showTraceTiming": false
            }}}));
            let mut config = aiperf_core::model::report::input_config::project_authored(
                resolved.clone(),
                Some(&fields),
            )
            .view;
            assert_eq!(
                config["artifacts"].as_object_mut().unwrap().remove("trace"),
                Some(json!(false))
            );
            assert_eq!(config["artifacts"], expected);
            let mut fields = BTreeSet::new();
            capture_overlay(
                &mut fields,
                &CanonicalOverlay::ArtifactsField(ArtifactsOverlay::ExportLevel(level.to_owned())),
            );
            let cli =
                aiperf_core::model::report::input_config::project_authored(resolved, Some(&fields))
                    .view;
            assert_eq!(cli["artifacts"], expected);
            assert!(!fields.iter().any(|field| field.ends_with("export_level")));
        }
    }

    #[test]
    fn disabled_records_shorthand_omits_the_resolved_null_path() {
        let fields = config_fields(&json!({"benchmark": {"artifacts": {"records": false}}}));
        assert!(fields.contains("artifacts.records_path"));
        let input = aiperf_core::model::report::input_config::project_authored(
            json!({"artifacts": {
                "records_path": null,
                "records_csv_path": "unselected.csv",
                "records_parquet_path": "unselected.parquet"
            }}),
            Some(&fields),
        )
        .view;
        assert_eq!(input, json!({"artifacts": {}}));
    }

    #[test]
    fn lowered_options_do_not_select_unrelated_resolved_entries() {
        let fields = config_fields(&json!({"benchmark": {"dataset": {
            "type": "file", "promptBatchSize": 2,
            "options": {"Camel.Key": null, "back\\slash": {"nestedNull": null}}
        }}}));
        let input = aiperf_core::model::report::input_config::project_authored(
            json!({"datasets": [{
                "type": "file", "options": {"text_batch_size": 2,
                    "Camel.Key": null, "back\\slash": {"nestedNull": null},
                    "derived_default": "not authored"}
            }]}),
            Some(&fields),
        )
        .view;
        assert_eq!(
            input["datasets"][0]["options"],
            json!({
                "text_batch_size": 2, "Camel.Key": null, "back\\slash": {"nestedNull": null}
            })
        );
    }

    #[test]
    fn rate_series_provenance_selects_only_typed_points() {
        for series in [
            json!([[0, 1000], [1, 2000]]),
            json!([{"timeS": 0, "qps": 1000}, {"time_s": 1, "qps": 2000}]),
            json!({"points": [[0, 1000], [1, 2000]]}),
            json!({"points": [{"time_s": 0, "qps": 1000}, {"timeS": 1, "qps": 2000}]}),
            json!("series.json"),
            json!({"path": "series.json"}),
        ] {
            let fields = config_fields(&json!({"benchmark": {
                "phases": [{"type": "poisson", "rateSeries": series}]
            }}));
            let input = aiperf_core::model::report::input_config::project_authored(
                json!({
                    "phases": [{"type": "poisson", "kind": "profiling", "concurrency": 1,
                        "rate_series": {"points": [
                            {"time_s": 0.0, "qps": 1000.0},
                            {"time_s": 1.0, "qps": 2000.0}
                        ]}}]
                }),
                Some(&fields),
            )
            .view;
            assert_eq!(
                input["phases"][0]["rate_series"],
                json!({"points": [
                    {"time_s": 0.0, "qps": 1000.0}, {"time_s": 1.0, "qps": 2000.0}
                ]}),
                "{fields:?}"
            );
            assert!(input["phases"][0].get("concurrency").is_none());
            assert!(!fields.iter().any(|field| field.ends_with(".path")));
        }
    }
}

#[cfg(test)]
mod placement_tests {
    use serde_json::Value;

    use super::{config_datasets, yaml_fields};

    /// Placement is read from the descriptor inventory, so a renamed config
    /// key resolves to the wire store its descriptor declares.
    #[test]
    fn declared_placement_resolves_the_renamed_config_keys() {
        let (leaves, sections) = super::declared_placement();
        let resolve = |key: &str| leaves.get(key).or_else(|| sections.get(key)).cloned();
        for (key, wire) in [
            ("otel", "export.otel"),
            ("mlflow", "export.mlflow"),
            ("wandb", "export.wandb"),
            ("otel.metrics_url", "export.otel.endpoint"),
            ("otel.gen_ai_provider", "export.otel.provider"),
            ("endpoint.timeout", "endpoint.timeout_seconds"),
            ("artifacts.prefix", "artifacts.export_stem"),
            ("artifacts.slice_duration", "metrics.slice_duration_seconds"),
        ] {
            assert_eq!(resolve(key).as_deref(), Some(wire), "{key}");
        }
    }

    /// The records-confined observation view (config_yaml_value) is
    /// observationally equivalent for provenance: a document whose dataset
    /// records carry wide integers yields the identical yaml_fields path-set
    /// and InputConfigDataset map as the same document with ordinary small
    /// integers — singular and plural datasets, operation-selected fragments,
    /// nested arrays/maps, explicit nulls/empty containers, marker-looking
    /// strings, and dataset name/path.
    #[test]
    fn records_wide_observation_view_is_provenance_equivalent() {
        use crate::resolve::options::config::yaml_value::ConfigYamlValue;
        const WIDE_A: &str = "18446744073709551616";
        const WIDE_B: &str = "18446744073709551617";
        let wide_documents = [
            // Singular dataset with nested containers, explicit nulls, and
            // marker-looking strings inside records.
            format!(
                r#"{{"benchmark":{{"dataset":{{"type":"file","name":"main","path":"p.jsonl","records":[{{"hash_ids":[{WIDE_A},{WIDE_B}],"note":"18446744073709551616","nested":{{"more":[null,[]]}}}},null],"options":{{"seed":7}}}}}}}}"#
            ),
            // Plural datasets, the second carrying the wide records.
            format!(
                r#"{{"benchmark":{{"datasets":[{{"type":"synthetic","name":"synth","entries":1}},{{"type":"file","path":"w.jsonl","records":[{{"hash_ids":[{WIDE_A}]}}]}}]}}}}"#
            ),
            // CR (`spec`-prefixed) shape.
            format!(
                r#"{{"spec":{{"benchmark":{{"dataset":{{"type":"file","records":[{{"hash_ids":[{WIDE_B}]}}]}}}}}}}}"#
            ),
        ];
        let wide_leaf_pointers = [
            "/benchmark/dataset/records/0/hash_ids/0",
            "/benchmark/datasets/1/records/0/hash_ids/0",
            "/spec/benchmark/dataset/records/0/hash_ids/0",
        ];
        for (wide_source, wide_pointer) in wide_documents.into_iter().zip(wide_leaf_pointers) {
            let ordinary_source = wide_source
                .replace(WIDE_A, "42")
                .replace(WIDE_B, "43")
                .replace(r#""42""#, r#""note-value""#);
            let wide_tree = ConfigYamlValue::parse_json_exact(&wide_source)
                .expect("parse wide")
                .normalize(&mut Vec::new())
                .expect("normalize wide");
            let wide_view = wide_tree
                .provenance_observation_value()
                .expect("wide records observation view");
            let ordinary: Value = serde_json::from_str(&ordinary_source).expect("ordinary");
            // Non-vacuous: the wide leaf really is its exact decimal string
            // in the view (no bare wide integer survives).
            assert!(
                wide_view
                    .pointer(wide_pointer)
                    .is_some_and(Value::is_string),
                "the wide leaf is its decimal string in the view: {wide_view}"
            );
            for keys in [
                vec!["benchmark.dataset"],
                vec!["benchmark.datasets"],
                vec!["benchmark.dataset", "benchmark.phases.type"],
                vec!["benchmark.dataset.options"],
            ] {
                assert_eq!(
                    yaml_fields(&wide_view, keys.iter().copied()),
                    yaml_fields(&ordinary, keys.iter().copied()),
                    "identical path-set for {keys:?}: {wide_source}"
                );
            }
            // Compare the observable serialized provenance, not a new
            // production PartialEq surface added solely for this test.
            assert_eq!(
                serde_json::to_value(config_datasets(&wide_view))
                    .expect("serialize wide observation metadata"),
                serde_json::to_value(config_datasets(&ordinary))
                    .expect("serialize ordinary observation metadata"),
                "identical InputConfigDataset map: {wide_source}"
            );
        }
    }

    /// The observation view never substitutes outside the records owners: a
    /// wide integer under `dataset.options` (a provenance-relevant control
    /// dictionary) refuses instead of becoming a string.
    #[test]
    fn provenance_view_refuses_wide_control_values() {
        use crate::resolve::options::config::yaml_value::ConfigYamlValue;
        let tree = ConfigYamlValue::parse_json_exact(
            r#"{"benchmark":{"dataset":{"options":{"wide":18446744073709551616}}}}"#,
        )
        .expect("parse");
        assert!(
            tree.provenance_observation_value().is_err(),
            "a wide control value must refuse, not substitute"
        );
    }

    /// A member authored as `null` is not authorship: the collector returns
    /// immediately for a null value, so the section marker survives and the
    /// leaf does not.
    ///
    /// This is the collector half of the null-member divergence the engine
    /// rule documents (`aiperf_engine::runtime::registry_validation`). It
    /// lives here because this crate owns collection, and it is the test that
    /// fails if collection starts recording a null leaf — the runtime rule
    /// would then refuse a null-authored member that the oracle refuses for
    /// the same reason. The rule's acceptance given this projection is pinned
    /// by `aiperf_engine::runtime::registry_validation`'s
    /// `a_null_tokenizer_member_is_accepted`.
    #[test]
    fn a_null_member_records_the_section_but_no_leaf() {
        let document = serde_json::json!({"benchmark": {"tokenizer": {"name": null}}});
        let fields = yaml_fields(&document, ["benchmark.tokenizer"]);
        assert!(
            fields.contains("tokenizer."),
            "the section marker must survive a null member: {fields:?}"
        );
        assert!(
            !fields.contains("tokenizer.name"),
            "a null member must not be recorded as authorship: {fields:?}"
        );
    }
}
