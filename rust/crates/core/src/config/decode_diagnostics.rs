// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Field-path redaction policy for `serde_path_to_error` decode diagnostics.
//!
//! A decode refusal may name the failing field, but never an authored value
//! or an authored map key: endpoint credentials and other tenant literals
//! live in these maps. This module is the single owner of "which path
//! segments are authored text rather than schema vocabulary", shared by the
//! Config-v2 authoring decode, the native Kubernetes envelope diagnostics,
//! and the direct runner-v2 request decode. The closed diagnostic itself is
//! built by `crate::model::exchange::diagnostics`.

/// Config-v2 authoring struct fields whose children are entirely
/// tenant-authored (HTTP header names, template variable names, OTLP
/// resource-attribute keys, MLflow tag keys, dataset/exporter option keys,
/// ...) rather than schema vocabulary declared by `ConfigV2Document` and its
/// nested `Config*` structs in `aiperf_workloads::resolve::config::document` and
/// `aiperf_workloads::resolve::config::sections`. A decode-error path segment immediately
/// inside one of these field names is redacted regardless of where in the
/// tree it occurs; keep this list in sync with any new
/// `BTreeMap<String, _>`/`serde_json::Map<String, _>` authoring field added
/// there.
///
/// Audited against every string-keyed map field on the Config-v2 authoring
/// decode structs (`aiperf_workloads::resolve::config::document`, `aiperf_workloads::resolve::config::sections`,
/// and the `Canonical*Yaml` structs in
/// `aiperf_workloads::resolve::options::canonical_options`): `variables`, `extra`, `slos`,
/// `params`, `options`, `filters`, `sla`, `resourceAttributes`,
/// `mooncake_trace_to_hf_mapping`, `headers`, and `tags` are authoring-decoded
/// and covered here; the remaining string-keyed maps (`variation_values`,
/// sweep coordinate `values`, and provenance `dependencies`) are built during
/// or after materialization, never decoded under a `serde_path_to_error`
/// tracker, so their keys cannot reach a diagnostic path. Failures outside
/// the typed decode errors fall back to the generic location-free diagnostic
/// instead.
///
/// The resolved `crate::config::model` maps are NOT covered here even though
/// they are decoded under a tracker: the direct runner-v2 request decodes a
/// complete `BenchmarkRun`, so its model maps need
/// [`BENCHMARK_RUN_OPEN_MAP_FIELD_NAMES`].
///
/// Two further string-keyed map shapes ARE authoring-decoded under a
/// tracker but cannot expose an authored key through a decode-error path,
/// for a separate reason: the `Config*Capture.captured` flatten maps
/// (`aiperf_workloads::resolve::config::sections`) and `ConfigStreamingComponent.config`
/// (`canonical_options/dataset_stream.rs`) hold opaque
/// `serde_json::Value`s. A `Map<String, Value>` decode never fails on a
/// value's type (every JSON value is a valid `Value`), and their keys are
/// either declared fields or flatten-absorbed, so `deny_unknown_fields`
/// never names one; only the typed re-decode of a captured section can
/// fail, and those targets are the listed open maps or closed structs
/// above. Any NEW authoring map whose values decode to a stricter type than
/// `Value` must be added to this list.
pub const CONFIG_V2_OPEN_MAP_FIELD_NAMES: &[&str] = &[
    "variables",
    "extra",
    "slos",
    "params",
    "options",
    "filters",
    "sla",
    "resourceAttributes",
    "resource_attributes",
    "customResourceAttributes",
    "custom_resource_attributes",
    "headers",
    "tags",
    // `CanonicalDatasetYaml::mooncake_trace_to_hf_mapping`
    // (`aiperf_workloads::resolve::options::canonical_options::dataset`): authored
    // trace-field -> HF-column names, a `BTreeMap<String, String>` decoded
    // under the section tracker.
    "mooncake_trace_to_hf_mapping",
    "mooncakeTraceToHfMapping",
];

/// Whether the accumulated, not-yet-redacted dotted path (up to and
/// including the segment just appended) ends in one of
/// [`CONFIG_V2_OPEN_MAP_FIELD_NAMES`]. A `[i]`-suffixed path never names a
/// field, so it is never an open map itself.
#[must_use]
pub fn is_config_v2_open_map_field(path: &str) -> bool {
    if path.ends_with(']') {
        return false;
    }
    let field = path.rsplit('.').next().unwrap_or(path);
    CONFIG_V2_OPEN_MAP_FIELD_NAMES.contains(&field)
}

/// String-keyed `BenchmarkRun` fields whose keys are authored text rather
/// than schema vocabulary, beyond the Config-v2 authoring names
/// ([`CONFIG_V2_OPEN_MAP_FIELD_NAMES`]): the resolved model's sweep `values`,
/// export `metrics`, `endpoint_profiles`, dataset stream `config`, and
/// tokenizer `per_model` maps. A decode-error path segment below one is
/// redacted.
///
/// Audited against every string-keyed map field on the `BenchmarkRun` decode
/// graph (`crate::config::model`): the maps whose keys are schema vocabulary
/// rather than authored text are deliberately absent — `ShadowReplay::actions`
/// is keyed by the `DatasetActionKind` enum (variant names, never authored),
/// and `BenchmarkConfig::input_config_datasets` is keyed by `usize` (a
/// sequence index). Every other string-keyed map is either listed here, in
/// [`CONFIG_V2_OPEN_MAP_FIELD_NAMES`], or holds opaque
/// `serde_json::Value`s that cannot fail a typed decode.
pub const BENCHMARK_RUN_OPEN_MAP_FIELD_NAMES: &[&str] = &[
    "values",
    "metrics",
    "endpoint_profiles",
    "config",
    // `Tokenizer::per_model` (`aiperf_core::config::model::tokenizer`):
    // wire-model name -> tokenizer name, a `BTreeMap<String, String>`.
    "per_model",
];

/// Whether a `BenchmarkRun` decode-error path segment names an authored map
/// whose children are tenant text. Covers both the Config-v2 authoring maps
/// and the [`BENCHMARK_RUN_OPEN_MAP_FIELD_NAMES`] additions, so a path that
/// is prefixed with the request envelope (`run.cfg.…`) is handled by the same
/// last-segment rule.
#[must_use]
pub fn is_benchmark_run_open_map_field(path: &str) -> bool {
    if is_config_v2_open_map_field(path) {
        return true;
    }
    if path.ends_with(']') {
        return false;
    }
    let field = path.rsplit('.').next().unwrap_or(path);
    // Benchmark metrics is closed; export.console_txt.metrics is the authored
    // map. Keep its keys hidden without hiding slice_duration_seconds.
    if field == "metrics" {
        return path == "export.console_txt.metrics"
            || path.ends_with(".export.console_txt.metrics");
    }
    BENCHMARK_RUN_OPEN_MAP_FIELD_NAMES.contains(&field)
}

/// Frame a custom decoder's value-free field diagnostic so the closed
/// diagnostic can recover the schema field name the buffered decoder lost.
///
/// A hand-written `Deserialize` impl that buffers its input into
/// `serde_json::Value` (the `Phase` discriminator, for example) cannot let
/// `serde_path_to_error` record the failing member: the tracker only sees the
/// struct boundary. The decoder therefore names the field and the expected
/// type inside the message. Both are static schema vocabulary chosen by the
/// decoder — never the authored value — and the message keeps serde's own
/// `invalid type: `/`invalid value: ` prefix so `classify_message` still
/// assigns the right closed code.
///
/// The `[field=…]` suffix is the frame
/// [`custom_field_diagnostic`] parses back out. Keep the two in sync.
const FIELD_FRAME_OPEN: &str = " [field=";
const FIELD_FRAME_CLOSE: char = ']';

/// Value-free `invalid_type` message for a custom decoder's wrong-typed
/// `field`, naming the `expected` type.
#[must_use]
pub fn invalid_type_for_field(field: &str, expected: &str) -> String {
    format!("invalid type: expected {expected}{FIELD_FRAME_OPEN}{field}{FIELD_FRAME_CLOSE}")
}

/// Value-free `invalid_value` message for a custom decoder's rejected
/// `field`, naming the `expected` domain.
#[must_use]
pub fn invalid_value_for_field(field: &str, expected: &str) -> String {
    format!("invalid value: expected {expected}{FIELD_FRAME_OPEN}{field}{FIELD_FRAME_CLOSE}")
}

/// Value-free `invalid_type` message for a custom decoder whose whole input
/// has the wrong shape (no single field to name).
#[must_use]
pub fn invalid_type_expected(expected: &str) -> String {
    format!("invalid type: expected {expected}")
}

/// Recover the field name and a static elaboration from a message built by
/// [`invalid_type_for_field`], [`invalid_value_for_field`], or
/// [`invalid_type_expected`].
///
/// Returns `(field, message)` where `field` is `None` for the whole-input
/// form and `message` is the value-free `expected …` clause. Returns `None`
/// for any other message, including serde's own `invalid type: …` messages
/// (which embed the authored value and must stay dropped) and a frame whose
/// ` at line …` tail is not streaming serde_json's numeric position.
#[must_use]
pub fn custom_field_diagnostic(message: &str) -> Option<(Option<String>, String)> {
    // Streaming serde_json adds a position after the custom decoder's frame.
    // Strip only its exact numeric suffix; any other ` at line ` tail is not a
    // shape this module built, so refuse the message rather than re-parse text
    // that was never framed.
    let message = match message.rsplit_once(" at line ") {
        Some((framed, position)) => match position.split_once(" column ") {
            Some((line, column))
                if !line.is_empty()
                    && !column.is_empty()
                    && line.bytes().all(|byte| byte.is_ascii_digit())
                    && column.bytes().all(|byte| byte.is_ascii_digit()) =>
            {
                framed
            }
            _ => return None,
        },
        None => message,
    };
    let rest = message
        .strip_prefix("invalid type: ")
        .or_else(|| message.strip_prefix("invalid value: "))?;
    let (expected, field) = match rest.rsplit_once(FIELD_FRAME_OPEN) {
        Some((expected, framed)) => {
            let field = framed.strip_suffix(FIELD_FRAME_CLOSE)?;
            (expected, Some(field.to_owned()))
        }
        None => (rest, None),
    };
    let expected = expected.strip_prefix("expected ")?;
    Some((field, format!("expected {expected}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_v2_open_map_predicate_matches_authoring_maps_only() {
        for path in [
            "extra",
            "benchmark.endpoint.extra",
            "variables",
            "benchmark.endpoint.headers",
            "benchmark.mlflow.tags",
        ] {
            assert!(is_config_v2_open_map_field(path), "{path}");
        }
        for path in [
            "",
            "benchmark",
            "benchmark.endpoint.url",
            "benchmark.phases[0]",
        ] {
            assert!(!is_config_v2_open_map_field(path), "{path}");
        }
    }

    #[test]
    fn benchmark_run_predicate_adds_resolved_run_maps() {
        for path in [
            "run.cfg.models[0].values",
            "run.cfg.export.console_txt.metrics",
            "run.cfg.endpoint_profiles",
            "run.cfg.datasets[0].config",
            "run.cfg.endpoint.headers",
            // `Tokenizer::per_model`: the map key is a wire-model name. The
            // predicate is evaluated on the accumulated path *up to* the map
            // field; the renderer redacts every segment below it, so the key
            // itself is never passed to the predicate.
            "run.cfg.tokenizer.per_model",
        ] {
            assert!(is_benchmark_run_open_map_field(path), "{path}");
        }
        for path in [
            "run.cfg.endpoint.url",
            "run.cfg.phases[0]",
            "run.cfg.metrics",
            "cfg.metrics",
            "values[0]",
            // The authored key is not itself a schema field.
            "run.cfg.tokenizer.per_model.sk-CANARY-498",
        ] {
            assert!(!is_benchmark_run_open_map_field(path), "{path}");
        }
    }

    #[test]
    fn config_v2_predicate_covers_the_authoring_dataset_maps() {
        for path in [
            "benchmark.dataset.mooncake_trace_to_hf_mapping",
            "benchmark.datasets[0].mooncake_trace_to_hf_mapping",
            "benchmark.datasets[0].filters",
            "benchmark.phases[0].sla",
        ] {
            assert!(is_config_v2_open_map_field(path), "{path}");
        }
    }

    #[test]
    fn custom_field_diagnostic_round_trips_the_value_free_frame() {
        assert_eq!(
            custom_field_diagnostic(&invalid_type_for_field("type", "a string")),
            Some((Some("type".to_owned()), "expected a string".to_owned()))
        );
        assert_eq!(
            custom_field_diagnostic(&invalid_value_for_field("type", "a known phase type")),
            Some((
                Some("type".to_owned()),
                "expected a known phase type".to_owned()
            ))
        );
        assert_eq!(
            custom_field_diagnostic(&invalid_type_expected("an object")),
            Some((None, "expected an object".to_owned()))
        );
    }

    #[test]
    fn custom_field_diagnostic_accepts_only_numeric_json_positions() {
        let framed = invalid_type_for_field("type", "a string");
        assert_eq!(
            custom_field_diagnostic(&format!("{framed} at line 2 column 17")),
            custom_field_diagnostic(&framed)
        );
        for suffix in [" at line x column 1", " at line 1 column secret", " extra"] {
            assert_eq!(custom_field_diagnostic(&format!("{framed}{suffix}")), None);
        }
    }

    #[test]
    fn custom_field_diagnostic_ignores_serde_messages_that_embed_a_value() {
        for message in [
            // serde's own wrong-type message embeds the authored value.
            r#"invalid type: string "sk-CANARY-498", expected a string"#,
            // An authored value that itself contains the frame cannot be
            // mistaken for the decoder's own message.
            r#"invalid type: string "x [field=y]", expected a string"#,
            "missing field `timeout`",
            "unknown field `sk-CANARY-498`",
        ] {
            assert_eq!(custom_field_diagnostic(message), None, "{message}");
        }
    }
}
