// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed post-report export policy.
//!
//! Console display metadata is projected from `crate::model::metrics::CATALOG` at
//! test projection (`META`), so the catalog is the only place a header, console
//! group, display order, or dev/error-only flag is authored.
//! Envelope values are opaque and echoed verbatim by the runner.

#[cfg(test)]
use crate::model::metrics::capabilities::Capabilities;
#[cfg(test)]
use crate::model::metrics::catalog::{CATALOG, MetricFlags};
use std::collections::BTreeMap;
#[cfg(test)]
use std::sync::LazyLock;

use crate::model::report::export_config::MetricVisibility;
use serde::{Deserialize, Serialize};

/// Name of the environment variable overriding [`console_export_width`].
///
/// @env type: u16
/// @env default: const
/// @env description: Fixed console-export render width pinning `profile_export_console.txt` (and the non-tty live console) independent of the terminal, so CI logs match the saved artifact; it also pins the eval completion display's `eval_export_console.txt` artifact and its piped stderr rendering. Must parse as an integer in [40, 10000]; unset uses the default of 140. An explicitly set but unparseable or out-of-range value does not error: it is logged via `tracing::warn!` naming the variable and offending value, and the default of 140 is used instead (the production caller resolves this through an infallible default combinator).
const AIPERF_UI_CONSOLE_EXPORT_WIDTH_ENV: &str = "AIPERF_UI_CONSOLE_EXPORT_WIDTH";
/// Default fixed console render width when unset.
const DEFAULT_CONSOLE_EXPORT_WIDTH: u16 = 140;
/// Minimum authored console export width.
const CONSOLE_EXPORT_WIDTH_MIN: u16 = 40;
/// Maximum authored console export width.
const CONSOLE_EXPORT_WIDTH_MAX: u16 = 10000;

/// Resolve the fixed console-export render width from
/// `AIPERF_UI_CONSOLE_EXPORT_WIDTH`, defaulting to `DEFAULT_CONSOLE_EXPORT_WIDTH` and
/// clamped to `[40, 10000]` to mirror Python's bounded `_UISettings` field. The
/// width pins `profile_export_console.txt` (and the non-tty live console)
/// independent of the terminal, so CI logs match the saved artifact.
///
/// Unset uses the default. A present but unparseable or out-of-range value is
/// a warn-and-default read (logged via `tracing::warn!` naming
/// `AIPERF_UI_CONSOLE_EXPORT_WIDTH_ENV` and the offending value) rather than
/// a hard error -- see [`AIPERF_UI_CONSOLE_EXPORT_WIDTH_ENV`] for why.
pub fn console_export_width() -> u16 {
    let raw = match crate::env::read_raw(AIPERF_UI_CONSOLE_EXPORT_WIDTH_ENV) {
        Ok(Some(raw)) => raw,
        Ok(None) => return DEFAULT_CONSOLE_EXPORT_WIDTH,
        Err(error) => {
            tracing::warn!(
                "{error}; using default console export width {DEFAULT_CONSOLE_EXPORT_WIDTH}"
            );
            return DEFAULT_CONSOLE_EXPORT_WIDTH;
        }
    };
    match raw.trim().parse::<u16>() {
        Ok(value) if (CONSOLE_EXPORT_WIDTH_MIN..=CONSOLE_EXPORT_WIDTH_MAX).contains(&value) => {
            value
        }
        _ => {
            tracing::warn!(
                "{AIPERF_UI_CONSOLE_EXPORT_WIDTH_ENV} rejected value {raw:?}; expected an integer in [{CONSOLE_EXPORT_WIDTH_MIN}, {CONSOLE_EXPORT_WIDTH_MAX}], using default {DEFAULT_CONSOLE_EXPORT_WIDTH}"
            );
            DEFAULT_CONSOLE_EXPORT_WIDTH
        }
    }
}

/// Display metadata for one console metric.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleMetricMeta {
    /// Display header.
    pub header: String,
    /// Console group id.
    pub group: String,
    /// Explicit display order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_order: Option<u32>,
    /// Internal (dev-only) metric.
    #[serde(default, skip_serializing_if = "is_false")]
    pub internal: bool,
    /// Experimental (dev-only) metric.
    #[serde(default, skip_serializing_if = "is_false")]
    pub experimental: bool,
    /// Error-only metric.
    #[serde(default, skip_serializing_if = "is_false")]
    pub error_only: bool,
    /// HTTP-trace timing metric (renders in the dedicated trace table).
    #[serde(default, skip_serializing_if = "is_false")]
    pub http_trace: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Metric display metadata, projected from the catalog.
///
/// Every field derives from `CATALOG`, so the catalog stays the one source for
/// a console header, group, or display order; a hand-maintained copy would
/// shadow it on the path users actually see and drift from it silently.
#[cfg(test)]
struct StaticMeta {
    console_metrics: BTreeMap<String, ConsoleMetricMeta>,
}

#[cfg(test)]
static META: LazyLock<StaticMeta> = LazyLock::new(|| {
    let mut console_metrics = BTreeMap::new();

    for spec in CATALOG.iter() {
        let name = spec.def.id.to_string();
        let internal = spec.flags.developer_internal();
        let experimental = spec.flags.contains(MetricFlags::EXPERIMENTAL);
        let error_only = spec.applies.contains(Capabilities::UNSUCCESSFUL);

        console_metrics.insert(
            name,
            ConsoleMetricMeta {
                header: spec.def.header.to_string(),
                group: spec.console_group.as_str().to_string(),
                display_order: spec.def.display_order,
                internal,
                experimental,
                error_only,
                http_trace: spec.applies.contains(Capabilities::HTTP_TRACE),
            },
        );
    }

    StaticMeta { console_metrics }
});

#[cfg(test)]
mod wire_tests {
    use super::*;

    #[test]
    fn export_policy_rejects_producer_supplied_identity_and_input_copies() {
        for field in [
            "benchmark_id",
            "cli_command",
            "input_config",
            "aiperf_version",
            "run_info",
        ] {
            let error = serde_json::from_value::<GenaiPerf>(serde_json::json!({
                "enabled": false,
                "json": false,
                "csv": false,
                field: "producer-injected",
            }))
            .expect_err("genai-perf policy must not decode run identity or input copies");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }

        for field in ["benchmark_id", "input_config", "aiperf_version"] {
            let error = serde_json::from_value::<ServerMetricsExport>(serde_json::json!({
                "json": true,
                "csv": false,
                field: "producer-injected",
            }))
            .expect_err("server-metrics policy must not decode run identity or input copies");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }
    }
}

/// Fixed-width console artifact policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleTxt {
    /// The `.txt` artifact is always written.
    pub enabled: bool,
    /// Fixed render width.
    pub width: u16,
    /// Base metrics title.
    pub title: String,
    /// Per-registered-tag console metadata.
    pub metrics: BTreeMap<String, ConsoleMetricMeta>,
    /// Configured model names used to select model-labeled server metrics.
    pub model_names: Vec<String>,
    /// Render the dedicated HTTP trace-timing table. Authored from the
    /// resolved `artifacts.trace` fold (`--trace`/`--show-trace-timing`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub trace_timing: bool,
    /// Render the GPU vendor disclaimer and per-GPU telemetry tables.
    /// Authored from the resolved `gpu_telemetry.enabled`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub gpu_telemetry: bool,
    /// Percent threshold for the usage-discrepancy warning.
    pub usage_diff_threshold_pct: f64,
    /// Percent threshold for the OSL-mismatch warning.
    pub osl_mismatch_threshold_pct: f64,
    /// Absolute token cap for the OSL-mismatch warning.
    pub osl_mismatch_max_tokens: f64,
}

/// Aiperf-v1 summary sink policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenaiPerf {
    /// Whether the sink runs at all (either format selected).
    pub enabled: bool,
    /// Whether `profile_export_aiperf.json` is written.
    pub json: bool,
    /// Whether `profile_export_aiperf.csv` is written.
    pub csv: bool,
}

/// OTLP/HTTP metrics sink.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OtelExport {
    /// Whether the OTLP sink runs.
    pub enabled: bool,
    /// OTLP metrics endpoint (`<url>/v1/metrics`).
    pub endpoint: String,
    /// GenAI provider label (`--gen-ai-provider`), present when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Emit terminal request metric records to the live OTLP sink.
    pub stream_metrics_enabled: bool,
    /// Emit phase lifecycle and progress records to the live OTLP sink.
    pub stream_timing_enabled: bool,
    /// Resource attributes attached to every metric.
    pub resource_attributes: std::collections::BTreeMap<String, String>,
    /// Bounded native OTLP queue capacity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buffer_capacity: Option<usize>,
    /// Maximum completed records in one native OTLP export batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_batch_records: Option<usize>,
    /// Maximum interval between native OTLP exports in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flush_interval_seconds: Option<f64>,
}

/// MLflow REST uploader sink.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MlflowExport {
    /// Whether the sink runs.
    pub enabled: bool,
    /// Artifact globs to upload.
    pub artifact_globs: Vec<String>,
    /// Tracking server URI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tracking_uri: Option<String>,
    /// Experiment name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    /// Run name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_name: Option<String>,
    /// Parent MLflow run id (`--mlflow-parent-run-id`), present when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_run_id: Option<String>,
    /// Run tags.
    pub tags: std::collections::BTreeMap<String, String>,
    /// Best-effort logged parameters; currently empty.
    pub params: std::collections::BTreeMap<String, String>,
}

/// Weights & Biases sink.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "WandbExportFields")]
pub struct WandbExport {
    /// W&B entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity: Option<String>,
    /// W&B project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// W&B run name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_name: Option<String>,
    /// W&B run tags (`--wandb-tag`), present when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    /// Optional AIPerf datastore receiver URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_url: Option<String>,
    /// Explicit opt-in to online W&B upload; offline export remains the default.
    #[serde(default, skip_serializing_if = "is_false")]
    pub online: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WandbExportFields {
    #[serde(default)]
    entity: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    run_name: Option<String>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    sync_url: Option<String>,
    #[serde(default)]
    online: bool,
}

impl TryFrom<WandbExportFields> for WandbExport {
    type Error = &'static str;

    fn try_from(fields: WandbExportFields) -> Result<Self, Self::Error> {
        if fields.online && fields.sync_url.is_some() {
            return Err("export.wandb.online cannot be combined with export.wandb.sync_url");
        }
        if fields.online
            && fields
                .project
                .as_deref()
                .is_none_or(|name| name.trim().is_empty())
        {
            return Err("export.wandb.online requires a nonempty export.wandb.project");
        }
        Ok(Self {
            entity: fields.entity,
            project: fields.project,
            run_name: fields.run_name,
            tags: fields.tags,
            sync_url: fields.sync_url,
            online: fields.online,
        })
    }
}

/// Export policy; omitted sinks decode as disabled. When resolved server-metrics
/// collection is enabled, its formats replace the JSON/CSV/Parquet toggles in
/// both directions, including disabling unselected formats. When collection is
/// disabled, the authored sink toggles are preserved unchanged.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Export {
    /// Developer-gated metric visibility resolved by the native parent.
    pub visibility: MetricVisibility,
    /// aiperf-v1 summary sink.
    pub genai_perf: GenaiPerf,
    /// Console artifact sink.
    pub console_txt: ConsoleTxt,
    /// OTLP/HTTP metrics sink (present when `--otel-url` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub otel: Option<OtelExport>,
    /// MLflow uploader (present when `--mlflow-tracking-uri` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlflow: Option<MlflowExport>,
    /// W&B sink (present when `--wandb-project` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wandb: Option<WandbExport>,
    /// Server-metrics JSON/CSV summary sink. Enabled collection formats take
    /// precedence over these authored booleans; disabled collection preserves them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_metrics: Option<ServerMetricsExport>,
    /// Server-metrics Parquet sink with the same collection-format precedence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parquet: Option<ParquetExport>,
    /// Plugin-provided exporter sinks (empty when none are configured).
    ///
    /// Each entry identifies a plugin-registered exporter by `id` and passes
    /// `parameters` opaquely to that exporter. Dispatch is deferred to
    /// execution preparation when the frozen plugin universe is available.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plugin_exporters: Vec<PluginExport>,
}

/// A plugin-provided post-report exporter sink.
///
/// The `id` selects a factory registered by a loaded plugin; `parameters` is
/// forwarded opaquely to that factory. Static validation accepts any
/// syntactically valid ID; full registry lookup is deferred to runtime.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginExport {
    /// Plugin-registered exporter ID (e.g. `"vendor/metrics-out:1.0"`).
    #[serde(deserialize_with = "crate::config::plugin_id::deserialize_plugin_id")]
    pub id: String,
    /// Freeform parameters forwarded to the plugin exporter factory.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub parameters: serde_json::Value,
}

/// Server-metrics summary sink policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerMetricsExport {
    /// Emit `server_metrics_export.json`.
    pub json: bool,
    /// Emit `server_metrics_export.csv`.
    pub csv: bool,
}

/// Server-metrics Parquet sink toggle.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetExport {
    /// Emit `server_metrics_export.parquet`.
    pub enabled: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wandb_online_requires_explicit_opt_in_and_excludes_sync_url() {
        let offline: WandbExport =
            serde_json::from_str(r#"{"project":"example"}"#).expect("default offline W&B");
        assert!(!offline.online);
        // A defaulted flag is omitted from serialized configs.
        assert!(serde_json::to_value(&offline).expect("serialize W&B")["online"].is_null());

        let online: WandbExport = serde_json::from_str(r#"{"project":"example","online":true}"#)
            .expect("explicit online W&B");
        assert!(online.online);
        assert_eq!(
            serde_json::to_value(&online).expect("serialize W&B")["online"],
            serde_json::Value::Bool(true)
        );
        assert!(
            serde_json::from_str::<WandbExport>(
                r#"{"project":"example","online":true,"sync_url":"http://localhost"}"#
            )
            .is_err()
        );
        assert!(serde_json::from_str::<WandbExport>(r#"{"online":true}"#).is_err());
        assert!(serde_json::from_str::<WandbExport>(r#"{"project":"  ","online":true}"#).is_err());
        assert!(serde_json::from_str::<WandbExport>(r#"{"online":"true"}"#).is_err());
        assert!(serde_json::from_str::<WandbExport>(r#"{"unexpected":true}"#).is_err());
    }

    fn export_for_test(model_names: Vec<String>) -> Export {
        Export {
            visibility: MetricVisibility::default(),
            genai_perf: GenaiPerf {
                enabled: true,
                json: true,
                csv: true,
            },
            console_txt: ConsoleTxt {
                enabled: true,
                width: console_export_width(),
                title: "NVIDIA AIPerf".to_string(),
                metrics: META.console_metrics.clone(),
                model_names,
                trace_timing: false,
                gpu_telemetry: false,
                usage_diff_threshold_pct: crate::model::metrics::MetricsConfig::default()
                    .usage_diff_threshold_pct,
                osl_mismatch_threshold_pct: crate::model::metrics::MetricsConfig::default()
                    .osl_mismatch_threshold_pct,
                osl_mismatch_max_tokens: crate::model::metrics::MetricsConfig::default()
                    .osl_mismatch_max_tokens,
            },
            otel: None,
            mlflow: None,
            wandb: None,
            server_metrics: None,
            parquet: None,
            plugin_exporters: Vec::new(),
        }
    }

    /// The projection covers the catalog exactly and agrees with it field by
    /// field.
    ///
    /// A length-only assertion would pass even when the metadata has drifted
    /// away from the catalog, so the comparison is per-metric.
    #[test]
    fn projected_metadata_covers_the_catalog_exactly() {
        assert_eq!(META.console_metrics.len(), CATALOG.len());

        for spec in CATALOG.iter() {
            let name = spec.def.id;
            let meta = META
                .console_metrics
                .get(name)
                .unwrap_or_else(|| panic!("catalog metric {name} missing console metadata"));
            assert_eq!(meta.header, spec.def.header, "header for {name}");
            assert_eq!(
                meta.group,
                spec.console_group.as_str(),
                "console group for {name}"
            );
            assert_eq!(
                meta.display_order, spec.def.display_order,
                "display order for {name}"
            );
            assert_eq!(
                meta.internal,
                spec.flags.developer_internal(),
                "internal flag for {name}"
            );
        }
    }

    #[test]
    fn default_profile_metadata_groups_canonical_spec_decode_metrics() {
        let export = export_for_test(Vec::new());
        let headers = [
            ("spec_decode_acceptance_length", "Acceptance Length", false),
            (
                "spec_decode_token_weighted_acceptance_length",
                "Token-Weighted Acceptance Length",
                true,
            ),
            (
                "spec_decode_draft_acceptance_rate",
                "Draft Acceptance Rate",
                false,
            ),
            (
                "spec_decode_overall_draft_acceptance_rate",
                "Overall Draft Acceptance Rate",
                true,
            ),
            (
                "spec_decode_accepted_per_verified",
                "Accepted per Verified",
                false,
            ),
            ("spec_decode_steps", "Spec Decode Steps", false),
            (
                "spec_decode_accepted_draft_tokens",
                "Accepted Draft Tokens",
                false,
            ),
            ("spec_decode_draft_tokens", "Draft Tokens", false),
            ("total_spec_decode_steps", "Total Spec Decode Steps", true),
            (
                "total_accepted_draft_tokens",
                "Total Accepted Draft Tokens",
                true,
            ),
            ("total_draft_tokens", "Total Draft Tokens", true),
        ];
        for (tag, header, _is_scalar) in headers {
            assert_eq!(
                META.console_metrics
                    .get(tag)
                    .map(|meta| meta.header.as_str()),
                Some(header),
                "catalog header for {tag}"
            );
        }
        for (tag, order) in [
            ("spec_decode_acceptance_length", 5000),
            ("spec_decode_token_weighted_acceptance_length", 5010),
            ("spec_decode_draft_acceptance_rate", 5020),
            ("spec_decode_overall_draft_acceptance_rate", 5025),
            ("spec_decode_accepted_per_verified", 5030),
            ("spec_decode_steps", 5040),
        ] {
            let meta = export
                .console_txt
                .metrics
                .get(tag)
                .unwrap_or_else(|| panic!("missing default console metadata for {tag}"));
            assert_eq!(meta.group, "spec_decode", "group for {tag}");
            assert_eq!(meta.display_order, Some(order), "display order for {tag}");
        }
        for tag in [
            "spec_decode_accepted_draft_tokens",
            "spec_decode_draft_tokens",
            "total_spec_decode_steps",
            "total_accepted_draft_tokens",
            "total_draft_tokens",
        ] {
            let meta = export
                .console_txt
                .metrics
                .get(tag)
                .unwrap_or_else(|| panic!("missing default console metadata for {tag}"));
            assert_eq!(meta.group, "none", "group for {tag}");
        }
    }

    #[test]
    fn console_export_preserves_all_configured_model_names() {
        let model_names = vec!["Model-A".to_string(), "model-b".to_string()];
        let export = export_for_test(model_names.clone());

        assert_eq!(export.console_txt.model_names, model_names);
        let wire = serde_json::to_value(&export.console_txt).unwrap();
        assert_eq!(
            wire["model_names"],
            serde_json::json!(["Model-A", "model-b"])
        );
    }

    #[test]
    fn server_metrics_export_default_formats_enable_json_and_csv() {
        let sm = ServerMetricsExport {
            json: true,
            csv: true,
        };
        assert!(sm.json && sm.csv);
        let value = serde_json::to_value(&sm).unwrap();
        let keys: std::collections::BTreeSet<&str> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["csv", "json"].into_iter().collect());
    }

    #[test]
    fn server_metrics_export_csv_only_drops_input_config() {
        let sm = ServerMetricsExport {
            json: false,
            csv: true,
        };
        assert!(!sm.json && sm.csv);
        let value = serde_json::to_value(&sm).unwrap();
        assert_eq!(value, serde_json::json!({"json": false, "csv": true}));
    }

    /// Serializes tests that mutate `AIPERF_UI_CONSOLE_EXPORT_WIDTH`.
    static CONSOLE_EXPORT_WIDTH_ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn clear_console_export_width_env() {
        unsafe { std::env::remove_var(AIPERF_UI_CONSOLE_EXPORT_WIDTH_ENV) };
    }

    #[test]
    fn console_export_width_defaults_when_unset() {
        let _guard = CONSOLE_EXPORT_WIDTH_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear_console_export_width_env();
        assert_eq!(console_export_width(), DEFAULT_CONSOLE_EXPORT_WIDTH);
    }

    #[test]
    fn console_export_width_reads_a_valid_in_range_value() {
        let _guard = CONSOLE_EXPORT_WIDTH_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe { std::env::set_var(AIPERF_UI_CONSOLE_EXPORT_WIDTH_ENV, "200") };
        assert_eq!(console_export_width(), 200);
        clear_console_export_width_env();
    }

    #[test]
    fn console_export_width_defaults_on_out_of_range_or_unparseable_value() {
        let _guard = CONSOLE_EXPORT_WIDTH_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for value in ["0", "39", "10001", "999999", "garbage", ""] {
            unsafe { std::env::set_var(AIPERF_UI_CONSOLE_EXPORT_WIDTH_ENV, value) };
            assert_eq!(
                console_export_width(),
                DEFAULT_CONSOLE_EXPORT_WIDTH,
                "{value:?} must default rather than error"
            );
        }
        clear_console_export_width_env();
    }
}
