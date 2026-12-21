// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed Config-v2 `plot:` envelope decode, validation, and auto-plot
//! materialization.
//!
//! The native CLI never renders plots; the post-run delegation to
//! `python -m aiperf.plot` does. This module owns strict envelope validation
//! at the config layer, then writes a reproducibility receipt to
//! `<artifact_dir>/.aiperf-plot-config.yaml` before the delegation. The Python
//! loader's artifact-directory scan (priority 1.5) picks it up. Preset bodies
//! stay open JSON maps: their per-type schemas are Python-side and fail there
//! when wrong.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The `.aiperf-plot-config.yaml` receipt name the Python auto-plot scan
/// detects in each artifact directory.
pub const MATERIALIZED_PLOT_CONFIG_NAME: &str = ".aiperf-plot-config.yaml";

/// The oracle's `PlotEnvelopeConfig`: `visualization` is required, so an
/// empty `plot: {}` section fails closed, and every level down to
/// downsampling denies unknown fields except `experiment_classification`,
/// which the oracle declares `extra="allow"`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigPlotEnvelope {
    visualization: ConfigPlotVisualization,
    #[serde(default)]
    settings: ConfigPlotSettings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    experiment_classification: Option<ConfigExperimentClassification>,
}

impl ConfigPlotEnvelope {
    /// Decode the envelope from the lossless authoring tree (the plot
    /// envelope is a records-free domain; the tree deserializer reports with
    /// `serde_json`'s own error vocabulary).
    pub fn from_tree(
        value: &crate::resolve::options::config::yaml_value::ConfigYamlValue,
    ) -> Result<Self> {
        let envelope: Self = crate::resolve::options::config::yaml_value::decode_tree(value)
            .map_err(anyhow::Error::new)?;
        envelope.validate()?;
        Ok(envelope)
    }

    pub fn validate(&self) -> Result<()> {
        let window = self
            .settings
            .server_metrics_downsampling
            .window_size_seconds;
        ensure!(
            window.is_finite() && window > 0.0,
            "plot settings.server_metrics_downsampling.window_size_seconds must be finite and greater than 0"
        );
        // The oracle's `defaults_exist` validator: every named default must
        // resolve to a defined preset, errors joined across both scopes.
        let mut errors = Vec::new();
        for name in &self.visualization.multi_run_defaults {
            if !self.visualization.multi_run_plots.contains_key(name) {
                errors.push(format!(
                    "plot '{name}' listed in multi_run_defaults but not defined in multi_run_plots. Defined: {:?}",
                    self.visualization.multi_run_plots.keys().collect::<Vec<_>>()
                ));
            }
        }
        for name in &self.visualization.single_run_defaults {
            if !self.visualization.single_run_plots.contains_key(name) {
                errors.push(format!(
                    "plot '{name}' listed in single_run_defaults but not defined in single_run_plots. Defined: {:?}",
                    self.visualization.single_run_plots.keys().collect::<Vec<_>>()
                ));
            }
        }
        ensure!(errors.is_empty(), "{}", errors.join("; "));
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ConfigPlotVisualization {
    #[serde(default)]
    multi_run_defaults: Vec<String>,
    #[serde(default)]
    single_run_defaults: Vec<String>,
    #[serde(default)]
    multi_run_plots: BTreeMap<String, BTreeMap<String, Value>>,
    #[serde(default)]
    single_run_plots: BTreeMap<String, BTreeMap<String, Value>>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ConfigPlotSettings {
    #[serde(default)]
    server_metrics_downsampling: ConfigServerMetricsDownsampling,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ConfigServerMetricsDownsampling {
    #[serde(default = "default_downsampling_enabled")]
    enabled: bool,
    #[serde(default = "default_window_size_seconds")]
    window_size_seconds: f64,
    #[serde(default)]
    aggregation_method: ConfigDownsamplingAggregation,
}

impl Default for ConfigServerMetricsDownsampling {
    fn default() -> Self {
        Self {
            enabled: default_downsampling_enabled(),
            window_size_seconds: default_window_size_seconds(),
            aggregation_method: ConfigDownsamplingAggregation::default(),
        }
    }
}

fn default_downsampling_enabled() -> bool {
    true
}

fn default_window_size_seconds() -> f64 {
    5.0
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ConfigDownsamplingAggregation {
    #[default]
    Mean,
    Max,
    Min,
    Median,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ConfigExperimentClassification {
    #[serde(default)]
    baselines: Vec<String>,
    #[serde(default)]
    treatments: Vec<String>,
    #[serde(default)]
    default: ExperimentClassDefault,
    #[serde(
        default = "default_group_extraction_pattern",
        skip_serializing_if = "Option::is_none"
    )]
    group_extraction_pattern: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    group_display_names: Option<BTreeMap<String, String>>,
    /// The oracle declares this section `extra="allow"`; unmodeled fields
    /// ride through to the materialized receipt verbatim.
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

fn default_group_extraction_pattern() -> Option<String> {
    Some(r"^(baseline|treatment_\d+)".to_owned())
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ExperimentClassDefault {
    Baseline,
    #[default]
    Treatment,
}

/// Resolve and load a Form A (`plot: <path>`) envelope reference, mirroring
/// the oracle's loader: `~` and `~/...` expand against HOME
/// (`~user` is left alone), relative paths resolve against the authoring
/// config's directory, and the file must contain a top-level mapping. The
/// referenced file is literal YAML; the oracle renders templates only in the
/// authoring document, not in the file it points at.
pub fn load_plot_envelope_from_path(
    raw: &str,
    source_dir: Option<&Path>,
) -> Result<ConfigPlotEnvelope> {
    let expanded = aiperf_core::fsio::path::expand_home_tilde(raw);
    let candidate = if expanded.is_absolute() {
        expanded
    } else {
        let Some(source_dir) = source_dir else {
            bail!(
                "plot path {raw:?} is relative but config has no source file; use an absolute path or inline the plot section"
            );
        };
        source_dir.join(expanded)
    };
    if !candidate.exists() {
        let resolved = source_dir
            .map(|dir| format!("; resolved relative to {}", dir.display()))
            .unwrap_or_default();
        bail!(
            "plot path not found: {} (from envelope plot: {raw:?}{resolved})",
            candidate.display()
        );
    }
    let text = crate::resolve::options::config::values::read_bounded_regular_file(
        &candidate,
        "Config-v2 plot",
    )?;
    let value = crate::resolve::config::analysis::parse_config_v2_tree(&text)
        .with_context(|| format!("failed to parse plot YAML at {}", candidate.display()))?;
    ensure!(
        value.is_object(),
        "plot YAML at {} must contain a mapping at the top level, got {}",
        candidate.display(),
        yaml_tree_kind(&value),
    );
    ConfigPlotEnvelope::from_tree(&value)
}

/// The value kind of an authoring-tree node, for the envelope's type errors.
pub fn yaml_tree_kind(
    value: &crate::resolve::options::config::yaml_value::ConfigYamlValue,
) -> &'static str {
    match value {
        crate::resolve::options::config::yaml_value::ConfigYamlValue::Json(inner) => {
            yaml_kind(inner)
        }
        crate::resolve::options::config::yaml_value::ConfigYamlValue::Sequence(_) => "array",
        crate::resolve::options::config::yaml_value::ConfigYamlValue::Mapping(_) => "object",
        crate::resolve::options::config::yaml_value::ConfigYamlValue::WideInteger(_) => "number",
    }
}

/// The value kind used by the envelope's type errors (oracle wording:
/// "plot: must be null, a path string, or an inline mapping; got ...").
pub fn yaml_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Write the resolved envelope as the auto-plot reproducibility receipt the
/// Python delegation auto-detects, preserving the accepted wire format:
/// `None` fields drop out via `skip_serializing_if`, preset bodies pass
/// through verbatim, and classification extras ride along.
pub fn materialize_plot_envelope(
    envelope: &ConfigPlotEnvelope,
    artifact_root: &Path,
) -> Result<PathBuf> {
    let yaml =
        serde_yaml::to_string(envelope).context("serialize resolved Config-v2 plot envelope")?;
    std::fs::create_dir_all(artifact_root).with_context(|| {
        format!(
            "create artifact directory {} for the plot envelope receipt",
            artifact_root.display()
        )
    })?;
    let destination = artifact_root.join(MATERIALIZED_PLOT_CONFIG_NAME);
    std::fs::write(&destination, yaml).with_context(|| {
        format!(
            "write resolved plot envelope receipt {}",
            destination.display()
        )
    })?;
    Ok(destination)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inline_envelope() -> Value {
        serde_json::json!({
            "visualization": {
                "multi_run_defaults": ["latency_vs_concurrency"],
                "multi_run_plots": {
                    "latency_vs_concurrency": {"type": "pareto", "title": "Latency vs concurrency"},
                },
            },
        })
    }

    #[test]
    fn materialized_receipt_round_trips_and_strips_unset_fields() {
        let envelope = ConfigPlotEnvelope::from_tree(
            &crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                inline_envelope(),
            ),
        )
        .expect("decode inline envelope");
        let directory = tempfile::tempdir().expect("artifact directory");
        let destination =
            materialize_plot_envelope(&envelope, directory.path()).expect("materialize receipt");
        assert_eq!(
            destination.file_name().and_then(|name| name.to_str()),
            Some(MATERIALIZED_PLOT_CONFIG_NAME)
        );
        let yaml = std::fs::read_to_string(&destination).expect("read receipt");
        // The unauthored classification section drops out (exclude_none
        // parity); the settings defaults materialize explicitly.
        assert!(!yaml.contains("experiment_classification"), "{yaml}");
        assert!(yaml.contains("server_metrics_downsampling:"), "{yaml}");
        assert!(yaml.contains("window_size_seconds: 5"), "{yaml}");
        assert!(yaml.contains("latency_vs_concurrency:"), "{yaml}");
        // The receipt itself must decode as a valid envelope again.
        let reparsed: Value = serde_yaml::from_str(&yaml).expect("receipt is valid YAML");
        ConfigPlotEnvelope::from_tree(
            &crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                reparsed,
            ),
        )
        .expect("receipt round-trips");
    }

    #[test]
    fn materialized_receipt_keeps_classification_extras() {
        let mut value = inline_envelope();
        value["experiment_classification"] = serde_json::json!({
            "baselines": ["baseline_a"],
            "custom_knob": 3,
        });
        let envelope = ConfigPlotEnvelope::from_tree(
            &crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(value),
        )
        .expect("decode with classification");
        let directory = tempfile::tempdir().expect("artifact directory");
        let destination =
            materialize_plot_envelope(&envelope, directory.path()).expect("materialize receipt");
        let yaml = std::fs::read_to_string(&destination).expect("read receipt");
        // extra="allow" fields and the pattern default both ride through.
        assert!(yaml.contains("custom_knob: 3"), "{yaml}");
        assert!(yaml.contains("group_extraction_pattern:"), "{yaml}");
    }

    #[test]
    fn form_a_loader_resolves_and_rejects_oracle_parity_cases() {
        let directory = tempfile::tempdir().expect("config directory");
        let plots = directory.path().join("plots.yaml");
        std::fs::write(
            &plots,
            "visualization:\n  multi_run_plots:\n    latency_vs_concurrency: {type: pareto}\n",
        )
        .expect("write plot envelope file");
        load_plot_envelope_from_path("plots.yaml", Some(directory.path()))
            .expect("relative path resolves against the source directory");
        load_plot_envelope_from_path(plots.to_str().expect("utf-8 path"), None)
            .expect("absolute path needs no source directory");

        let error = load_plot_envelope_from_path("plots.yaml", None)
            .expect_err("relative path without a source directory must fail");
        assert!(
            format!("{error:#}").contains("is relative but config has no source file"),
            "{error:#}"
        );
        let error = load_plot_envelope_from_path("missing.yaml", Some(directory.path()))
            .expect_err("a missing plot file must fail");
        assert!(
            format!("{error:#}").contains("plot path not found"),
            "{error:#}"
        );
        std::fs::write(&plots, "- not\n- a\n- mapping\n").expect("rewrite plot file");
        let error = load_plot_envelope_from_path("plots.yaml", Some(directory.path()))
            .expect_err("a non-mapping plot file must fail");
        assert!(
            format!("{error:#}").contains("must contain a mapping at the top level"),
            "{error:#}"
        );
    }
}
