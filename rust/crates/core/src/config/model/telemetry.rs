// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed telemetry policies authored in the canonical benchmark configuration.

use serde::{Deserialize, Serialize};

/// Default DCGM endpoints probed ahead of any authored `--gpu-telemetry` URLs.
///
/// Bare `host:port` form: the lowering prepends `http://` and appends
/// `/metrics` (the workloads execution-input lowering). The oracle stores the
/// full URLs (`Environment.GPU.DEFAULT_DCGM_ENDPOINTS` =
/// `["http://localhost:9400/metrics", "http://localhost:9401/metrics"]`); the
/// bare form keeps both the lowering and the redacted-form classifier free of
/// scheme/path handling.
pub const DEFAULT_DCGM_ENDPOINTS: [&str; 2] = ["localhost:9400", "localhost:9401"];

/// K8s pod-discovery policy for server metrics (`cfg.server_metrics.discovery`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerMetricsDiscovery {
    /// Discovery mode (`auto` by default).
    pub mode: String,
    /// K8s namespace filter.
    #[serde(deserialize_with = "Option::deserialize")]
    pub namespace: Option<String>,
    /// K8s label selector.
    #[serde(deserialize_with = "Option::deserialize")]
    pub label_selector: Option<String>,
}

impl Default for ServerMetricsDiscovery {
    fn default() -> Self {
        Self {
            mode: "auto".to_string(),
            namespace: None,
            label_selector: None,
        }
    }
}

/// The raw `cfg.server_metrics` policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerMetricsConfig {
    /// Whether server-metrics scraping is enabled (default true).
    pub enabled: bool,
    /// Output formats.
    pub formats: Vec<String>,
    /// Explicit scrape URLs.
    pub urls: Vec<String>,
    /// Pod-discovery policy.
    pub discovery: ServerMetricsDiscovery,
}

impl Default for ServerMetricsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            formats: vec!["json".to_string(), "csv".to_string()],
            urls: Vec::new(),
            discovery: ServerMetricsDiscovery::default(),
        }
    }
}

/// The raw `cfg.gpu_telemetry` policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuTelemetryConfig {
    /// Whether GPU telemetry is enabled (default true).
    pub enabled: bool,
    /// Collector backend id.
    pub collector: String,
    /// Reporting mode: `summary`, or `realtime_dashboard` to also publish live
    /// GPU telemetry events from the start of collection.
    pub mode: String,
    /// Custom-metrics CSV path.
    #[serde(deserialize_with = "Option::deserialize")]
    pub metrics_file: Option<String>,
    /// Explicit DCGM URLs.
    pub urls: Vec<String>,
}

impl Default for GpuTelemetryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            collector: "dcgm".to_string(),
            mode: "summary".to_string(),
            metrics_file: None,
            urls: Vec::new(),
        }
    }
}

/// The raw `cfg.network_latency` policy (disabled by default).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkLatencyConfig {
    /// Whether RTT calibration runs.
    pub enabled: bool,
    /// Fixed mean RTT override, milliseconds.
    #[serde(deserialize_with = "Option::deserialize")]
    pub mean_ms: Option<f64>,
    /// Probe ping interval, seconds.
    pub ping_interval: f64,
}

impl Default for NetworkLatencyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mean_ms: None,
            ping_interval: 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::DeserializeOwned;

    fn requires_null<T: Serialize + DeserializeOwned>(value: T, field: &str) {
        let mut value = serde_json::to_value(value).unwrap();
        assert!(value[field].is_null());
        assert!(serde_json::from_value::<T>(value.clone()).is_ok());
        value.as_object_mut().unwrap().remove(field);
        let error = serde_json::from_value::<T>(value)
            .err()
            .expect("missing nullable field");
        assert!(error.to_string().contains(field), "{error}");
    }

    #[test]
    fn wire_telemetry_requires_explicit_nulls() {
        requires_null(ServerMetricsDiscovery::default(), "namespace");
        requires_null(ServerMetricsDiscovery::default(), "label_selector");
        requires_null(GpuTelemetryConfig::default(), "metrics_file");
        requires_null(NetworkLatencyConfig::default(), "mean_ms");
    }

    #[test]
    fn network_latency_wire_rejects_authoring_case_twins() {
        for (wire, alias) in [("mean_ms", "meanMs"), ("ping_interval", "pingInterval")] {
            let mut value = serde_json::to_value(NetworkLatencyConfig::default()).unwrap();
            let field = value.as_object_mut().unwrap().remove(wire).unwrap();
            value[alias] = field;
            let error = serde_json::from_value::<NetworkLatencyConfig>(value).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("unknown field `{alias}`")),
                "{error}"
            );
        }
    }
}
