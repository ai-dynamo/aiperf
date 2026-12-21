// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DCGM Prometheus exposition decoding.
//!
//! The supported-field filtering, one-timestamp-per-scrape rule, `_total`
//! normalization, metadata extraction, finite-value filtering, and collector
//! scaling are implemented here.

use std::collections::BTreeMap;

use crate::gpu_telemetry::custom_metrics::CustomDcgmField;
use crate::gpu_telemetry::fields::dcgm_metric_spec;
use crate::gpu_telemetry::model::{
    GpuMetadata, GpuScrape, GpuTelemetryRecord, NVIDIA_GPU_TELEMETRY_PLATFORM,
};
use crate::gpu_telemetry::source::GpuTelemetryError;
use crate::server_metrics::prom_text::{parse_metric_and_labels, sample_value_split};

/// Extension seam for turning one metrics payload into normalized GPU records.
pub trait GpuTelemetryDecoder {
    /// Decodes `body` using one Clock timestamp and a credential-free endpoint.
    fn decode(
        &self,
        endpoint_url: &str,
        timestamp_ns: i64,
        body: &str,
    ) -> Result<GpuScrape, GpuTelemetryError>;
}

/// Decoder for the Prometheus text emitted by NVIDIA's DCGM exporter.
///
/// Beyond the built-in [`crate::gpu_telemetry::fields::DCGM_METRICS`]
/// catalog, the decoder honors an optional `source_field -> `
/// [`CustomDcgmField`] map loaded from a `--gpu-telemetry` metrics CSV so extra
/// exporter fields (e.g. `DCGM_FI_DEV_SM_CLOCK`) are extracted and named. Built-in
/// fields always take precedence, so a custom row can never shadow a default.
#[derive(Debug, Default)]
pub struct DcgmPrometheusDecoder {
    custom_fields: BTreeMap<String, CustomDcgmField>,
}

impl DcgmPrometheusDecoder {
    /// Builds a decoder with only the built-in DCGM field catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a decoder that also extracts the supplied custom DCGM fields.
    pub fn with_custom_fields(custom_fields: BTreeMap<String, CustomDcgmField>) -> Self {
        Self { custom_fields }
    }
}

#[derive(Debug, Default)]
struct PendingGpu {
    labels: BTreeMap<String, String>,
    metrics: BTreeMap<String, f64>,
}

impl GpuTelemetryDecoder for DcgmPrometheusDecoder {
    fn decode(
        &self,
        endpoint_url: &str,
        timestamp_ns: i64,
        body: &str,
    ) -> Result<GpuScrape, GpuTelemetryError> {
        let mut by_gpu = BTreeMap::<i32, PendingGpu>::new();
        for (offset, raw_line) in body.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some(sample) = parse_sample(line).map_err(|message| GpuTelemetryError::Parse {
                line: offset + 1,
                message,
            })?
            else {
                continue;
            };
            if !sample.value.is_finite() {
                continue;
            }
            let Some(gpu_index) = sample
                .labels
                .get("gpu")
                .and_then(|value| value.parse::<i32>().ok())
            else {
                continue;
            };
            let base_name = sample.name.strip_suffix("_total").unwrap_or(&sample.name);
            // Built-in fields win over custom CSV rows so a custom entry can
            // never shadow a default mapping.
            let (name, scale): (&str, f64) = if let Some(spec) = dcgm_metric_spec(base_name) {
                (spec.name, spec.scale)
            } else if let Some(custom) = self.custom_fields.get(base_name) {
                (custom.name.as_str(), custom.scale)
            } else {
                continue;
            };
            let gpu = by_gpu.entry(gpu_index).or_default();
            if gpu.labels.is_empty() {
                gpu.labels = sample.labels;
            }
            gpu.metrics.insert(name.to_string(), sample.value * scale);
        }

        let records = by_gpu
            .into_iter()
            .filter_map(|(gpu_index, pending)| {
                (!pending.metrics.is_empty()).then(|| {
                    let gpu_uuid = pending
                        .labels
                        .get("UUID")
                        .cloned()
                        .unwrap_or_else(|| format!("GPU-unknown-{gpu_index}"));
                    let gpu_model_name = pending
                        .labels
                        .get("modelName")
                        .cloned()
                        .unwrap_or_else(|| "Unknown GPU".to_string());
                    GpuTelemetryRecord {
                        timestamp_ns,
                        endpoint_url: endpoint_url.to_string(),
                        metadata: GpuMetadata {
                            gpu_index,
                            gpu_uuid,
                            gpu_model_name,
                            pci_bus_id: pending.labels.get("pci_bus_id").cloned(),
                            device: pending.labels.get("device").cloned(),
                            // dcgm-exporter emits lowercase `hostname` in current
                            // releases and capitalized `Hostname` in earlier ones
                            // (NVIDIA/dcgm-exporter#655). Match the
                            // oracle's truthiness fallback: only a non-empty
                            // lowercase label wins; the capitalized value is returned
                            // unchanged, including an empty string.
                            hostname: pending
                                .labels
                                .get("hostname")
                                .filter(|hostname| !hostname.is_empty())
                                .or_else(|| pending.labels.get("Hostname"))
                                .cloned(),
                            namespace: pending.labels.get("namespace").cloned(),
                            pod_name: pending.labels.get("pod").cloned(),
                            platform: NVIDIA_GPU_TELEMETRY_PLATFORM.to_string(),
                        },
                        metrics: pending.metrics,
                    }
                })
            })
            .collect();

        Ok(GpuScrape {
            timestamp_ns,
            endpoint_url: endpoint_url.to_string(),
            records,
        })
    }
}

struct ParsedSample {
    name: String,
    labels: BTreeMap<String, String>,
    value: f64,
}

fn parse_sample(line: &str) -> Result<Option<ParsedSample>, String> {
    let Some(split) = sample_value_split(line) else {
        return Err("sample has no value".to_string());
    };
    let metric = line[..split].trim();
    let value_text = line[split..]
        .split_whitespace()
        .next()
        .ok_or_else(|| "sample has no value".to_string())?;
    let value = value_text
        .parse::<f64>()
        .map_err(|error| format!("invalid sample value {value_text:?}: {error}"))?;
    let (name, labels) = parse_metric_and_labels(metric, |label| {
        if label.is_empty() {
            Err("label name is empty".to_string())
        } else {
            Ok(())
        }
    })?;
    if name.is_empty() {
        return Ok(None);
    }
    Ok(Some(ParsedSample {
        name,
        labels,
        value,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_scales_groups_and_strips_total() {
        let body = r#"
# HELP DCGM_FI_DEV_POWER_USAGE Power
DCGM_FI_DEV_POWER_USAGE{gpu="0",UUID="GPU-a",modelName="H100",Hostname="n1"} 250
DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION_total{gpu="0",UUID="GPU-a",modelName="H100"} 2000000000
DCGM_FI_DEV_FB_USED{gpu="0",UUID="GPU-a",modelName="H100"} 1024
DCGM_FI_PROF_SM_ACTIVE{gpu="0",UUID="GPU-a",modelName="H100"} 0.75
DCGM_FI_DEV_POWER_VIOLATION_total{gpu="0",UUID="GPU-a",modelName="H100"} 2000
DCGM_FI_DEV_POWER_USAGE{gpu="bad",UUID="ignored"} 1
DCGM_FI_DEV_GPU_UTIL{gpu="1",UUID="GPU-b",modelName="H200"} NaN
"#;
        let scrape = DcgmPrometheusDecoder::new()
            .decode("http://dcgm/metrics", 42, body)
            .unwrap();
        assert_eq!(scrape.records.len(), 1);
        let record = &scrape.records[0];
        assert_eq!(record.timestamp_ns, 42);
        assert_eq!(record.metadata.gpu_uuid, "GPU-a");
        assert_eq!(
            record.metadata.platform,
            crate::gpu_telemetry::model::NVIDIA_GPU_TELEMETRY_PLATFORM
        );
        assert_eq!(record.metrics["nvidia_power_usage"], 250.0);
        assert_eq!(record.metrics["nvidia_energy_consumption"], 2.0);
        assert_eq!(record.metrics["nvidia_memory_used"], 1.073_741_824);
        assert_eq!(record.metrics["nvidia_sm_utilization"], 75.0);
        assert_eq!(record.metrics["nvidia_power_violation"], 2.0);
        assert!(
            !record.metrics.contains_key("gpu_power_usage"),
            "legacy unprefixed names must never be emitted"
        );
    }

    // Cover current lowercase, legacy capitalized, neither, both present, and
    // empty-string truthiness.
    #[test]
    fn decoder_reads_hostname_label_in_current_and_legacy_case() {
        let decode_hostname = |extra_labels: &str| {
            let body = format!(
                "DCGM_FI_DEV_POWER_USAGE{{gpu=\"0\",UUID=\"GPU-a\",modelName=\"H100\"{extra_labels}}} 1"
            );
            DcgmPrometheusDecoder::new()
                .decode("http://dcgm/metrics", 1, &body)
                .unwrap()
                .records
                .remove(0)
                .metadata
                .hostname
        };
        assert_eq!(
            decode_hostname(",hostname=\"node-1\"").as_deref(),
            Some("node-1"),
            "lowercase hostname label"
        );
        assert_eq!(
            decode_hostname(",Hostname=\"legacy-1\"").as_deref(),
            Some("legacy-1"),
            "capitalized hostname label"
        );
        assert_eq!(
            decode_hostname(""),
            None,
            "a missing hostname label stays absent"
        );
        assert_eq!(
            decode_hostname(",Hostname=\"legacy-1\",hostname=\"node-1\"").as_deref(),
            Some("node-1"),
            "non-empty lowercase takes precedence when both labels are present"
        );
        assert_eq!(
            decode_hostname(",hostname=\"\",Hostname=\"legacy\"").as_deref(),
            Some("legacy"),
            "empty lowercase falls back to the legacy label"
        );
        assert_eq!(
            decode_hostname(",hostname=\"\""),
            None,
            "empty lowercase without a legacy label stays absent"
        );
        assert_eq!(
            decode_hostname(",Hostname=\"\"").as_deref(),
            Some(""),
            "an empty legacy label is returned unchanged"
        );
        assert_eq!(
            decode_hostname(",hostname=\"\",Hostname=\"\"").as_deref(),
            Some(""),
            "empty lowercase falls back to an empty legacy label"
        );
    }

    #[test]
    fn decoder_handles_escaped_labels_and_rejects_malformed_samples() {
        let body = r#"DCGM_FI_DEV_POWER_USAGE{gpu="0",UUID="GPU-\"a",modelName="H100\\SXM"} 1"#;
        let scrape = DcgmPrometheusDecoder::new()
            .decode("http://dcgm/metrics", 1, body)
            .unwrap();
        assert_eq!(scrape.records[0].metadata.gpu_uuid, "GPU-\"a");
        assert_eq!(scrape.records[0].metadata.gpu_model_name, "H100\\SXM");

        let error = DcgmPrometheusDecoder::new()
            .decode(
                "http://dcgm/metrics",
                1,
                "DCGM_FI_DEV_POWER_USAGE{gpu=\"0\" 1",
            )
            .unwrap_err();
        assert!(matches!(error, GpuTelemetryError::Parse { line: 1, .. }));
    }
}
