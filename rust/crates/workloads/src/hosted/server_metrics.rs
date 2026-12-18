// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lossless hosted scrape conversion and simulated report projection.

use std::collections::BTreeMap;

use aiperf_core::model::metrics::{
    HistogramValue, MetricFamily, MetricSample, PrometheusMetricType, ServerMetricsRecord,
};

use crate::hosted::{EmbedError, MetricFamilyValue, MetricKindValue, MetricValue, SimInstant};

pub mod accumulation;

pub use accumulation::{HostedServerMetrics, MetricsPhaseSidecar};

pub(crate) const ENDPOINT: &str = "simulated://engine/metrics";

fn invalid(reason: &'static str) -> EmbedError {
    // Do not echo backend-controlled metric names, labels, or payloads.
    EmbedError::Lowering(anyhow::anyhow!("hosted server metrics: {reason}").into())
}

fn exact_count(count: u64) -> Result<f64, EmbedError> {
    let value = count as f64;
    // A u64 round-trip saturates at MAX and would accept MAX rounded to 2^64.
    if value as u128 != u128::from(count) {
        return Err(invalid(
            "histogram count cannot be represented exactly by the live model",
        ));
    }
    Ok(value)
}

fn finite(value: f64) -> Result<f64, EmbedError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid("non-finite scalar or histogram sum"))
    }
}

/// Convert one public hosted observation into the core accumulation record.
pub(crate) fn record(
    at: SimInstant,
    families: &[MetricFamilyValue],
) -> Result<ServerMetricsRecord, EmbedError> {
    let mut metrics = BTreeMap::new();
    for family in families {
        let metric_type = match family.kind {
            MetricKindValue::Counter => PrometheusMetricType::Counter,
            MetricKindValue::Gauge => PrometheusMetricType::Gauge,
            MetricKindValue::Histogram => PrometheusMetricType::Histogram,
        };
        let mut samples = Vec::with_capacity(family.samples.len());
        for sample in &family.samples {
            samples.push(match (&sample.value, family.kind) {
                (MetricValue::Scalar(value), MetricKindValue::Counter | MetricKindValue::Gauge) => {
                    MetricSample::Scalar {
                        labels: sample.labels.clone(),
                        value: finite(*value)?,
                    }
                }
                (
                    MetricValue::Histogram {
                        buckets,
                        sum,
                        count,
                    },
                    MetricKindValue::Histogram,
                ) => {
                    let mut converted = BTreeMap::new();
                    for (bound, count) in buckets {
                        let key = if *bound == f64::INFINITY {
                            "+Inf".to_owned()
                        } else if *bound == f64::NEG_INFINITY {
                            "-Inf".to_owned()
                        } else if bound.is_finite() {
                            // Rust's shortest-round-trip spelling retains the exact f64
                            // bound. No sorting by numeric value or re-bucketing occurs.
                            bound.to_string()
                        } else {
                            return Err(invalid("NaN histogram bucket bound"));
                        };
                        if converted.insert(key, exact_count(*count)?).is_some() {
                            return Err(invalid("duplicate histogram bucket bound"));
                        }
                    }
                    MetricSample::Histogram {
                        labels: sample.labels.clone(),
                        value: HistogramValue {
                            buckets: converted,
                            sum: Some(finite(*sum)?),
                            count: Some(exact_count(*count)?),
                        },
                    }
                }
                _ => return Err(invalid("family kind and sample shape disagree")),
            });
        }
        // Match the live parser's normalize_declared_name rule: only counters
        // lose one terminal `_total`. The accumulator's backend atlas depends
        // on those canonical keys. Samples and their values remain untouched.
        let name = if metric_type == PrometheusMetricType::Counter {
            family.name.strip_suffix("_total").unwrap_or(&family.name)
        } else {
            &family.name
        };
        if metrics
            .insert(
                name.to_owned(),
                MetricFamily {
                    metric_type,
                    description: String::new(),
                    samples,
                },
            )
            .is_some()
        {
            return Err(invalid("duplicate metric family name"));
        }
    }
    Ok(ServerMetricsRecord {
        endpoint_url: ENDPOINT.to_owned(),
        timestamp_ns: at.as_nanos(),
        endpoint_latency_ns: None,
        request_sent_ns: None,
        first_byte_ns: None,
        is_duplicate: false,
        benchmark_phase: None,
        phase_index: None,
        profiling_index: None,
        phase_name: None,
        phase_kind: None,
        metrics,
    })
}

pub fn render_text(report: &serde_json::Value) -> String {
    if let Some(error) = report["error"].as_str() {
        return format!("\nServer metrics (SIMULATED)\nReport unavailable: {error}\n");
    }
    let mut text = format!(
        "\nServer metrics (SIMULATED)\n{} engine-reported scrapes; client request counts remain ledger-derived.\nServer-versus-client comparison unavailable: no explicit backend counter-to-ledger scope mapping.\n",
        report["records"].as_array().map_or(0, Vec::len),
    );
    if let Some(phases) = report["phases"].as_array() {
        for phase in phases {
            text.push_str(&format!(
                "Phase {}: {}..{} ns\n",
                text_value(&phase["name"]),
                phase["start_ns"],
                phase["end_ns"]
            ));
            if let Some(limitations) = phase["limitations"].as_array() {
                for limitation in limitations {
                    text.push_str(&format!("  Limitation: {}\n", text_value(limitation)));
                }
            }
        }
    }
    if let Some(limitations) = report["limitations"].as_array() {
        for limitation in limitations {
            text.push_str(&format!("Limitation: {}\n", text_value(limitation)));
        }
    }
    text
}

pub fn text_value(value: &serde_json::Value) -> std::borrow::Cow<'_, str> {
    match value.as_str() {
        Some(text) if text.chars().any(char::is_control) => {
            // Removing JSON quotes must not turn escaped controls into forged
            // report lines. Printable strings still borrow their original bytes.
            let mut escaped = String::with_capacity(text.len());
            for character in text.chars() {
                if character.is_control() {
                    escaped.extend(character.escape_default());
                } else {
                    escaped.push(character);
                }
            }
            std::borrow::Cow::Owned(escaped)
        }
        Some(text) => std::borrow::Cow::Borrowed(text),
        None => std::borrow::Cow::Owned(value.to_string()),
    }
}

#[cfg(test)]
mod conversion_tests {
    use super::*;
    use crate::hosted::MetricSampleValue;

    fn family(name: &str, kind: MetricKindValue, value: MetricValue) -> MetricFamilyValue {
        MetricFamilyValue {
            name: name.to_owned(),
            kind,
            samples: vec![MetricSampleValue {
                labels: BTreeMap::from([("worker".to_owned(), "0".to_owned())]),
                value,
            }],
        }
    }

    #[test]
    fn hosted_values_become_normalized_core_records() {
        let record = record(
            SimInstant::from_nanos(42),
            &[
                family(
                    "requests_total",
                    MetricKindValue::Counter,
                    MetricValue::Scalar(7.0),
                ),
                family(
                    "latency",
                    MetricKindValue::Histogram,
                    MetricValue::Histogram {
                        buckets: vec![(1.5, 2), (f64::INFINITY, 3)],
                        sum: 4.5,
                        count: 3,
                    },
                ),
            ],
        )
        .unwrap();

        assert_eq!(record.endpoint_url, ENDPOINT);
        assert_eq!(record.timestamp_ns, 42);
        assert_eq!(
            record.metrics["requests"].metric_type,
            PrometheusMetricType::Counter
        );
        let MetricSample::Histogram { value, .. } = &record.metrics["latency"].samples[0] else {
            panic!("histogram sample changed shape");
        };
        assert_eq!(
            value.buckets,
            BTreeMap::from([("+Inf".to_owned(), 3.0), ("1.5".to_owned(), 2.0)])
        );
        assert_eq!(value.sum, Some(4.5));
        assert_eq!(value.count, Some(3.0));
    }

    #[test]
    fn hosted_conversion_refuses_ambiguous_or_unrepresentable_values() {
        assert!(exact_count(1_u64 << 53).is_ok());
        assert!(exact_count(u64::MAX).is_err());
        assert!(finite(f64::NAN).is_err());
        assert!(
            record(
                SimInstant::from_nanos(0),
                &[family(
                    "counter",
                    MetricKindValue::Counter,
                    MetricValue::Histogram {
                        buckets: Vec::new(),
                        sum: 0.0,
                        count: 0,
                    },
                )],
            )
            .is_err()
        );
        assert!(
            record(
                SimInstant::from_nanos(0),
                &[
                    family(
                        "requests_total",
                        MetricKindValue::Counter,
                        MetricValue::Scalar(1.0),
                    ),
                    family(
                        "requests",
                        MetricKindValue::Counter,
                        MetricValue::Scalar(2.0),
                    ),
                ],
            )
            .is_err()
        );
    }
}
