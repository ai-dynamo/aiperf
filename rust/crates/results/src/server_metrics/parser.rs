// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Classic Prometheus and strict OpenMetrics text parsing.
//!
//! Family routing, metadata/summary skips, label de-duplication, sample-level
//! `_created` filtering, and histogram assembly are implemented here. A
//! non-finite value anywhere in a histogram's bucket/sum/count set (for a
//! given label combination) taints and discards the *entire* histogram
//! sample for that label set, matching Python's
//! `_process_histogram_family` semantics: a partial sample stored first would
//! lock a truncated bucket schema downstream, which then ignores the missing
//! bucket on every later valid scrape.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

const MAX_WARNED_METRICS: usize = 256;
const MAX_WARNED_METRIC_NAME_BYTES: usize = 128;

type ParsedFamilies = BTreeMap<String, MetricFamily>;
type NonFiniteDrops = BTreeMap<String, usize>;

use crate::server_metrics::prom_text::{parse_metric_and_labels, sample_value_split};
use aiperf_core::model::metrics::server_metrics::{
    HistogramValue, MetricFamily, MetricSample, PrometheusMetricType,
};

/// Malformed exposition input with a one-based line location.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{}", render_parse_error(*line, message))]
pub struct MetricsParseError {
    /// One-based line number, or zero for a body-level OpenMetrics error.
    pub line: usize,
    /// Human-readable parser detail.
    pub message: String,
}

fn render_parse_error(line: usize, message: &str) -> String {
    if line == 0 {
        message.to_string()
    } else {
        format!("line {line}: {message}")
    }
}

/// Object-safe parser seam for exposition dialects.
pub trait MetricsTextParser {
    /// Parses classic Prometheus text exposition.
    fn parse_classic(
        &self,
        body: &str,
    ) -> Result<BTreeMap<String, MetricFamily>, MetricsParseError>;

    /// Parses strict OpenMetrics text exposition.
    fn parse_openmetrics(
        &self,
        body: &str,
    ) -> Result<BTreeMap<String, MetricFamily>, MetricsParseError>;
}

/// Small parser tailored to AIPerf's server-metrics semantics.
#[derive(Debug, Default)]
pub struct PrometheusTextParser {
    warned_non_finite: RefCell<NonFiniteWarnings>,
    source_origin: Option<String>,
    source_id: u64,
}

#[derive(Debug, Default)]
struct NonFiniteWarnings {
    names: BTreeSet<String>,
    overflow_warned: bool,
}

impl PrometheusTextParser {
    pub(crate) fn with_source_identity(source_origin: String, source_id: u64) -> Self {
        Self {
            warned_non_finite: RefCell::default(),
            source_origin: Some(source_origin),
            source_id,
        }
    }

    fn parse(
        &self,
        body: &str,
        strict_openmetrics: bool,
    ) -> Result<BTreeMap<String, MetricFamily>, MetricsParseError> {
        let (families, dropped) = parse_body(body, strict_openmetrics)?;
        let mut warned = self.warned_non_finite.borrow_mut();
        for (name, count) in dropped {
            if warned.names.contains(&name) {
                continue;
            }
            if name.len() > MAX_WARNED_METRIC_NAME_BYTES || warned.names.len() >= MAX_WARNED_METRICS
            {
                if !warned.overflow_warned {
                    tracing::warn!(
                        source = %self.source_origin.as_deref().unwrap_or("<unknown-source>"),
                        source_id = self.source_id,
                        max_names = MAX_WARNED_METRICS,
                        max_name_bytes = MAX_WARNED_METRIC_NAME_BYTES,
                        "additional non-finite server metric names omitted from warnings"
                    );
                    warned.overflow_warned = true;
                }
                continue;
            }
            warned.names.insert(name.clone());
            tracing::warn!(
                source = %self.source_origin.as_deref().unwrap_or("<unknown-source>"),
                source_id = self.source_id,
                metric = %name,
                dropped_count = count,
                count_scope = "this_scrape",
                further_occurrences_suppressed = true,
                "dropping non-finite server metric samples; count is for this scrape, affected data will be missing from server_metrics_export, and further occurrences for this metric on this source will not be logged"
            );
        }
        Ok(families)
    }
}

impl MetricsTextParser for PrometheusTextParser {
    fn parse_classic(
        &self,
        body: &str,
    ) -> Result<BTreeMap<String, MetricFamily>, MetricsParseError> {
        self.parse(body, false)
    }

    fn parse_openmetrics(
        &self,
        body: &str,
    ) -> Result<BTreeMap<String, MetricFamily>, MetricsParseError> {
        self.parse(body, true)
    }
}

#[derive(Debug, Clone)]
struct Metadata {
    family_name: String,
    metric_type: PrometheusMetricType,
    description: String,
}

#[derive(Debug, Default)]
struct HistogramBuilder {
    labels: BTreeMap<String, String>,
    buckets: BTreeMap<String, f64>,
    sum: Option<f64>,
    count: Option<f64>,
}

type LabelKey = Vec<(String, String)>;
type ScalarSamples = BTreeMap<LabelKey, (BTreeMap<String, String>, f64)>;
type HistogramSamples = BTreeMap<LabelKey, HistogramBuilder>;

#[derive(Debug)]
enum FamilyBuilderData {
    Scalar(ScalarSamples),
    Histogram {
        samples: HistogramSamples,
        /// Label sets that have seen at least one non-finite bucket/sum/count
        /// value this scrape; the whole histogram for that label set is
        /// excluded from the parse result, never just the offending field.
        tainted: BTreeSet<LabelKey>,
    },
}

#[derive(Debug)]
struct FamilyBuilder {
    metric_type: PrometheusMetricType,
    description: String,
    data: FamilyBuilderData,
}

impl FamilyBuilder {
    fn new(metric_type: PrometheusMetricType, description: String) -> Self {
        let data = if metric_type == PrometheusMetricType::Histogram {
            FamilyBuilderData::Histogram {
                samples: BTreeMap::new(),
                tainted: BTreeSet::new(),
            }
        } else {
            FamilyBuilderData::Scalar(BTreeMap::new())
        };
        Self {
            metric_type,
            description,
            data,
        }
    }

    fn finish(self) -> Option<MetricFamily> {
        let samples = match self.data {
            FamilyBuilderData::Scalar(samples) => samples
                .into_values()
                .map(|(labels, value)| MetricSample::Scalar { labels, value })
                .collect::<Vec<_>>(),
            FamilyBuilderData::Histogram { samples, tainted } => samples
                .into_iter()
                .filter(|(key, sample)| {
                    !tainted.contains(key)
                        && (!sample.buckets.is_empty()
                            || sample.sum.is_some()
                            || sample.count.is_some())
                })
                .map(|(_, sample)| MetricSample::Histogram {
                    labels: sample.labels,
                    value: HistogramValue {
                        buckets: sample.buckets,
                        sum: sample.sum,
                        count: sample.count,
                    },
                })
                .collect::<Vec<_>>(),
        };
        (!samples.is_empty()).then_some(MetricFamily {
            metric_type: self.metric_type,
            description: self.description,
            samples,
        })
    }
}

fn parse_body(
    body: &str,
    strict_openmetrics: bool,
) -> Result<(ParsedFamilies, NonFiniteDrops), MetricsParseError> {
    if strict_openmetrics {
        let last = body.lines().rev().find(|line| !line.trim().is_empty());
        if last.map(str::trim) != Some("# EOF") {
            return Err(MetricsParseError {
                line: 0,
                message: "OpenMetrics body must terminate with '# EOF'".to_string(),
            });
        }
    }

    let mut declared_types = BTreeMap::<String, PrometheusMetricType>::new();
    let mut descriptions = BTreeMap::<String, String>::new();
    for (offset, raw_line) in body.lines().enumerate() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let mut fields = rest.split_whitespace();
            let name = fields
                .next()
                .ok_or_else(|| parse_error(offset, "TYPE has no name"))?;
            let kind = fields
                .next()
                .ok_or_else(|| parse_error(offset, "TYPE has no metric type"))?;
            let metric_type = parse_metric_type(kind)
                .ok_or_else(|| parse_error(offset, format!("unsupported TYPE {kind:?}")))?;
            declared_types.insert(name.to_string(), metric_type);
        } else if let Some(rest) = line.strip_prefix("# HELP ") {
            let split = rest
                .find(char::is_whitespace)
                .ok_or_else(|| parse_error(offset, "HELP has no description"))?;
            descriptions.insert(
                rest[..split].to_string(),
                unescape_help(rest[split..].trim_start()),
            );
        }
    }

    let metadata = build_metadata(&declared_types, &descriptions);
    let mut builders = BTreeMap::<(String, PrometheusMetricType), FamilyBuilder>::new();
    let mut dropped = BTreeMap::<String, usize>::new();
    for (offset, raw_line) in body.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parsed = parse_sample(line).map_err(|message| parse_error(offset, message))?;
        if parsed.name.ends_with("_created") {
            continue;
        }
        let (family_name, metric_type, description) = resolve_family(&parsed.name, &metadata);
        if should_skip_family(&family_name) || metric_type == PrometheusMetricType::Summary {
            continue;
        }
        let builder = builders
            .entry((family_name.clone(), metric_type))
            .or_insert_with(|| FamilyBuilder::new(metric_type, description));

        match &mut builder.data {
            FamilyBuilderData::Scalar(samples) => {
                // Scalar families drop only the offending sample: there is no
                // multi-field schema to partially populate here.
                if !parsed.value.is_finite() {
                    *dropped.entry(family_name.clone()).or_default() += 1;
                    continue;
                }
                let key = parsed
                    .labels
                    .iter()
                    .map(|(name, value)| (name.clone(), value.clone()))
                    .collect();
                samples.insert(key, (parsed.labels, parsed.value));
            }
            FamilyBuilderData::Histogram { samples, tainted } => {
                let mut labels = parsed.labels;
                let le = labels.remove("le");
                let key: LabelKey = labels
                    .iter()
                    .map(|(name, value)| (name.clone(), value.clone()))
                    .collect();
                if !parsed.value.is_finite() {
                    *dropped.entry(family_name.clone()).or_default() += 1;
                    // A non-finite bucket/sum/count taints the whole
                    // histogram for this label set: a partial sample stored
                    // first would lock a truncated bucket schema downstream.
                    tainted.insert(key);
                    continue;
                }
                let histogram = samples.entry(key).or_insert_with(|| HistogramBuilder {
                    labels,
                    ..HistogramBuilder::default()
                });
                if parsed.name.ends_with("_bucket") {
                    histogram
                        .buckets
                        .insert(le.unwrap_or_else(|| "+Inf".to_string()), parsed.value);
                } else if parsed.name.ends_with("_sum") {
                    histogram.sum = Some(parsed.value);
                } else if parsed.name.ends_with("_count") {
                    histogram.count = Some(parsed.value);
                }
            }
        }
    }

    let mut families = BTreeMap::<String, MetricFamily>::new();
    for ((name, _), builder) in builders {
        let Some(family) = builder.finish() else {
            continue;
        };
        match families.entry(name) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(family);
            }
            std::collections::btree_map::Entry::Occupied(mut entry)
                if family_priority(family.metric_type)
                    > family_priority(entry.get().metric_type) =>
            {
                entry.insert(family);
            }
            std::collections::btree_map::Entry::Occupied(_) => {}
        }
    }
    Ok((families, dropped))
}

fn build_metadata(
    declared_types: &BTreeMap<String, PrometheusMetricType>,
    descriptions: &BTreeMap<String, String>,
) -> BTreeMap<String, Metadata> {
    let mut metadata = BTreeMap::new();
    for (raw_name, metric_type) in declared_types {
        let normalized = normalize_declared_name(raw_name, *metric_type);
        let description = descriptions
            .get(raw_name)
            .or_else(|| descriptions.get(&normalized))
            .cloned()
            .unwrap_or_default();
        metadata.insert(
            raw_name.clone(),
            Metadata {
                family_name: normalized,
                metric_type: *metric_type,
                description,
            },
        );
    }
    metadata
}

fn normalize_declared_name(name: &str, metric_type: PrometheusMetricType) -> String {
    if metric_type == PrometheusMetricType::Counter {
        name.strip_suffix("_total").unwrap_or(name).to_string()
    } else {
        name.to_string()
    }
}

fn resolve_family(
    sample_name: &str,
    metadata: &BTreeMap<String, Metadata>,
) -> (String, PrometheusMetricType, String) {
    for suffix in ["_bucket", "_sum", "_count"] {
        if let Some(base) = sample_name.strip_suffix(suffix)
            && metadata
                .get(base)
                .is_some_and(|meta| meta.metric_type == PrometheusMetricType::Histogram)
        {
            let meta = &metadata[base];
            return (
                meta.family_name.clone(),
                PrometheusMetricType::Histogram,
                meta.description.clone(),
            );
        }
    }
    if let Some(meta) = metadata.get(sample_name) {
        return (
            meta.family_name.clone(),
            meta.metric_type,
            meta.description.clone(),
        );
    }
    if let Some(base) = sample_name.strip_suffix("_total")
        && metadata
            .get(base)
            .is_some_and(|meta| meta.metric_type == PrometheusMetricType::Counter)
    {
        let meta = &metadata[base];
        return (
            meta.family_name.clone(),
            PrometheusMetricType::Counter,
            meta.description.clone(),
        );
    }
    if let Some(meta) = metadata
        .values()
        .find(|meta| meta.family_name == sample_name)
    {
        return (
            meta.family_name.clone(),
            meta.metric_type,
            meta.description.clone(),
        );
    }
    (
        sample_name.to_string(),
        PrometheusMetricType::Unknown,
        String::new(),
    )
}

fn family_priority(metric_type: PrometheusMetricType) -> u8 {
    match metric_type {
        PrometheusMetricType::Counter => 4,
        PrometheusMetricType::Histogram => 3,
        PrometheusMetricType::Gauge => 2,
        PrometheusMetricType::Unknown => 1,
        PrometheusMetricType::Summary => 0,
    }
}

fn should_skip_family(name: &str) -> bool {
    name.ends_with("_created") || name.ends_with("_uptime") || name.contains("_uptime_")
}

fn parse_metric_type(value: &str) -> Option<PrometheusMetricType> {
    match value.to_ascii_lowercase().as_str() {
        "counter" => Some(PrometheusMetricType::Counter),
        "gauge" => Some(PrometheusMetricType::Gauge),
        "histogram" | "gaugehistogram" => Some(PrometheusMetricType::Histogram),
        "summary" => Some(PrometheusMetricType::Summary),
        "untyped" | "unknown" => Some(PrometheusMetricType::Unknown),
        _ => None,
    }
}

struct ParsedSample {
    name: String,
    labels: BTreeMap<String, String>,
    value: f64,
}

fn parse_sample(line: &str) -> Result<ParsedSample, String> {
    let split = sample_value_split(line).ok_or_else(|| "sample has no value".to_string())?;
    let metric = line[..split].trim();
    let value_text = line[split..]
        .split_whitespace()
        .next()
        .ok_or_else(|| "sample has no value".to_string())?;
    let value = parse_prometheus_float(value_text)?;
    let (name, labels) = parse_metric_and_labels(metric, validate_label_name)?;
    validate_metric_name(&name)?;
    Ok(ParsedSample {
        name,
        labels,
        value,
    })
}

fn parse_prometheus_float(value: &str) -> Result<f64, String> {
    match value {
        "+Inf" | "Inf" => Ok(f64::INFINITY),
        "-Inf" => Ok(f64::NEG_INFINITY),
        "NaN" => Ok(f64::NAN),
        _ => value
            .parse::<f64>()
            .map_err(|error| format!("invalid sample value {value:?}: {error}")),
    }
}

fn validate_metric_name(name: &str) -> Result<(), String> {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return Err("metric name is empty".to_string());
    };
    if !(first.is_ascii_alphabetic() || matches!(first, b'_' | b':'))
        || !bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b':'))
    {
        return Err(format!("invalid metric name {name:?}"));
    }
    Ok(())
}

fn validate_label_name(name: &str) -> Result<(), String> {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return Err("label name is empty".to_string());
    };
    if !(first.is_ascii_alphabetic() || first == b'_')
        || !bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return Err(format!("invalid label name {name:?}"));
    }
    Ok(())
}

fn unescape_help(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut escaped = false;
    for character in input.chars() {
        if escaped {
            output.push(if character == 'n' { '\n' } else { character });
            escaped = false;
        } else if character == '\\' {
            escaped = true;
        } else {
            output.push(character);
        }
    }
    if escaped {
        output.push('\\');
    }
    output
}

fn parse_error(offset: usize, message: impl Into<String>) -> MetricsParseError {
    MetricsParseError {
        line: offset + 1,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classic_parser_normalizes_deduplicates_and_structures_histograms() {
        let body = r#"
# HELP vllm:prompt_tokens_total Prompt tokens.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model="a"} 10
vllm:prompt_tokens_total{model="a"} 12
vllm:prompt_tokens_created{model="a"} 123
# HELP vllm:request_latency_seconds Request latency in seconds.
# TYPE vllm:request_latency_seconds histogram
vllm:request_latency_seconds_bucket{model="a",le="0.1"} 4
vllm:request_latency_seconds_bucket{model="a",le="1.0"} 4
vllm:request_latency_seconds_bucket{model="a",le="+Inf"} 5
vllm:request_latency_seconds_sum{model="a"} 0.9
vllm:request_latency_seconds_count{model="a"} 5
# TYPE lifetime summary
lifetime{quantile="0.5"} 1
# TYPE process_uptime_seconds gauge
process_uptime_seconds 10
"#;
        let metrics = PrometheusTextParser::default().parse_classic(body).unwrap();
        assert_eq!(metrics.len(), 2);
        let counter = &metrics["vllm:prompt_tokens"];
        assert_eq!(counter.metric_type, PrometheusMetricType::Counter);
        assert_eq!(counter.description, "Prompt tokens.");
        assert!(matches!(
            &counter.samples[0],
            MetricSample::Scalar { value, .. } if *value == 12.0
        ));
        let histogram = &metrics["vllm:request_latency_seconds"];
        let MetricSample::Histogram { value, .. } = &histogram.samples[0] else {
            panic!("expected histogram")
        };
        assert_eq!(value.buckets.len(), 3);
        assert_eq!(value.buckets["+Inf"], 5.0);
        assert_eq!(value.sum, Some(0.9));
        assert_eq!(value.count, Some(5.0));
    }

    #[test]
    fn non_finite_histogram_field_taints_and_drops_the_whole_label_set_only() {
        // Mirrors Python's `_process_histogram_family`: a NaN/Inf bucket, sum,
        // or count taints the ENTIRE histogram for that label set (not just
        // the offending field), while an untainted label set on the same
        // family is unaffected.
        let body = r#"
# HELP request_latency_seconds Request latency in seconds.
# TYPE request_latency_seconds histogram
request_latency_seconds_bucket{model="a",le="0.1"} 4
request_latency_seconds_bucket{model="a",le="1.0"} NaN
request_latency_seconds_bucket{model="a",le="+Inf"} 5
request_latency_seconds_sum{model="a"} 0.9
request_latency_seconds_count{model="a"} 5
request_latency_seconds_bucket{model="b",le="0.1"} 2
request_latency_seconds_bucket{model="b",le="1.0"} 3
request_latency_seconds_bucket{model="b",le="+Inf"} 3
request_latency_seconds_sum{model="b"} 0.4
request_latency_seconds_count{model="b"} 3
"#;
        let metrics = PrometheusTextParser::default().parse_classic(body).unwrap();
        let histogram = &metrics["request_latency_seconds"];
        assert_eq!(
            histogram.samples.len(),
            1,
            "tainted label set must be dropped entirely"
        );
        let MetricSample::Histogram { labels, value } = &histogram.samples[0] else {
            panic!("expected histogram")
        };
        assert_eq!(labels.get("model").map(String::as_str), Some("b"));
        assert_eq!(value.buckets.len(), 3);
        assert_eq!(value.sum, Some(0.4));
        assert_eq!(value.count, Some(3.0));
    }

    #[test]
    fn non_finite_sum_or_count_also_taints_the_whole_histogram() {
        let body = r#"
# TYPE latency histogram
latency_bucket{model="a",le="1.0"} 4
latency_bucket{model="a",le="+Inf"} 5
latency_sum{model="a"} Inf
latency_count{model="a"} 5
"#;
        let metrics = PrometheusTextParser::default().parse_classic(body).unwrap();
        assert!(
            !metrics.contains_key("latency"),
            "family with only a tainted label set must be fully absent"
        );
    }

    #[test]
    fn strict_openmetrics_can_fall_back_to_classic_at_the_caller() {
        let body = "# TYPE requests_total counter\nrequests_total 2\n";
        assert!(
            PrometheusTextParser::default()
                .parse_openmetrics(body)
                .is_err()
        );
        assert!(PrometheusTextParser::default().parse_classic(body).is_ok());

        let strict = "# TYPE requests counter\nrequests_total 2\n# EOF\n";
        assert_eq!(
            PrometheusTextParser::default()
                .parse_openmetrics(strict)
                .unwrap()["requests"]
                .metric_type,
            PrometheusMetricType::Counter
        );
    }

    #[test]
    fn json_and_malformed_labels_are_rejected() {
        assert!(
            PrometheusTextParser::default()
                .parse_classic("[{\"stats\": 1}]")
                .is_err()
        );
        assert!(
            PrometheusTextParser::default()
                .parse_classic("metric{bad=unquoted} 1")
                .is_err()
        );
    }

    #[test]
    fn undeclared_untyped_samples_remain_unknown_gauges() {
        let metrics = PrometheusTextParser::default()
            .parse_classic("node_netstat_Tcp_InSegs 3\n")
            .unwrap();
        assert_eq!(
            metrics["node_netstat_Tcp_InSegs"].metric_type,
            PrometheusMetricType::Unknown
        );
    }

    #[test]
    fn normalized_counter_wins_a_same_name_gauge_collision() {
        let body = r#"
# TYPE sglang:num_retracted_reqs_total counter
sglang:num_retracted_reqs_total 7
# TYPE sglang:num_retracted_reqs gauge
sglang:num_retracted_reqs 99
"#;

        let metrics = PrometheusTextParser::default().parse_classic(body).unwrap();
        let family = &metrics["sglang:num_retracted_reqs"];

        assert_eq!(family.metric_type, PrometheusMetricType::Counter);
        assert!(matches!(
            family.samples[0],
            MetricSample::Scalar { value: 7.0, .. }
        ));
    }
}
