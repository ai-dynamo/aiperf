// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-metrics Parquet sink for `server_metrics_export.parquet`.
//!
//! The artifact contract covers column names, types, order, row values, the
//! `aiperf.*` file metadata documented in
//! `docs/server-metrics/server-metrics-parquet-schema.md`, and
//! `aiperf.schema_version = 1.0`; physical Parquet encoding is writer
//! dependent. Raw rows come from the private wire JSONL. Endpoints and metrics
//! retain first-seen order, profiling boundaries are inclusive, counters and
//! histograms are emitted as non-negative deltas, gauges retain raw values, and
//! each histogram bucket occupies one row.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use arrow::array::{ArrayRef, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::records::parquet_util::{float_column, string_column};
use crate::report::io::server_metrics_parquet_wire::{
    SERVER_METRICS_PARQUET_WIRE_FILENAME as WIRE_FILENAME,
    remove_server_metrics_parquet_wire as remove_wire_file,
};
use aiperf_core::cpython_compat::repr::float_str;

use crate::report::model::exporter::Exporter;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::export_sdk::unit_inference::infer_unit;
use aiperf_core::model::report::report_view::ReportView;
use aiperf_core::model::report::units::Unit;

/// Package handle applying every exporter declared in this crate.
#[derive(Clone, Copy, Debug, Default)]
pub struct ParquetExporters;

/// Private marker selecting this crate's exporter registrations.
struct ParquetExportersMarker;

impl ParquetExporters {
    /// Apply this crate's exporter registrations to `registry`.
    pub fn apply<R>(
        registry: &mut R,
    ) -> Result<(), crate::report::model::exporter::ExporterRegistrationError>
    where
        R: crate::report::model::exporter::ExporterRegistrySink + Clone,
    {
        crate::report::model::exporter::apply_exporter_bundle::<ParquetExportersMarker, R>(registry)
    }
}

#[cfg(test)]
mod tests;

/// Output basename.
const OUTPUT_FILENAME: &str = "server_metrics_export.parquet";

/// Schema version stamped into the file's key-value metadata.
const SCHEMA_VERSION: &str = "1.0";

/// Reserved column names that a Prometheus label may not collide with.
const RESERVED_NAMES: &[&str] = &[
    "endpoint_url",
    "metric_name",
    "metric_type",
    "unit",
    "description",
    "timestamp_ns",
    "value",
    "sum",
    "count",
    "bucket_le",
    "bucket_count",
];

/// The server-metrics Parquet [`Exporter`].
pub struct ParquetExporter;

impl Exporter for ParquetExporter {
    fn name(&self) -> &'static str {
        "server_metrics_parquet"
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.parquet.enabled
    }

    // No `announced_files`: the oracle's `get_exported_file_infos` skips
    // `server_metrics_parquet`, so the parquet file is never announced.

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        let output_name = aiperf_core::model::report::export_config::stemmed_export_name(
            cfg.parquet.stem.as_deref(),
            OUTPUT_FILENAME,
            "_server_metrics.parquet",
        );
        let output_path = aiperf_core::model::report::export_config::export_artifact_path(
            artifact_dir,
            &output_name,
        )?;
        // No server-metrics metadata or profiling window means the run collected
        // no server-metrics data: nothing to export, which the JSON/CSV sibling
        // sink also treats as success. A present-but-degenerate window is still
        // an error (see `profiling_boundary`).
        let Some((start_ns, end_ns)) = profiling_boundary(report)? else {
            tracing::debug!("server-metrics parquet: no profiling boundary; skipping file");
            // Consume the private wire input without parsing it.
            remove_wire_file(&resolve_wire_path(artifact_dir), cfg.parquet.preserve_wire);
            return crate::records::writers::discard_previous_record_artifact(
                &output_path,
                "server-metrics parquet",
            );
        };
        let wire_path = resolve_wire_path(artifact_dir);
        let hierarchy = Hierarchy::from_wire_file(&wire_path)?;
        // Remove the private wire input after reading it unless the controller
        // still needs this worker group's copy for distributed concatenation.
        remove_wire_file(&wire_path, cfg.parquet.preserve_wire);
        let rows = hierarchy.collect_rows(start_ns, end_ns);

        // Empty row sets do not create an artifact.
        if rows.is_empty() {
            tracing::debug!("server-metrics parquet: no rows to export; skipping file");
            return crate::records::writers::discard_previous_record_artifact(
                &output_path,
                "server-metrics parquet",
            );
        }

        let label_keys = hierarchy.label_columns();
        let schema = build_schema(&label_keys, &hierarchy, start_ns, end_ns, cfg)?;
        let batch = build_record_batch(&schema, &label_keys, &rows)?;

        write_parquet(&output_path, schema, &batch)
            .with_context(|| format!("writing {}", output_path.display()))?;
        Ok(())
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::parquet::ParquetExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "ParquetExporter",
    },
    id: "server_metrics_parquet",
    emit_order: 4,
    register: |registry| {
        registry.register_declared_exporter(
            "server_metrics_parquet",
            4,
            std::sync::Arc::new(ParquetExporter),
        )
    },
});

/// Resolve the Parquet wire file for an export directory.
///
/// The wire input remains in the run artifact root when sink output is redirected
/// to a child directory, so probe the configured directory and then its parent.
fn resolve_wire_path(artifact_dir: &Path) -> std::path::PathBuf {
    let direct = artifact_dir.join(WIRE_FILENAME);
    if direct.exists() {
        return direct;
    }
    if let Some(parent) = artifact_dir.parent() {
        let fallback = parent.join(WIRE_FILENAME);
        if fallback.exists() {
            return fallback;
        }
    }
    direct
}

/// Resolve a positive profiling `[start_ns, end_ns]` filter.
///
/// `Ok(None)` means the report carries no server-metrics profiling window (no
/// server-metrics data was collected). A window that is present but not
/// positive is a genuine error.
fn profiling_boundary(report: &dyn ReportView) -> Result<Option<(i64, i64)>> {
    let Some(range) = report
        .run_summary()
        .server_metrics
        .as_ref()
        .and_then(|meta| meta.profiling.as_ref())
    else {
        return Ok(None);
    };
    if range.start_ns >= range.end_ns {
        bail!(
            "cannot render server-metrics Parquet without a positive profiling boundary \
             (start_ns={} end_ns={})",
            range.start_ns,
            range.end_ns
        );
    }
    Ok(Some((range.start_ns, range.end_ns)))
}

/// One raw scrape record from the wire JSONL. Only the fields the Parquet render
/// consumes are decoded; unknown fields (`is_duplicate`, `benchmark_phase`, trace
/// timings, `endpoint_latency_ns`) are ignored.
#[derive(Debug, serde::Deserialize)]
struct WireRecord {
    endpoint_url: String,
    timestamp_ns: i64,
    #[serde(default)]
    metrics: BTreeMap<String, WireFamily>,
}

/// A metric family within a wire record, with keys in lexicographic order.
#[derive(Debug, serde::Deserialize)]
struct WireFamily {
    #[serde(rename = "type")]
    metric_type: String,
    description: String,
    #[serde(default)]
    samples: Vec<WireSample>,
}

/// One sample: scalar (`value`) or histogram (`buckets` + `sum` + `count`).
///
/// Numeric fields retain the raw JSON token and use `f64::from_str` to obtain the
/// correctly rounded IEEE-754 value. The default serde_json float path can differ
/// by one ULP for some decimal tokens, which would perturb cumulative deltas.
#[derive(Debug, serde::Deserialize)]
struct WireSample {
    #[serde(default, deserialize_with = "de_labels")]
    labels: Option<BTreeMap<String, String>>,
    #[serde(default, deserialize_with = "de_opt_f64")]
    value: Option<f64>,
    #[serde(default, deserialize_with = "de_bucket_map")]
    buckets: Option<BTreeMap<String, f64>>,
    #[serde(default, deserialize_with = "de_opt_f64")]
    sum: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_f64")]
    count: Option<f64>,
}

/// Decode the optional label map, collapsing an explicitly empty map to `None`.
///
/// A series is identified by its sorted label pairs, so `"labels":{}` and an
/// absent `labels` field name the same series. Normalizing once at decode keeps
/// the wire-shaped lookup index in [`EndpointSeries`] agreeing with
/// [`metric_key`], which already maps both shapes to the same key.
fn de_labels<'de, D>(deserializer: D) -> Result<Option<BTreeMap<String, String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let labels = Option::<BTreeMap<String, String>>::deserialize(deserializer)?;
    Ok(labels.filter(|labels| !labels.is_empty()))
}

/// Parse a JSON number token to the correctly rounded nearest `f64`.
fn parse_exact_f64<E: serde::de::Error>(raw: &serde_json::value::RawValue) -> Result<f64, E> {
    let text = raw.get().trim();
    text.parse::<f64>()
        .map_err(|error| serde::de::Error::custom(format!("invalid wire number {text:?}: {error}")))
}

/// Correctly-rounded `Option<f64>` decoder. Absent (`#[serde(default)]`) and JSON
/// `null` both yield `None`.
fn de_opt_f64<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let raw: Option<Box<serde_json::value::RawValue>> = Option::deserialize(deserializer)?;
    match raw {
        None => Ok(None),
        Some(raw) if raw.get().trim() == "null" => Ok(None),
        Some(raw) => parse_exact_f64(&raw).map(Some),
    }
}

/// Correctly-rounded histogram bucket map decoder (`le` string -> cumulative
/// count). Absent yields `None`.
fn de_bucket_map<'de, D>(deserializer: D) -> Result<Option<BTreeMap<String, f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let raw: Option<BTreeMap<String, Box<serde_json::value::RawValue>>> =
        Option::deserialize(deserializer)?;
    match raw {
        None => Ok(None),
        Some(entries) => {
            let mut out = BTreeMap::new();
            for (le, value) in entries {
                out.insert(le, parse_exact_f64(&value)?);
            }
            Ok(Some(out))
        }
    }
}

/// Prometheus metric semantic type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetricType {
    Counter,
    Gauge,
    Histogram,
    Summary,
    Unknown,
}

impl MetricType {
    /// Decode the wire type, mapping unrecognized values to
    /// [`MetricType::Unknown`].
    fn from_wire(value: &str) -> Self {
        // Case-insensitive match on the borrowed wire slice: lowercasing into a
        // fresh `String` here would allocate once per metric family per scrape.
        if value.eq_ignore_ascii_case("counter") {
            MetricType::Counter
        } else if value.eq_ignore_ascii_case("gauge") {
            MetricType::Gauge
        } else if value.eq_ignore_ascii_case("histogram") {
            MetricType::Histogram
        } else if value.eq_ignore_ascii_case("summary") {
            MetricType::Summary
        } else {
            MetricType::Unknown
        }
    }

    /// The lowercase `metric_type` column value.
    fn as_str(self) -> &'static str {
        match self {
            MetricType::Counter => "counter",
            MetricType::Gauge => "gauge",
            MetricType::Histogram => "histogram",
            MetricType::Summary => "summary",
            MetricType::Unknown => "unknown",
        }
    }

    /// Gauge-equivalent scalar storage: gauge and unknown export raw values.
    fn is_gauge(self) -> bool {
        matches!(self, MetricType::Gauge | MetricType::Unknown)
    }

    /// Whether scalar rows are emitted for this type (histograms emit through
    /// their own path). Summaries remain stored but omitted.
    fn is_scalar_emitted(self) -> bool {
        matches!(
            self,
            MetricType::Gauge | MetricType::Counter | MetricType::Unknown
        )
    }
}

/// Sorted `(name, value)` label pairs uniquely identifying a metric series.
type MetricKey = (String, Vec<(String, String)>);

/// Build a `MetricKey` from a metric name and optional labels dict (sorted).
fn metric_key(name: &str, labels: &Option<BTreeMap<String, String>>) -> MetricKey {
    let sorted = labels
        .as_ref()
        .map(|labels| labels.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    (name.to_string(), sorted)
}

/// Scalar time series, stably sorted by timestamp when collected.
#[derive(Debug, Default)]
struct ScalarSeries {
    points: Vec<(i64, f64)>,
}

/// `(timestamp, sum, count, bucket_counts_in_bucket_les_order)`.
type HistogramPoint = (i64, f64, f64, Vec<f64>);

/// Histogram time series retaining the union of every observed bucket boundary.
#[derive(Debug, Default)]
struct HistogramSeries {
    bucket_les: Vec<String>,
    points: Vec<HistogramPoint>,
}

/// Stored metric series created from the first sample seen for its key.
#[derive(Debug)]
struct MetricEntry {
    metric_type: MetricType,
    description: String,
    scalar: Option<ScalarSeries>,
    histogram: Option<HistogramSeries>,
}

impl MetricEntry {
    fn new(metric_type: MetricType, description: String) -> Self {
        let (scalar, histogram) = if metric_type == MetricType::Histogram {
            (None, Some(HistogramSeries::default()))
        } else {
            (Some(ScalarSeries::default()), None)
        };
        MetricEntry {
            metric_type,
            description,
            scalar,
            histogram,
        }
    }
}

/// Per-endpoint metric store preserving first-seen key order.
///
/// `entries` is parallel to `order`, so a resolved series is reached by index
/// instead of a second hash lookup, and `index` resolves a sample by the decoded
/// wire shape — family name plus the sample's label map — without rebuilding an
/// owned [`MetricKey`] (a name `String` plus cloned label pairs) for every
/// sample of every scrape. Only a first-seen series pays for the owned key.
#[derive(Debug, Default)]
struct EndpointSeries {
    order: Vec<MetricKey>,
    entries: Vec<MetricEntry>,
    index: HashMap<String, HashMap<Option<BTreeMap<String, String>>, usize>>,
}

/// Multi-endpoint store preserving first-seen endpoint order.
#[derive(Debug, Default)]
struct Hierarchy {
    order: Vec<String>,
    endpoints: HashMap<String, EndpointSeries>,
}

impl Hierarchy {
    /// Rebuild the hierarchy from wire records in file order.
    fn from_wire_file(path: &Path) -> Result<Self> {
        // Stream the wire file: the parsed hierarchy already holds every owned
        // string the records carry, so materializing the whole input as one more
        // `String` only adds peak memory proportional to the file size.
        let file = File::open(path).with_context(|| {
            format!(
                "reading server-metrics parquet wire file {}",
                path.display()
            )
        })?;
        let mut hierarchy = Hierarchy::default();
        // One reusable line buffer: `BufRead::lines` allocates a fresh `String`
        // per record, which is pure churn on a file whose records all fit the
        // same buffer after the first few.
        let mut reader = BufReader::new(file);
        let mut line = String::new();
        let mut line_number = 0usize;
        loop {
            line.clear();
            if reader.read_line(&mut line).with_context(|| {
                format!(
                    "reading server-metrics parquet wire file {}:{}",
                    path.display(),
                    line_number + 1
                )
            })? == 0
            {
                break;
            }
            line_number += 1;
            if line.trim().is_empty() {
                continue;
            }
            let record: WireRecord = serde_json::from_str(&line).with_context(|| {
                format!(
                    "invalid server-metrics parquet wire record at {}:{}",
                    path.display(),
                    line_number
                )
            })?;
            hierarchy.add_record(record);
        }
        Ok(hierarchy)
    }

    /// Skip empty records and append every sample, including duplicates.
    fn add_record(&mut self, record: WireRecord) {
        if record.metrics.is_empty() {
            return;
        }
        let endpoint = match self.endpoints.entry(record.endpoint_url) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                self.order.push(entry.key().clone());
                entry.insert(EndpointSeries::default())
            }
        };
        for (name, family) in &record.metrics {
            let metric_type = MetricType::from_wire(&family.metric_type);
            for sample in &family.samples {
                // Resolve through the wire-shaped index first, so the steady
                // state allocates nothing; only a first-seen series builds the
                // owned key and inserts.
                let existing = endpoint
                    .index
                    .get(name.as_str())
                    .and_then(|by_labels| by_labels.get(&sample.labels))
                    .copied();
                let index = match existing {
                    Some(index) => index,
                    None => {
                        let index = endpoint.order.len();
                        endpoint.order.push(metric_key(name, &sample.labels));
                        endpoint
                            .entries
                            .push(MetricEntry::new(metric_type, family.description.clone()));
                        endpoint
                            .index
                            .entry(name.clone())
                            .or_default()
                            .insert(sample.labels.clone(), index);
                        index
                    }
                };
                endpoint.entries[index].append(record.timestamp_ns, sample);
            }
        }
    }

    /// All non-reserved Prometheus label keys, sorted alphabetically.
    fn label_columns(&self) -> Vec<String> {
        let mut keys: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for endpoint in self.endpoints.values() {
            for key in &endpoint.order {
                for (label, _) in &key.1 {
                    if !RESERVED_NAMES.contains(&label.as_str()) {
                        keys.insert(label.clone());
                    }
                }
            }
        }
        keys.into_iter().collect()
    }

    /// Total stored series count.
    fn metric_count(&self) -> usize {
        self.endpoints.values().map(|e| e.order.len()).sum()
    }

    /// Per-type series counts; summary series are not included.
    fn metric_type_counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts: BTreeMap<&'static str, usize> = BTreeMap::from([
            ("gauge", 0),
            ("counter", 0),
            ("histogram", 0),
            ("unknown", 0),
        ]);
        for endpoint in self.endpoints.values() {
            for entry in &endpoint.entries {
                if let Some(slot) = counts.get_mut(entry.metric_type.as_str()) {
                    *slot += 1;
                }
            }
        }
        counts
    }

    /// Endpoint URLs observed in the wire input, sorted.
    fn endpoint_urls_sorted(&self) -> Vec<String> {
        let mut urls = self.order.clone();
        urls.sort();
        urls
    }

    /// Produce rows with endpoints and metrics in first-seen order and samples in
    /// timestamp order.
    fn collect_rows(&self, start_ns: i64, end_ns: i64) -> Vec<Row<'_>> {
        let mut rows = Vec::new();
        for endpoint_url in &self.order {
            let endpoint = &self.endpoints[endpoint_url];
            for (key, entry) in endpoint.order.iter().zip(&endpoint.entries) {
                if entry.metric_type.is_scalar_emitted()
                    && let Some(series) = &entry.scalar
                {
                    series.collect_rows(endpoint_url, key, entry, start_ns, end_ns, &mut rows);
                } else if entry.metric_type == MetricType::Histogram
                    && let Some(series) = &entry.histogram
                {
                    series.collect_rows(endpoint_url, key, entry, start_ns, end_ns, &mut rows);
                }
            }
        }
        rows
    }
}

impl MetricEntry {
    /// Append one sample to the appropriate typed series.
    fn append(&mut self, timestamp_ns: i64, sample: &WireSample) {
        if let Some(scalar) = &mut self.scalar {
            if let Some(value) = sample.value {
                scalar.points.push((timestamp_ns, value));
            }
            // Summary or quantile samples without scalar values are omitted.
        } else if let Some(histogram) = &mut self.histogram {
            histogram.append(timestamp_ns, sample);
        }
    }
}

impl ScalarSeries {
    /// Points in stable timestamp order.
    ///
    /// Wire records arrive in scrape order, so a series is normally already
    /// sorted; borrowing then avoids copying every point of every series just to
    /// re-establish an order it already has. The sort is stable, so the owned
    /// path reproduces exactly the ordering of the unconditional clone-and-sort.
    fn sorted_points(&self) -> Cow<'_, [(i64, f64)]> {
        if self.points.windows(2).all(|pair| pair[0].0 <= pair[1].0) {
            Cow::Borrowed(self.points.as_slice())
        } else {
            let mut points = self.points.clone();
            points.sort_by_key(|(ts, _)| *ts);
            Cow::Owned(points)
        }
    }

    /// Emit raw gauges and non-negative counter deltas.
    fn collect_rows<'a>(
        &'a self,
        endpoint_url: &'a str,
        key: &'a MetricKey,
        entry: &'a MetricEntry,
        start_ns: i64,
        end_ns: i64,
        rows: &mut Vec<Row<'a>>,
    ) {
        let points = self.sorted_points();
        let first = points.partition_point(|(ts, _)| *ts < start_ns);
        let last = points.partition_point(|(ts, _)| *ts <= end_ns);
        if first >= last {
            return;
        }

        let unit = infer_unit(&key.0, Some(entry.description.as_str())).map(Unit::display_name);
        let is_gauge = entry.metric_type.is_gauge();
        // Counter: cumulative delta from the last point before start, clamped >= 0.
        let reference = if is_gauge {
            0.0
        } else if first > 0 {
            points[first - 1].1
        } else {
            points[first].1
        };

        for (timestamp_ns, value) in &points[first..last] {
            let value = if is_gauge {
                *value
            } else {
                (*value - reference).max(0.0)
            };
            rows.push(Row {
                endpoint_url,
                metric_name: key.0.as_str(),
                metric_type: entry.metric_type.as_str(),
                unit,
                description: entry.description.as_str(),
                timestamp_ns: *timestamp_ns,
                labels: key.1.as_slice(),
                value: Some(value),
                sum: None,
                count: None,
                bucket_le: None,
                bucket_count: None,
            });
        }
    }
}

impl HistogramSeries {
    /// Append a histogram sample, expanding the bucket schema and filling
    /// missing buckets with zero.
    fn append(&mut self, timestamp_ns: i64, sample: &WireSample) {
        let Some(buckets) = &sample.buckets else {
            return;
        };
        // Bucket boundaries almost never change between scrapes. Testing for a
        // new boundary first keeps the steady state free of the clone, sort, and
        // comparison of the whole boundary list that the expansion path needs.
        if buckets.keys().any(|le| !self.bucket_les.contains(le)) {
            let mut bucket_les = self.bucket_les.clone();
            for le in buckets.keys() {
                if !bucket_les.contains(le) {
                    bucket_les.push(le.clone());
                }
            }
            bucket_les.sort_by(|a, b| {
                bucket_sort_key(a)
                    .total_cmp(&bucket_sort_key(b))
                    .then_with(|| a.cmp(b))
            });
            if bucket_les != self.bucket_les {
                let previous_les = std::mem::replace(&mut self.bucket_les, bucket_les);
                let previous_positions: HashMap<&str, usize> = previous_les
                    .iter()
                    .enumerate()
                    .map(|(index, le)| (le.as_str(), index))
                    .collect();
                for point in &mut self.points {
                    let previous_counts = std::mem::take(&mut point.3);
                    point.3 = self
                        .bucket_les
                        .iter()
                        .map(|le| {
                            previous_positions
                                .get(le.as_str())
                                .map(|index| previous_counts[*index])
                                .unwrap_or(0.0)
                        })
                        .collect();
                }
            }
        }
        let row: Vec<f64> = self
            .bucket_les
            .iter()
            .map(|le| buckets.get(le).copied().unwrap_or(0.0))
            .collect();
        self.points.push((
            timestamp_ns,
            sample.sum.unwrap_or(0.0),
            sample.count.unwrap_or(0.0),
            row,
        ));
    }

    /// Points in stable timestamp order; borrowed when already ordered.
    fn sorted_points(&self) -> Cow<'_, [HistogramPoint]> {
        if self.points.windows(2).all(|pair| pair[0].0 <= pair[1].0) {
            Cow::Borrowed(self.points.as_slice())
        } else {
            // Cloning here copies every bucket vector of every point, so it is
            // worth avoiding on the already-sorted path.
            let mut points = self.points.clone();
            points.sort_by_key(|(ts, ..)| *ts);
            Cow::Owned(points)
        }
    }

    /// Emit one row per bucket per in-range timestamp using cumulative deltas.
    fn collect_rows<'a>(
        &'a self,
        endpoint_url: &'a str,
        key: &'a MetricKey,
        entry: &'a MetricEntry,
        start_ns: i64,
        end_ns: i64,
        rows: &mut Vec<Row<'a>>,
    ) {
        if self.points.is_empty() {
            return;
        }
        let points = self.sorted_points();

        // Use the last point before `start_ns` as the delta reference and include
        // points through `end_ns`.
        let insert_start = points.partition_point(|(ts, ..)| *ts < start_ns);
        let insert_end = points.partition_point(|(ts, ..)| *ts <= end_ns);
        if insert_end == 0 {
            // No point occurs at or before `end_ns`.
            return;
        }
        let final_idx = insert_end - 1;
        let first_idx = insert_start;
        if first_idx > final_idx {
            return;
        }
        let reference_idx = insert_start.checked_sub(1);

        let reference = &points[reference_idx.unwrap_or(first_idx)];
        let (ref_sum, ref_count) = (reference.1, reference.2);
        let ref_buckets = reference.3.as_slice();

        let unit = infer_unit(&key.0, Some(entry.description.as_str())).map(Unit::display_name);

        for point in &points[first_idx..=final_idx] {
            let (timestamp, sum, count, buckets) = point;
            let sum_delta = (sum - ref_sum).max(0.0);
            let count_delta = (count - ref_count).max(0.0);
            for (j, le) in self.bucket_les.iter().enumerate() {
                let bucket_delta = (buckets[j] - ref_buckets[j]).max(0.0);
                rows.push(Row {
                    endpoint_url,
                    metric_name: key.0.as_str(),
                    metric_type: entry.metric_type.as_str(),
                    unit,
                    description: entry.description.as_str(),
                    timestamp_ns: *timestamp,
                    labels: key.1.as_slice(),
                    value: None,
                    sum: Some(sum_delta),
                    count: Some(count_delta),
                    bucket_le: Some(le.as_str()),
                    bucket_count: Some(bucket_delta),
                });
            }
        }
    }
}

/// Sort histogram boundaries numerically with `+Inf` last.
fn bucket_sort_key(le: &str) -> f64 {
    if le == "+Inf" {
        f64::INFINITY
    } else {
        le.parse::<f64>().unwrap_or(f64::INFINITY)
    }
}

/// One materialized Parquet row prior to columnarization.
///
/// Every textual field is a view into the hierarchy the row was collected from
/// (or a `'static` unit name), so materializing the row set allocates no strings
/// however many rows a series expands into. The Arrow builders copy the bytes
/// into their own value buffers, which is the only copy the file needs.
#[derive(Debug)]
struct Row<'a> {
    endpoint_url: &'a str,
    metric_name: &'a str,
    metric_type: &'static str,
    unit: Option<&'static str>,
    description: &'a str,
    timestamp_ns: i64,
    labels: &'a [(String, String)],
    value: Option<f64>,
    sum: Option<f64>,
    count: Option<f64>,
    bucket_le: Option<&'a str>,
    bucket_count: Option<f64>,
}

impl Row<'_> {
    /// Value for a dynamic label column (`None` when this series lacks the label).
    ///
    /// Borrowed: the caller copies into the Arrow values buffer anyway, so
    /// returning an owned `String` would allocate once per row per label column.
    fn label(&self, key: &str) -> Option<&str> {
        self.labels
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }
}

/// Build a nullable Arrow schema with a fixed head, sorted labels, fixed tail,
/// and `aiperf.*` metadata.
fn build_schema(
    label_keys: &[String],
    hierarchy: &Hierarchy,
    start_ns: i64,
    end_ns: i64,
    cfg: &ExportConfig,
) -> Result<Arc<Schema>> {
    let mut fields = vec![
        Field::new("endpoint_url", DataType::Utf8, true),
        Field::new("metric_name", DataType::Utf8, true),
        Field::new("metric_type", DataType::Utf8, true),
        Field::new("unit", DataType::Utf8, true),
        Field::new("description", DataType::Utf8, true),
        Field::new("timestamp_ns", DataType::Int64, true),
    ];
    for key in label_keys {
        fields.push(Field::new(key, DataType::Utf8, true));
    }
    fields.extend([
        Field::new("value", DataType::Float64, true),
        Field::new("sum", DataType::Float64, true),
        Field::new("count", DataType::Float64, true),
        Field::new("bucket_le", DataType::Utf8, true),
        Field::new("bucket_count", DataType::Float64, true),
    ]);

    let metadata = build_metadata(label_keys, hierarchy, start_ns, end_ns, cfg)?;
    Ok(Arc::new(Schema::new_with_metadata(fields, metadata)))
}

/// File-level `aiperf.*` key/value metadata.
///
/// The key set mirrors the reference exporter's `_build_parquet_metadata`
/// (`a56e9873:src/aiperf/server_metrics/parquet_exporter.py:290-380`) with one
/// deliberate exception: `aiperf.python_version` and `aiperf.pyarrow_version`
/// are **not** written. They describe the Python runtime and PyArrow build that
/// produced a file, and this writer is the native binary — it has neither.
/// Stamping a Python or PyArrow version into an artifact they did not produce
/// would be a fabricated provenance claim, which is worse than an absent key.
/// The W&B offline extension record sets the same rule for the same reason
/// ("SDK-only facts ... are never fabricated").
///
/// Everything else is either derived from the report and the private wire input
/// or supplied by the producer in [`ExportConfig`]: `benchmark_id`,
/// `concurrency`, `request_rate`, `input_config` and `model_names` are all
/// injected by `export_for_run_with_authored_seed`.
///
/// `model_names` deliberately comes from the run's own models, **not** from
/// `console_txt.model_names`. The latter is a display filter for model-labeled
/// server metrics and is independently configurable, so it can name a different
/// model than the one the run measured — and a provenance field that names the
/// wrong model is worse than an absent one.
fn build_metadata(
    label_keys: &[String],
    hierarchy: &Hierarchy,
    start_ns: i64,
    end_ns: i64,
    cfg: &ExportConfig,
) -> Result<HashMap<String, String>> {
    let endpoint_urls = hierarchy.endpoint_urls_sorted();
    let type_counts = hierarchy.metric_type_counts();
    let duration_ns = end_ns - start_ns;

    let mut metadata = HashMap::new();
    metadata.insert(
        "aiperf.schema_version".to_string(),
        SCHEMA_VERSION.to_string(),
    );
    metadata.insert(
        "aiperf.version".to_string(),
        env!("CARGO_PKG_VERSION").to_string(),
    );
    metadata.insert(
        "aiperf.exporter".to_string(),
        "ServerMetricsParquetExporter".to_string(),
    );
    metadata.insert(
        "aiperf.time_filter_start_ns".to_string(),
        start_ns.to_string(),
    );
    metadata.insert("aiperf.time_filter_end_ns".to_string(), end_ns.to_string());
    metadata.insert(
        "aiperf.profiling_duration_ns".to_string(),
        duration_ns.to_string(),
    );
    metadata.insert(
        "aiperf.profiling_duration_seconds".to_string(),
        // The reference writes `str(duration_ns / 1_000_000_000)`: Python's
        // true division produces a float and `str(float)` keeps the `.0` on an
        // integral value (`5.0`, not `5`) and switches to a signed,
        // two-digit-exponent scientific form below 1e-4 (`2e-07`, not
        // `0.0000002`). Rust's `Display` does neither, so route the value
        // through the CPython-compatible renderer.
        float_str(duration_ns as f64 / 1_000_000_000.0),
    );
    metadata.insert(
        "aiperf.endpoint_urls".to_string(),
        serde_json::to_string(&endpoint_urls).unwrap_or_else(|_| "[]".to_string()),
    );
    metadata.insert(
        "aiperf.endpoint_count".to_string(),
        endpoint_urls.len().to_string(),
    );
    metadata.insert(
        "aiperf.label_columns".to_string(),
        serde_json::to_string(&label_keys).unwrap_or_else(|_| "[]".to_string()),
    );
    metadata.insert(
        "aiperf.label_count".to_string(),
        label_keys.len().to_string(),
    );
    metadata.insert(
        "aiperf.metric_count".to_string(),
        hierarchy.metric_count().to_string(),
    );
    metadata.insert(
        "aiperf.metric_type_counts".to_string(),
        serde_json::to_string(&type_counts).unwrap_or_else(|_| "{}".to_string()),
    );
    metadata.insert(
        "aiperf.schema_note".to_string(),
        "Label columns vary by endpoint/model. Use union_by_name=true for cross-file queries."
            .to_string(),
    );

    // Run identity and provenance. `benchmark_id`, `concurrency`, `request_rate`
    // and `input_config` are producer-injected; the CSV sibling in the same
    // export family states the contract directly: "Same benchmark_id and version
    // appear in JSON and Parquet exports"
    // (the results crate's CSV server-metrics exporter).
    if let Some(benchmark_id) = cfg.server_metrics.benchmark_id.as_deref() {
        metadata.insert("aiperf.benchmark_id".to_string(), benchmark_id.to_string());
    }
    // The instant this file was written, in the reference's
    // `datetime.now(UTC).isoformat()` shape. It is an export fact, not a
    // measurement, so it carries the wall clock rather than the run timeline.
    metadata.insert(
        "aiperf.export_timestamp_utc".to_string(),
        chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, false),
    );
    metadata.insert(
        "aiperf.model_names".to_string(),
        serde_json::to_string(&cfg.server_metrics.model_names).unwrap_or_else(|_| "[]".to_string()),
    );
    if let Some(concurrency) = cfg.server_metrics.concurrency.as_deref() {
        metadata.insert("aiperf.concurrency".to_string(), concurrency.to_string());
    }
    if let Some(request_rate) = cfg.server_metrics.request_rate.as_deref() {
        metadata.insert("aiperf.request_rate".to_string(), request_rate.to_string());
    }
    // A `Null` view is the default an exporter sees when no run supplied a
    // config (a direct sink call in a test); emitting `null` would claim a
    // config the run never had, so the key is absent instead.
    if cfg.server_metrics.input_config.view().is_object() {
        let text = cfg
            .server_metrics
            .input_config
            .to_json_text(false)
            .context("serializing input_config for the server-metrics parquet header")?;
        metadata.insert("aiperf.input_config".to_string(), text);
    }
    // Absent where the platform exposes no host name, never a placeholder.
    if let Some(hostname) = aiperf_core::host_probe::hostname::hostname() {
        metadata.insert("aiperf.hostname".to_string(), hostname);
    }
    Ok(metadata)
}

/// Columnarize rows against the schema.
fn build_record_batch(
    schema: &Arc<Schema>,
    label_keys: &[String],
    rows: &[Row<'_>],
) -> Result<RecordBatch> {
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());

    columns.push(string_column(rows.iter().map(|r| Some(r.endpoint_url))));
    columns.push(string_column(rows.iter().map(|r| Some(r.metric_name))));
    columns.push(string_column(rows.iter().map(|r| Some(r.metric_type))));
    columns.push(string_column(rows.iter().map(|r| r.unit)));
    columns.push(string_column(rows.iter().map(|r| Some(r.description))));
    columns.push(Arc::new(Int64Array::from_iter_values(
        rows.iter().map(|r| r.timestamp_ns),
    )) as ArrayRef);

    for key in label_keys {
        columns.push(string_column(rows.iter().map(|r| r.label(key))));
    }

    columns.push(float_column(rows.iter().map(|r| r.value)));
    columns.push(float_column(rows.iter().map(|r| r.sum)));
    columns.push(float_column(rows.iter().map(|r| r.count)));
    columns.push(string_column(rows.iter().map(|r| r.bucket_le)));
    columns.push(float_column(rows.iter().map(|r| r.bucket_count)));

    RecordBatch::try_new(schema.clone(), columns).context("assembling parquet record batch")
}

/// Write Zstd-compressed Parquet with the schema metadata at file level.
fn write_parquet(path: &Path, schema: Arc<Schema>, batch: &RecordBatch) -> Result<()> {
    crate::records::parquet_util::write_parquet_table(path, schema, batch, "parquet export")
}
