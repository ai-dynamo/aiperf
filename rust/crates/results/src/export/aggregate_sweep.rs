// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep aggregate rendering and atomic JSON/CSV pair publication.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use aiperf_core::cpython_compat::repr::value_str;
use aiperf_core::model::report::aggregate_output::AggregateNumber;
use aiperf_core::model::report::aggregate_output::ConfidenceMetric;
use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
use aiperf_core::model::report::aggregate_output::SummaryStat;
use aiperf_core::model::report::aggregate_output::SweepAggregate;
use aiperf_core::model::report::aggregate_output::SweepBestConfiguration;
use aiperf_core::model::report::aggregate_output::SweepBestConfigurations;
use aiperf_core::model::report::aggregate_output::SweepMetricAggregate;
use aiperf_core::model::report::export_sdk::helpers::{
    format_csv_float, format_csv_float_with_precision,
};
use anyhow::Result;
use serde_json::{Map, Value, json};

use crate::export::aggregate_confidence::write_atomic_pair_at;
use crate::export::crlf_csv_writer_flexible;

const JSON_FILENAME: &str = "profile_export_aiperf_sweep.json";
const CSV_FILENAME: &str = "profile_export_aiperf_sweep.csv";

/// Paths atomically published by [`write_sweep_pair_at`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SweepArtifactPaths {
    /// Published sweep aggregate directory.
    pub directory: PathBuf,
    /// Published JSON artifact.
    pub json: PathBuf,
    /// Published CSV artifact.
    pub csv: PathBuf,
}

/// Build the sweep aggregate JSON document.
///
/// Callers that post-process the document (for example adding policy
/// metadata to `metadata`) build it here rather than decoding
/// [`render_sweep_json`]'s bytes back into a tree: the tree is the document.
pub fn sweep_json_value(value: &SweepAggregate) -> Value {
    let failed_runs = value
        .failed_runs
        .iter()
        .map(|failed| json!({"label": failed.label, "error": failed.error}))
        .collect::<Vec<_>>();
    let sweep_parameters = value
        .metadata
        .sweep_parameters
        .iter()
        .map(|parameter| json!({"name": parameter.name, "values": parameter.values}))
        .collect::<Vec<_>>();
    let per_combination_metrics = value
        .per_combination_metrics
        .iter()
        .map(|cell| {
            let metrics = cell
                .metrics
                .iter()
                .map(|(name, metric)| (name.clone(), sweep_metric_json(metric)))
                .collect::<Map<_, _>>();
            json!({"parameters": cell.parameters, "metrics": metrics})
        })
        .collect::<Vec<_>>();
    let best_configurations = best_configurations_json(&value.best_configurations);

    json!({
        "aggregation_type": "sweep",
        "num_profile_runs": value.num_runs,
        "num_successful_runs": value.num_successful_runs,
        "failed_runs": failed_runs,
        "metadata": {
            "aggregation_type": "sweep",
            "sweep_parameters": sweep_parameters,
            "num_combinations": value.metadata.num_combinations,
            "num_trials_per_value": value.metadata.num_trials_per_value,
            "sweep_mode": value.metadata.sweep_mode,
            "confidence_level": value.metadata.confidence_level,
        },
        "per_combination_metrics": per_combination_metrics,
        "best_configurations": best_configurations,
        "pareto_optimal": value.pareto_optimal,
    })
}

/// Render the sweep aggregate JSON artifact.
pub fn render_sweep_json(value: &SweepAggregate) -> Result<Vec<u8>> {
    serde_json::to_vec_pretty(&sweep_json_value(value)).map_err(Into::into)
}

/// Append the reference's blank separator line and continue the artifact.
///
/// The reference's Python `csv.writer` writes an empty record as only the
/// record terminator (stdlib `writerow([])` yields just `\r\n`), so a section
/// break in the aggregate CSV is a bare CRLF line. This crate renders an
/// empty record as `""` instead (csv-core writes the quote pair whenever the
/// record holds no fields) — a data row that section parsers cannot read as
/// a break and blank-line-skipping readers keep as a spurious record.
fn crlf_blank_line(writer: csv::Writer<Vec<u8>>) -> Result<csv::Writer<Vec<u8>>> {
    let mut out = writer.into_inner()?;
    out.extend_from_slice(b"\r\n");
    Ok(crlf_csv_writer_flexible(out))
}

/// Render the sweep aggregate CSV artifact using CRLF records.
pub fn render_sweep_csv(value: &SweepAggregate) -> Result<Vec<u8>> {
    let parameter_names = value
        .metadata
        .sweep_parameters
        .iter()
        .map(|parameter| parameter.name.as_str())
        .collect::<Vec<_>>();
    let metric_names = value
        .per_combination_metrics
        .iter()
        .flat_map(|cell| cell.metrics.keys())
        .cloned()
        .collect::<BTreeSet<_>>();
    let mut writer = crlf_csv_writer_flexible(Vec::new());

    let mut header = parameter_names
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    for metric in &metric_names {
        header.extend(
            ["mean", "std", "min", "max", "cv"]
                .into_iter()
                .map(|stat| format!("{metric}_{stat}")),
        );
    }
    writer.write_record(header)?;
    for cell in &value.per_combination_metrics {
        let mut row = parameter_names
            .iter()
            .map(|name| {
                cell.parameters
                    .get(*name)
                    .map_or_else(String::new, csv_parameter)
            })
            .collect::<Vec<_>>();
        for metric_name in &metric_names {
            let metric = cell.metrics.get(metric_name);
            row.extend(
                metric
                    .map(|metric| match metric {
                        SweepMetricAggregate::Confidence(metric) => [
                            sweep_number(metric.mean, 2),
                            sweep_number(metric.std, 2),
                            sweep_number(metric.min, 2),
                            sweep_number(metric.max, 2),
                            sweep_number(metric.cv, 4),
                        ],
                        SweepMetricAggregate::SingleRun(metric) => {
                            let avg = summary_stat(metric, SummaryStat::Avg);
                            [
                                sweep_cell(avg),
                                format_csv_float_with_precision(0.0, 2),
                                sweep_cell(summary_stat(metric, SummaryStat::Min).or(avg)),
                                sweep_cell(summary_stat(metric, SummaryStat::Max).or(avg)),
                                format_csv_float_with_precision(0.0, 4),
                            ]
                        }
                    })
                    .unwrap_or_default(),
            );
        }
        writer.write_record(row)?;
    }

    writer = crlf_blank_line(writer)?;
    writer.write_record(["Best Configurations"])?;
    if value.best_configurations.best_throughput.is_some()
        || value.best_configurations.best_latency_p99.is_some()
    {
        let mut best_header = vec!["Configuration".to_owned()];
        best_header.extend(parameter_names.iter().map(|name| (*name).to_owned()));
        best_header.extend(["Metric".to_owned(), "Unit".to_owned()]);
        writer.write_record(best_header)?;
        if let Some(best) = &value.best_configurations.best_throughput {
            write_best_row(&mut writer, "Best Throughput", &parameter_names, best)?;
        }
        if let Some(best) = &value.best_configurations.best_latency_p99 {
            write_best_row(&mut writer, "Best Latency P99", &parameter_names, best)?;
        }
    }

    writer = crlf_blank_line(writer)?;
    writer.write_record(["Pareto Optimal Points"])?;
    if value.pareto_optimal.is_empty() {
        writer.write_record(["None"])?;
    } else {
        writer.write_record(&parameter_names)?;
        for parameters in &value.pareto_optimal {
            writer.write_record(parameter_names.iter().map(|name| {
                parameters
                    .get(*name)
                    .map_or_else(String::new, csv_parameter)
            }))?;
        }
    }

    writer = crlf_blank_line(writer)?;
    writer.write_record(["Metadata"])?;
    writer.write_record(["Field", "Value"])?;
    writer.write_record(["Aggregation Type", "sweep"])?;
    writer.write_record(["Sweep Parameters", &parameter_names.join(", ")])?;
    writer.write_record([
        "Number of Combinations",
        &value.metadata.num_combinations.to_string(),
    ])?;
    writer.write_record(["Number of Profile Runs", &value.num_runs.to_string()])?;
    writer.write_record([
        "Number of Successful Runs",
        &value.num_successful_runs.to_string(),
    ])?;
    Ok(writer.into_inner()?)
}

/// Atomically publish a sweep JSON/CSV pair at `final_directory` exactly.
///
/// The parent directory must already exist and the destination must not. Both
/// files are synced in a private sibling generation and become visible through
/// the same no-replace atomic rename used by confidence aggregates.
pub fn write_sweep_pair_at(
    final_directory: &Path,
    value: &SweepAggregate,
) -> Result<SweepArtifactPaths> {
    let json = render_sweep_json(value)?;
    let csv = render_sweep_csv(value)?;
    let [json_path, csv_path] = write_atomic_pair_at(
        final_directory,
        [(JSON_FILENAME, &json), (CSV_FILENAME, &csv)],
        false,
    )?;
    Ok(SweepArtifactPaths {
        directory: final_directory.to_path_buf(),
        json: json_path,
        csv: csv_path,
    })
}

fn best_configurations_json(best: &SweepBestConfigurations) -> Value {
    let mut object = Map::new();
    if let Some(configuration) = &best.best_throughput {
        object.insert(
            "best_throughput".to_owned(),
            best_configuration_json(configuration),
        );
    }
    if let Some(configuration) = &best.best_latency_p99 {
        object.insert(
            "best_latency_p99".to_owned(),
            best_configuration_json(configuration),
        );
    }
    Value::Object(object)
}

fn best_configuration_json(configuration: &SweepBestConfiguration) -> Value {
    json!({
        "parameters": configuration.parameters,
        "metric": configuration.metric,
        "unit": configuration.unit,
    })
}

/// Write one best-configuration row.
///
/// A non-finite objective is an absent measurement *for the sweep artifacts*,
/// so its cell is empty rather than the literal `inf`/`nan` token. The JSON
/// sibling lowers the same value to `null`, so both artifacts of the published
/// pair agree. The guard is local: the shared CSV renderer spells a present
/// non-finite value the way the oracle's summary/timeslice/server-metrics
/// sinks do, and this artifact keeps its own recorded policy.
fn write_best_row<W: std::io::Write>(
    writer: &mut csv::Writer<W>,
    name: &str,
    parameter_names: &[&str],
    best: &SweepBestConfiguration,
) -> csv::Result<()> {
    let mut row = vec![name.to_owned()];
    row.extend(parameter_names.iter().map(|parameter| {
        best.parameters
            .get(*parameter)
            .map_or_else(String::new, csv_parameter)
    }));
    row.push(if best.metric.is_finite() {
        format_csv_float_with_precision(best.metric, 2)
    } else {
        String::new()
    });
    row.push(best.unit.clone());
    writer.write_record(row)
}

/// Render one sweep-parameter cell the way the oracle's `csv.writer` does.
///
/// The reference writes `parameters.get(param_name, "")` straight into
/// `csv.writer`, which calls Python `str()` on a non-string value: a bool is
/// `True`/`False`, a float is `1.0`/`1e+300`, and a null is an empty field.
/// Rust's JSON `Display` lowercases a bool (`true`/`false`), so route the value
/// through the CPython-compatible [`value_str`] renderer. `None` is the one
/// exception: the oracle's `csv.writer` writes an empty field for it, so a null
/// parameter stays empty rather than becoming the literal `None`. Small floats
/// use Python's notation threshold and padded exponents (`1e-05`, `1e-07`).
/// Container-valued renderer inputs use Python `repr` for nested values, not
/// compact JSON (`['x', True, None]`, `{'a': False}`); this does not expand the
/// set of parameter shapes admitted by the sweep authoring layer.
fn csv_parameter(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        other => value_str(other),
    }
}

fn sweep_metric_json(metric: &SweepMetricAggregate) -> Value {
    match metric {
        SweepMetricAggregate::Confidence(metric) => confidence_metric_json(metric),
        SweepMetricAggregate::SingleRun(metric) => single_run_metric_json(metric),
    }
}

fn confidence_metric_json(metric: &ConfidenceMetric) -> Value {
    json!({
        "mean": aggregate_number_json(metric.mean),
        "std": aggregate_number_json(metric.std),
        "min": aggregate_number_json(metric.min),
        "max": aggregate_number_json(metric.max),
        "cv": aggregate_number_json(metric.cv),
        "ci_low": aggregate_number_json(metric.ci_low),
        "ci_high": aggregate_number_json(metric.ci_high),
        "unit": metric.unit,
    })
}

fn single_run_metric_json(metric: &SummaryMetricObservation) -> Value {
    let avg = summary_stat(metric, SummaryStat::Avg);
    let mut object = Map::from_iter([
        ("mean".to_owned(), avg.map_or(Value::Null, finite_value)),
        ("avg".to_owned(), avg.map_or(Value::Null, finite_value)),
        ("std".to_owned(), Value::from(0.0)),
        (
            "min".to_owned(),
            summary_stat(metric, SummaryStat::Min)
                .or(avg)
                .map_or(Value::Null, finite_value),
        ),
        (
            "max".to_owned(),
            summary_stat(metric, SummaryStat::Max)
                .or(avg)
                .map_or(Value::Null, finite_value),
        ),
        ("cv".to_owned(), Value::from(0.0)),
        ("ci_low".to_owned(), avg.map_or(Value::Null, finite_value)),
        ("ci_high".to_owned(), avg.map_or(Value::Null, finite_value)),
        ("unit".to_owned(), Value::String(metric.unit.clone())),
    ]);
    for stat in [
        SummaryStat::P1,
        SummaryStat::P5,
        SummaryStat::P10,
        SummaryStat::P25,
        SummaryStat::P50,
        SummaryStat::P75,
        SummaryStat::P90,
        SummaryStat::P95,
        SummaryStat::P99,
    ] {
        if let Some(value) = summary_stat(metric, stat) {
            object.insert(stat.as_str().to_owned(), finite_value(value));
        }
    }
    if let Some(value) = summary_stat(metric, SummaryStat::Count) {
        object.insert("count".to_owned(), count_value(value));
    }
    if let Some(value) = summary_stat(metric, SummaryStat::Sum) {
        object.insert("sum".to_owned(), finite_value(value));
    }
    Value::Object(object)
}

fn summary_stat(metric: &SummaryMetricObservation, stat: SummaryStat) -> Option<f64> {
    metric
        .stats
        .get(&stat)
        .copied()
        .filter(|value| value.is_finite())
}

fn count_value(value: f64) -> Value {
    if value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= u64::MAX as f64 {
        Value::from(value as u64)
    } else {
        Value::Null
    }
}

fn aggregate_number_json(value: AggregateNumber) -> Value {
    match value {
        AggregateNumber::Finite(value) => finite_value(value),
        AggregateNumber::PositiveInfinity
        | AggregateNumber::NegativeInfinity
        | AggregateNumber::Unavailable => Value::Null,
    }
}

fn finite_value(value: f64) -> Value {
    serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// Render one single-run sweep cell under the artifact's own absence policy:
/// absent and non-finite values are both blank, matching the JSON sibling's
/// `null` and the `AggregateNumber` caveat path above, rather than the
/// literal `inf`/`nan` spelling the oracle's summary sinks use.
fn sweep_cell(value: Option<f64>) -> String {
    format_csv_float(value.filter(|value| value.is_finite()))
}

fn sweep_number(value: AggregateNumber, decimals: usize) -> String {
    match value {
        AggregateNumber::Finite(value) => Some(value)
            .filter(|value| value.is_finite())
            .map_or_else(String::new, |value| {
                format_csv_float_with_precision(value, decimals)
            }),
        AggregateNumber::PositiveInfinity
        | AggregateNumber::NegativeInfinity
        | AggregateNumber::Unavailable => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::report::aggregate_output::{ConfidenceAggregate, SweepCellAggregate};
    use std::collections::BTreeMap;

    /// The aggregate CSV separates its sections with the reference's blank
    /// line — a bare CRLF, never a `""` record. The Python csv module writes
    /// an empty record as only the terminator (stdlib `writerow([])`), which
    /// is the shape section parsers and blank-line-skipping readers consume;
    /// the `csv` crate's `""` empty-record rendering was read as a data row.
    #[test]
    fn csv_sections_separate_with_the_references_blank_line() {
        let value = SweepAggregate::from_cells(
            "repeated",
            0.9,
            vec![SweepCellAggregate::from_confidence(
                "cell-a",
                vec![("phases.profiling.concurrency".to_owned(), json!(1))],
                ConfidenceAggregate {
                    dataset_provenance: None,
                    submission: None,
                    num_runs: 1,
                    num_successful_runs: 1,
                    failed_runs: Vec::new(),
                    confidence_level: 0.95,
                    run_labels: vec!["run_0001".to_owned()],
                    single_run: true,
                    cooldown_seconds: 0.0,
                    metrics: BTreeMap::from([(
                        "request_throughput_avg".to_owned(),
                        ConfidenceMetric {
                            mean: AggregateNumber::Finite(100.0),
                            std: AggregateNumber::Unavailable,
                            min: AggregateNumber::Finite(100.0),
                            max: AggregateNumber::Finite(100.0),
                            cv: AggregateNumber::Unavailable,
                            se: AggregateNumber::Unavailable,
                            ci_low: AggregateNumber::Unavailable,
                            ci_high: AggregateNumber::Unavailable,
                            t_critical: AggregateNumber::Unavailable,
                            unit: "requests/sec".to_owned(),
                        },
                    )]),
                },
            )],
        )
        .expect("valid sweep");
        let csv = String::from_utf8(render_sweep_csv(&value).expect("render CSV")).expect("UTF-8");
        assert!(
            !csv.contains("\"\"\r\n"),
            "a section break is never a quoted empty record: {csv:?}"
        );
        for section in ["Best Configurations", "Pareto Optimal Points", "Metadata"] {
            assert!(
                csv.contains(&format!("\r\n\r\n{section}\r\n")),
                "{section} follows a bare blank line: {csv:?}"
            );
        }
        let best = csv.find("Best Configurations").expect("best section");
        let pareto = csv.find("Pareto Optimal Points").expect("pareto section");
        let metadata = csv.find("\r\nMetadata\r\n").expect("metadata section");
        assert!(
            best < pareto && pareto < metadata,
            "sections keep their schema order: {csv:?}"
        );
    }

    #[test]
    fn confidence_nonfinite_payloads_are_blank_csv_and_present_null_json() {
        for (value, decimals) in [(f64::NAN, 2), (f64::INFINITY, 2), (f64::NEG_INFINITY, 4)] {
            let number = AggregateNumber::Finite(value);
            let metric = ConfidenceMetric {
                mean: number,
                std: number,
                min: number,
                max: number,
                cv: number,
                se: number,
                ci_low: number,
                ci_high: number,
                t_critical: number,
                unit: "ms".to_owned(),
            };
            let json = confidence_metric_json(&metric);
            assert_eq!(sweep_number(number, decimals), "");
            for key in ["mean", "std", "min", "max", "cv", "ci_low", "ci_high"] {
                assert_eq!(json.get(key), Some(&Value::Null), "{key}");
            }
        }

        assert_eq!(sweep_number(AggregateNumber::Finite(1.25), 2), "1.25");
        assert_eq!(
            aggregate_number_json(AggregateNumber::Finite(1.25)),
            Value::from(1.25)
        );
    }
}
