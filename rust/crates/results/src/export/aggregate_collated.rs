// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Collated per-request aggregate rendering and joint publication.
//!
//! `profile_export_aiperf_collated.json` pools the individual request values of
//! every successful trial into one population and reports distribution
//! statistics over it. It is the companion of the confidence aggregate (which
//! reduces each trial to a summary value first) and is published beside it in
//! the same `aggregate/` directory.
//!
//! Arithmetic follows the reference collator: the mean is a plain sum divided
//! by the count, the standard deviation is the `ddof = 1` sample deviation, and
//! the percentiles interpolate linearly between the two nearest ranks
//! (`numpy.percentile`'s default). A very large population can therefore differ
//! from the reference in the last representable digit, where numpy's pairwise
//! summation rounds differently; the shape and every reported statistic agree.

use std::path::Path;

use aiperf_core::model::report::aggregate_output::CollatedAggregate;
use aiperf_core::model::report::aggregate_output::CollatedMetric;
use aiperf_core::model::report::aggregate_output::ConfidenceAggregate;
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use crate::export::aggregate_confidence::AGGREGATE_DIRECTORY;
use crate::export::aggregate_confidence::CSV_FILENAME;
use crate::export::aggregate_confidence::ConfidenceArtifactPaths;
use crate::export::aggregate_confidence::JSON_FILENAME;
use crate::export::aggregate_confidence::failed_trial_json;
use crate::export::aggregate_confidence::finite_json;
use crate::export::aggregate_confidence::render_confidence_csv;
use crate::export::aggregate_confidence::render_confidence_json;
use crate::export::aggregate_confidence::write_atomic_files_at;

/// Published file name of the collated aggregate.
const COLLATED_FILENAME: &str = "profile_export_aiperf_collated.json";

const COLLATED_SCHEMA_VERSION: &str = "1.0.0";
const COLLATED_DESCRIPTION: &str = "Collated per-request metrics across all runs. \
Pools individual request-level values from every run into a single population \
and computes combined percentiles (p50, p90, p95, p99). \
Contrast with profile_export_aiperf_aggregate.json, which computes statistics \
over run-level summary values.";

/// Render the collated aggregate JSON schema version 1.0.0.
pub fn render_collated_json(value: &CollatedAggregate) -> Result<Vec<u8>> {
    validate_collated(value)?;
    let failed_runs = value
        .failed_runs
        .iter()
        .map(failed_trial_json)
        .collect::<Vec<_>>();
    let mut metadata = Map::new();
    metadata.insert(
        "aggregation_type".to_owned(),
        Value::String("detailed".to_owned()),
    );
    metadata.insert("num_profile_runs".to_owned(), Value::from(value.num_runs));
    metadata.insert(
        "num_successful_runs".to_owned(),
        Value::from(value.num_successful_runs),
    );
    metadata.insert("failed_runs".to_owned(), Value::Array(failed_runs));
    metadata.insert(
        "run_labels".to_owned(),
        Value::Array(
            value
                .run_labels
                .iter()
                .cloned()
                .map(Value::String)
                .collect(),
        ),
    );
    metadata.insert(
        "cooldown_seconds".to_owned(),
        finite_json(value.cooldown_seconds).context("cooldown seconds is non-finite")?,
    );
    let metrics = value
        .metrics
        .iter()
        .map(|(name, metric)| (name.clone(), metric_json(metric)))
        .collect::<Map<_, _>>();
    serde_json::to_vec_pretty(&json!({
        "schema_version": COLLATED_SCHEMA_VERSION,
        "aiperf_version": env!("CARGO_PKG_VERSION"),
        "description": COLLATED_DESCRIPTION,
        "metadata": metadata,
        "metrics": metrics,
    }))
    .map_err(Into::into)
}

/// Stage, sync, and atomically publish the confidence pair together with the
/// collated aggregate in one `aggregate/` directory.
///
/// The final directory must not already exist. All three files become visible
/// in a single same-filesystem rename; any failure removes the private staging
/// generation and leaves no partial final directory.
pub fn write_confidence_pair_with_collated(
    artifact_root: &Path,
    confidence: &ConfidenceAggregate,
    collated: &CollatedAggregate,
) -> Result<ConfidenceArtifactPaths> {
    if !artifact_root.is_dir() {
        bail!(
            "aggregate artifact root is not a directory: {}",
            artifact_root.display()
        );
    }
    let final_directory = artifact_root.join(AGGREGATE_DIRECTORY);
    let json = render_confidence_json(confidence)?;
    let csv = render_confidence_csv(confidence)?;
    let collated_json = render_collated_json(collated)?;
    let paths = write_atomic_files_at(
        &final_directory,
        &[
            (JSON_FILENAME, json.as_slice()),
            (CSV_FILENAME, csv.as_slice()),
            (COLLATED_FILENAME, collated_json.as_slice()),
        ],
        false,
    )?;
    let mut paths = paths.into_iter();
    Ok(ConfidenceArtifactPaths {
        directory: final_directory,
        json: paths
            .next()
            .context("collated publication lost its JSON path")?,
        csv: paths
            .next()
            .context("collated publication lost its CSV path")?,
        collated: paths.next(),
    })
}

fn validate_collated(value: &CollatedAggregate) -> Result<()> {
    if !value.cooldown_seconds.is_finite() || value.cooldown_seconds < 0.0 {
        bail!("cooldown seconds must be finite and non-negative");
    }
    if value.num_successful_runs > value.num_runs {
        bail!("successful run count exceeds total run count");
    }
    if value.num_successful_runs + value.failed_runs.len() != value.num_runs {
        bail!("successful and failed run metadata do not account for every attempted run");
    }
    if value.run_labels.len() != value.num_successful_runs {
        bail!("successful run labels do not match successful run count");
    }
    Ok(())
}

fn metric_json(metric: &CollatedMetric) -> Value {
    let combined = &metric.combined;
    let per_run = metric
        .per_run
        .iter()
        .map(|run| {
            json!({
                "label": run.label,
                "mean": finite_json(run.mean).unwrap_or(Value::Null),
                "count": run.count,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "combined": {
            "mean": finite_json(combined.mean).unwrap_or(Value::Null),
            "std": finite_json(combined.std).unwrap_or(Value::Null),
            "p50": finite_json(combined.p50).unwrap_or(Value::Null),
            "p90": finite_json(combined.p90).unwrap_or(Value::Null),
            "p95": finite_json(combined.p95).unwrap_or(Value::Null),
            "p99": finite_json(combined.p99).unwrap_or(Value::Null),
            "count": combined.count,
        },
        "per_run": per_run,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use aiperf_core::model::report::aggregate_output::FailedTrial;

    use super::*;

    fn collated() -> CollatedAggregate {
        CollatedAggregate::from_runs(
            3,
            vec![FailedTrial {
                label: "run_0002".to_owned(),
                error: Some("connection refused".to_owned()),
            }],
            0.5,
            vec![
                (
                    "run_0001".to_owned(),
                    BTreeMap::from([("latency".to_owned(), vec![1.0, 3.0])]),
                ),
                (
                    "run_0003".to_owned(),
                    BTreeMap::from([("latency".to_owned(), vec![5.0])]),
                ),
            ],
        )
    }

    #[test]
    fn json_matches_the_reference_document_shape() {
        let rendered: Value =
            serde_json::from_slice(&render_collated_json(&collated()).expect("JSON renders"))
                .expect("valid JSON");

        assert_eq!(rendered["schema_version"], "1.0.0");
        assert_eq!(rendered["aiperf_version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(
            rendered["description"],
            "Collated per-request metrics across all runs. Pools individual \
request-level values from every run into a single population and computes \
combined percentiles (p50, p90, p95, p99). Contrast with \
profile_export_aiperf_aggregate.json, which computes statistics over run-level \
summary values."
        );
        assert_eq!(rendered["metadata"]["aggregation_type"], "detailed");
        assert_eq!(rendered["metadata"]["num_profile_runs"], 3);
        assert_eq!(rendered["metadata"]["num_successful_runs"], 2);
        assert_eq!(
            rendered["metadata"]["failed_runs"],
            json!([{"label": "run_0002", "error": "connection refused"}])
        );
        assert_eq!(
            rendered["metadata"]["run_labels"],
            json!(["run_0001", "run_0003"])
        );
        assert_eq!(rendered["metadata"]["cooldown_seconds"], 0.5);

        let latency = &rendered["metrics"]["latency"];
        assert_eq!(latency["combined"]["count"], 3);
        assert_eq!(latency["combined"]["mean"], 3.0);
        assert_eq!(
            latency["per_run"],
            json!([
                {"label": "run_0001", "mean": 2.0, "count": 2},
                {"label": "run_0003", "mean": 5.0, "count": 1},
            ])
        );
    }

    #[test]
    fn non_finite_statistics_render_as_null() {
        let aggregate = CollatedAggregate::from_runs(
            1,
            Vec::new(),
            0.0,
            vec![(
                "run_0001".to_owned(),
                BTreeMap::from([("latency".to_owned(), vec![f64::INFINITY, 1.0])]),
            )],
        );
        let rendered: Value =
            serde_json::from_slice(&render_collated_json(&aggregate).expect("JSON renders"))
                .expect("valid JSON");

        assert_eq!(
            rendered["metrics"]["latency"]["combined"]["mean"],
            Value::Null
        );
        assert_eq!(
            rendered["metrics"]["latency"]["per_run"][0]["mean"],
            Value::Null
        );
        assert_eq!(rendered["metrics"]["latency"]["combined"]["count"], 2);
    }

    #[test]
    fn inconsistent_run_accounting_is_refused() {
        let mut aggregate = collated();
        aggregate.run_labels.pop();
        assert!(
            render_collated_json(&aggregate)
                .expect_err("mismatched labels")
                .to_string()
                .contains("successful run labels")
        );

        let mut aggregate = collated();
        aggregate.cooldown_seconds = -1.0;
        assert!(
            render_collated_json(&aggregate)
                .expect_err("negative cooldown")
                .to_string()
                .contains("cooldown seconds")
        );
    }
}
