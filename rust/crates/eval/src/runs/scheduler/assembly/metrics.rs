// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protected suite metrics reduced from persisted request records, never from
//! the trajectory's zero-filled usage counters. Missing usage stays unknown.

use std::collections::BTreeMap;
use std::path::Path;

use aiperf_core::model::metrics::{
    AccumulatorSummary, MetricResult, MetricResultData, linear_distribution,
};
use aiperf_core::model::report::metric_tag::MetricTagId;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::runs::scheduler::trial_worker::for_each_line;

/// Accounting coverage attached to the native profile summary as `eval`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileMetrics {
    /// Version of this additive accounting projection.
    pub schema: String,
    /// Request records retained from finished, journaled trials.
    pub calls: u64,
    /// Records with a terminal error (including cancellation).
    pub failed_calls: u64,
    /// Retried calls explicitly linked by `retry_of`; a known lower bound.
    pub linked_retry_calls: u64,
    /// Finished trials contributing records, including empty record files.
    pub trials_with_records: u64,
    /// Finished trials without a records artifact.
    pub trials_missing_records: u64,
    /// Mean retained calls over trials with a records artifact.
    pub calls_per_trial: Option<f64>,
    /// Recorded token fields, with unknown totals when any call lacks a field.
    pub usage: BTreeMap<String, UsageCoverage>,
    /// Timing source, not a quiet-window or overhead certification.
    pub timing: String,
    /// Retention/accounting limitations, always disclosed even after a clean close.
    pub limitations: Vec<String>,
}

/// A token field's retained sum and absence coverage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageCoverage {
    /// Complete total only if every retained call reported this field.
    pub total: Option<f64>,
    /// Sum over reported fields only; `None` when nothing was reported.
    pub known_total: Option<f64>,
    /// Number of retained calls missing this field.
    pub unknown_calls: u64,
}

/// A reducer over canonical per-record metric values in their display units.
#[derive(Default)]
struct RecordMetrics {
    values: BTreeMap<String, Vec<f64>>,
    calls: u64,
    failed_calls: u64,
    linked_retry_calls: u64,
}

const TAGS: [&str; 7] = [
    "request_latency",
    "time_to_first_token",
    "inter_token_latency",
    "input_sequence_length",
    "output_sequence_length",
    "usage_prompt_tokens",
    "usage_completion_tokens",
];
const CACHED_TOKENS: &str = "usage_prompt_cache_read_tokens";

impl RecordMetrics {
    fn push(&mut self, row: &Value) -> Result<(), String> {
        let object = row.as_object().ok_or("a metrics record is not an object")?;
        let metrics = object
            .get("metrics")
            .and_then(Value::as_object)
            .ok_or("a metrics record has no metrics object")?;
        self.calls += 1;
        if object.get("error").is_some_and(|error| !error.is_null()) {
            self.failed_calls += 1;
        }
        if object.get("retry_of").is_some_and(|link| !link.is_null()) {
            self.linked_retry_calls += 1;
        }
        for name in TAGS.into_iter().chain([CACHED_TOKENS]) {
            let Some(metric) = metrics.get(name) else {
                continue;
            };
            let Some(value) = metric.get("value").and_then(Value::as_f64) else {
                if metric.get("value") == Some(&Value::Null) {
                    continue;
                }
                return Err(format!("invalid numeric metric {name}"));
            };
            if !value.is_finite() || value < 0.0 {
                return Err(format!("invalid finite nonnegative metric {name}"));
            }
            let tag = MetricTagId::resolve(name).ok_or("unknown standard metric")?;
            let unit = MetricResult::finite(tag, 0.0).unit;
            if metric.get("unit").and_then(Value::as_str) != Some(unit.as_str()) {
                return Err(format!("unexpected display unit for {name}"));
            }
            self.values.entry(name.to_owned()).or_default().push(value);
        }
        Ok(())
    }

    fn finish(
        self,
        present: u64,
        missing: u64,
    ) -> Result<(AccumulatorSummary, ProfileMetrics), String> {
        let mut summary = AccumulatorSummary::new();
        let mut usage = BTreeMap::new();
        for name in [
            "usage_prompt_tokens",
            "usage_completion_tokens",
            CACHED_TOKENS,
        ] {
            let values = self.values.get(name);
            let count = values.map_or(0, Vec::len) as u64;
            let sum = values.map(|values| values.iter().sum::<f64>());
            if sum.is_some_and(|sum| !sum.is_finite()) {
                return Err("usage total overflow".to_owned());
            }
            usage.insert(
                name.to_owned(),
                UsageCoverage {
                    total: if count == self.calls && count != 0 {
                        sum
                    } else {
                        None
                    },
                    known_total: sum,
                    unknown_calls: self.calls - count,
                },
            );
        }
        for (name, values) in self.values {
            let sum = values.iter().sum();
            if let Some(stats) = linear_distribution(&name, values, sum, 0) {
                let tag = MetricTagId::resolve(&name).ok_or("unknown standard metric")?;
                // Persisted record metrics are already in display units. Use
                // the shared distribution kernel without converting them twice.
                let mut result = MetricResult::finite(tag, 0.0);
                result.data = MetricResultData::Distribution(stats);
                summary.insert_result(result);
            }
        }
        // `request_count` is the oracle's `Sum(Valid Requests)`: a call with a
        // terminal error belongs to `error_request_count`, never to the valid
        // population. Counting retained calls here would make every rate and
        // ratio derived from `request_count` include failed calls.
        summary.insert_finite(
            MetricTagId::RequestCount,
            self.calls.saturating_sub(self.failed_calls) as f64,
        );
        summary.insert_finite(MetricTagId::ErrorRequestCount, self.failed_calls as f64);
        Ok((summary, ProfileMetrics {
            schema: "aiperf.eval.metrics/1".to_owned(),
            calls: self.calls,
            failed_calls: self.failed_calls,
            linked_retry_calls: self.linked_retry_calls,
            trials_with_records: present,
            trials_missing_records: missing,
            calls_per_trial: (present != 0).then(|| self.calls as f64 / present as f64),
            usage,
            timing: "client plane at run concurrency; co-tenancy unmeasured; per-call ITL means, not pooled token gaps".to_owned(),
            limitations: vec![
                "usage absent from records is unknown, never free inference".to_owned(),
                "trajectory usage counters are known-only/incomplete".to_owned(),
                "crash billing is incomplete: unjournaled or unpublished calls may be missing; no dollar cost".to_owned(),
                "linked retries are a retained-record lower bound, not a complete billing ledger".to_owned(),
            ],
        }))
    }
}

/// Writes one profile's derived metrics from its assembled records. The native
/// exporter writes only inside a fresh staging directory; publication replaces
/// the Protected artifact atomically and never follows a destination symlink.
pub(crate) fn write_profile_metrics(
    run_dir: &Path,
    profile: &str,
    present: u64,
    missing: u64,
) -> Result<(), String> {
    let records = run_dir.join("records").join(format!("{profile}.jsonl"));
    let mut reducer = RecordMetrics::default();
    for_each_line(&records, |line| {
        let row: Value = serde_json::from_slice(line).map_err(|error| error.to_string())?;
        reducer.push(&row)
    })?;
    let (summary, coverage) = reducer.finish(present, missing)?;
    let staging = tempfile::tempdir_in(run_dir).map_err(|error| error.to_string())?;
    aiperf_engine::phase::agent::model_call_replay::write_replay_summary(
        &summary,
        None,
        staging.path(),
        "profile",
    )
    .map_err(|error| error.to_string())?;
    let mut value: Value = serde_json::from_slice(
        &std::fs::read(staging.path().join("profile.json")).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    // The replay exporter has no suite completion or cancellation context.
    // Its default native-run status is not evidence about retained coverage.
    let object = value
        .as_object_mut()
        .ok_or("native summary is not an object")?;
    for field in [
        "is_complete",
        "was_cancelled",
        "incomplete_reason",
        "error_summary",
    ] {
        object.remove(field);
    }
    value["eval"] = serde_json::to_value(coverage).map_err(|error| error.to_string())?;
    let bytes = serde_json::to_vec_pretty(&value).map_err(|error| error.to_string())?;
    let directory = run_dir.join("metrics");
    match std::fs::create_dir(&directory) {
        Ok(()) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))
                    .map_err(|error| error.to_string())?;
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let metadata =
                std::fs::symlink_metadata(&directory).map_err(|error| error.to_string())?;
            if !metadata.is_dir() || metadata.file_type().is_symlink() {
                return Err("metrics destination is not a real directory".to_owned());
            }
        }
        Err(error) => return Err(error.to_string()),
    }
    super::replace_file(&directory.join(format!("{profile}.json")), |file| {
        std::io::Write::write_all(file, &bytes)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(prompt: Option<f64>) -> Value {
        let mut row = serde_json::json!({"error": null, "metrics": {
            "request_latency": {"value": 20.0, "unit": "ms"},
            "time_to_first_token": {"value": 5.0, "unit": "ms"},
            "inter_token_latency": {"value": 2.0, "unit": "ms"},
        }});
        if let Some(prompt) = prompt {
            row["metrics"]["usage_prompt_tokens"] =
                serde_json::json!({"value": prompt, "unit": "tokens"});
        }
        row
    }

    #[test]
    fn mock_metrics_preserve_unknown_and_reported_zero() {
        let mut reducer = RecordMetrics::default();
        reducer.push(&row(Some(0.0))).unwrap();
        let mut second = row(None);
        second["metrics"]["request_latency"]["value"] = serde_json::json!(40.0);
        reducer.push(&second).unwrap();
        let (summary, coverage) = reducer.finish(2, 1).unwrap();
        assert_eq!(coverage.calls, 2);
        assert_eq!(coverage.calls_per_trial, Some(1.0));
        let prompt = &coverage.usage["usage_prompt_tokens"];
        assert_eq!(prompt.total, None);
        assert_eq!(prompt.known_total, Some(0.0));
        assert_eq!(prompt.unknown_calls, 1);
        assert_eq!(coverage.usage[CACHED_TOKENS].known_total, None);
        let latency = summary
            .result(MetricTagId::RequestLatency)
            .unwrap()
            .distribution()
            .unwrap();
        assert_eq!(latency.percentiles[&50].as_f64(), Some(30.0));
        assert_eq!(latency.percentiles[&90].as_f64(), Some(38.0));
    }

    /// `request_count` is the oracle's valid-request counter
    /// (`Sum(Valid Requests)`), so a retained call with a terminal error is
    /// counted by `error_request_count` only. `calls`/`failed_calls` still
    /// describe the retained population for coverage accounting.
    #[test]
    fn request_count_excludes_failed_calls() {
        let mut reducer = RecordMetrics::default();
        reducer.push(&row(None)).unwrap();
        let mut failed = row(None);
        failed["error"] = serde_json::json!("provider returned 500");
        reducer.push(&failed).unwrap();
        let (summary, coverage) = reducer.finish(1, 0).unwrap();
        assert_eq!(coverage.calls, 2);
        assert_eq!(coverage.failed_calls, 1);
        // The reducer inserts the raw counters; derived rates are computed by
        // the exporter, not by this summary.
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(1.0));
        assert_eq!(
            summary.finite_value(MetricTagId::ErrorRequestCount),
            Some(1.0)
        );
    }

    #[test]
    fn empty_metrics_do_not_invent_token_usage() {
        let (_, coverage) = RecordMetrics::default().finish(0, 1).unwrap();
        assert_eq!(coverage.calls_per_trial, None);
        assert!(
            coverage
                .usage
                .values()
                .all(|usage| usage.total.is_none() && usage.known_total.is_none())
        );
    }

    #[test]
    fn empty_record_metrics_are_unknown_but_missing_map_refuses() {
        let mut reducer = RecordMetrics::default();
        reducer.push(&serde_json::json!({"metrics": {}})).unwrap();
        let (_, coverage) = reducer.finish(1, 0).unwrap();
        assert_eq!(coverage.calls, 1);
        assert!(coverage.usage.values().all(|usage| {
            usage.total.is_none() && usage.known_total.is_none() && usage.unknown_calls == 1
        }));
        for row in [serde_json::json!({}), serde_json::json!({"metrics": null})] {
            assert!(RecordMetrics::default().push(&row).is_err());
        }
    }

    #[test]
    fn missing_records_do_not_claim_complete_native_run() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("records")).unwrap();
        std::fs::write(
            dir.path().join("records/default.jsonl"),
            format!("{}\n", row(Some(12.0))),
        )
        .unwrap();
        write_profile_metrics(dir.path(), "default", 1, 1).unwrap();
        let value: Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("metrics/default.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(value["eval"]["trials_with_records"], 1);
        assert_eq!(value["eval"]["trials_missing_records"], 1);
        assert_eq!(value["eval"]["usage"]["usage_prompt_tokens"]["total"], 12.0);
        assert_eq!(value["time_to_first_token"]["p50"], 5.0);
        for field in [
            "is_complete",
            "was_cancelled",
            "incomplete_reason",
            "error_summary",
        ] {
            assert!(value.get(field).is_none(), "inapplicable status: {field}");
        }
    }

    #[test]
    fn retained_errors_retries_and_null_usage_are_published_honestly() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("records")).unwrap();
        let mut failed = row(None);
        failed["error"] = serde_json::json!({"type": "NativeRequestError", "code": 500});
        failed["retry_of"] = serde_json::json!("previous-call");
        failed["metrics"]["usage_prompt_tokens"] =
            serde_json::json!({"value": null, "unit": "tokens"});
        std::fs::write(
            dir.path().join("records/default.jsonl"),
            format!("{}\n{failed}\n", row(Some(0.0))),
        )
        .unwrap();
        write_profile_metrics(dir.path(), "default", 2, 1).unwrap();
        let value: Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("metrics/default.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(value["eval"]["calls"], 2);
        assert_eq!(value["eval"]["failed_calls"], 1);
        assert_eq!(value["eval"]["linked_retry_calls"], 1);
        assert_eq!(value["error_request_count"]["avg"], 1.0);
        assert!(value.get("error_summary").is_none());
        let usage = &value["eval"]["usage"]["usage_prompt_tokens"];
        assert!(usage["total"].is_null());
        assert_eq!(usage["known_total"], 0.0);
        assert_eq!(usage["unknown_calls"], 1);
        assert_eq!(value["usage_prompt_tokens"]["count"], 1);
        assert!(value["eval"]["limitations"].as_array().unwrap().iter().any(|label| {
            label == "linked retries are a retained-record lower bound, not a complete billing ledger"
        }));
    }

    #[test]
    fn metrics_publish_native_export_and_coverage() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("records")).unwrap();
        std::fs::write(
            dir.path().join("records/default.jsonl"),
            format!("{}\n", row(Some(12.0))),
        )
        .unwrap();
        write_profile_metrics(dir.path(), "default", 1, 0).unwrap();
        let bytes = std::fs::read(dir.path().join("metrics/default.json")).unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["time_to_first_token"]["p50"], 5.0);
        assert_eq!(value["eval"]["usage"]["usage_prompt_tokens"]["total"], 12.0);
        assert!(value["eval"]["usage"][CACHED_TOKENS]["total"].is_null());
        write_profile_metrics(dir.path(), "default", 1, 0).unwrap();
        assert_eq!(
            bytes,
            std::fs::read(dir.path().join("metrics/default.json")).unwrap()
        );
    }
}
