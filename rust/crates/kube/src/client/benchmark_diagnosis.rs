// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Benchmark-metric detectors over an `AIPerfJob`'s `.status`.
//!
//! Pure functions over the raw CR status: no Kubernetes client, no I/O. They
//! name the problems pod-level inspection cannot see — a job that is Pending
//! or Running but silent, a high request error rate, a tail-latency outlier —
//! plus the failure facts a job that never produced metrics still carries
//! (`status.error`, `DatasetReady=False`). Thresholds are the
//! `AIPERF_K8S_DIAGNOSIS_*` controls in [`DiagnosisSettings`].

use serde_json::{Map, Value, json};

use crate::operator::config::DiagnosisSettings;
use crate::operator::handlers::reconcile::results_flags::{
    error_rate_from_metrics, format_error_counts,
};

/// One benchmark-metric problem detected on an `AIPerfJob`.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkFinding {
    /// Stable identifier, for example `high_error_rate`.
    pub id: &'static str,
    /// One of `info`, `warning`, `critical`.
    pub severity: &'static str,
    /// Short human-readable headline.
    pub title: String,
    /// The measurement that triggered the finding.
    pub detail: String,
    /// Why the operator should care.
    pub impact: &'static str,
    /// The next action to take.
    pub suggested_fix: &'static str,
}

impl BenchmarkFinding {
    /// The finding as a JSON object (`id`, `severity`, `title`, `detail`,
    /// `impact`, `suggested_fix`).
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "impact": self.impact,
            "suggested_fix": self.suggested_fix,
        })
    }
}

fn live_metrics(status: &Value) -> Map<String, Value> {
    status
        .get("liveMetrics")
        .and_then(|live| live.get("metrics"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

fn metric_stat(metrics: &Map<String, Value>, key: &str, stat: &str) -> f64 {
    metrics
        .get(key)
        .and_then(Value::as_object)
        .and_then(|entry| entry.get(stat))
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
        .unwrap_or(0.0)
}

fn requests_completed(status: &Value) -> i64 {
    status
        .get("phases")
        .and_then(Value::as_object)
        .map(|phases| {
            phases
                .values()
                .filter_map(|phase| phase.get("requestsCompleted").and_then(Value::as_i64))
                .sum()
        })
        .unwrap_or(0)
}

fn check_stalled(
    status: &Value,
    elapsed_seconds: f64,
    settings: &DiagnosisSettings,
    findings: &mut Vec<BenchmarkFinding>,
) {
    let phase = status.get("phase").and_then(Value::as_str);
    if phase == Some("Pending") && elapsed_seconds > settings.stalled_pending_threshold_seconds {
        findings.push(BenchmarkFinding {
            id: "stalled_pending",
            severity: "warning",
            title: "Job stuck in Pending".to_owned(),
            detail: format!(
                "Pending for {elapsed_seconds:.0}s (threshold: {:.0}s)",
                settings.stalled_pending_threshold_seconds
            ),
            impact: "Benchmark has not started; may be waiting for resources",
            suggested_fix: "Check node resources and pod scheduling events",
        });
        return;
    }
    if phase != Some("Running") || elapsed_seconds <= settings.stalled_running_threshold_seconds {
        return;
    }
    // Throughput alone can read 0.0 between liveMetrics windows on a healthy
    // run, so a Running job is only stalled with no completed requests either.
    let throughput = metric_stat(&live_metrics(status), "request_throughput", "avg");
    if throughput > 0.0 || requests_completed(status) > 0 {
        return;
    }
    findings.push(BenchmarkFinding {
        id: "stalled_running",
        severity: "warning",
        title: "Benchmark appears stalled".to_owned(),
        detail: format!("Running for {elapsed_seconds:.0}s with no progress"),
        impact: "No forward progress detected",
        suggested_fix: "Check endpoint health and worker pod logs",
    });
}

fn check_error_rate(
    status: &Value,
    settings: &DiagnosisSettings,
    findings: &mut Vec<BenchmarkFinding>,
) {
    let (rate, errors, completed) = error_rate_from_metrics(&live_metrics(status));
    let Some(rate) = rate.filter(|rate| *rate > settings.high_error_rate_threshold) else {
        return;
    };
    findings.push(BenchmarkFinding {
        id: "high_error_rate",
        severity: "warning",
        title: "High request error rate".to_owned(),
        detail: format!(
            "Error rate: {:.1}%{}",
            rate * 100.0,
            format_error_counts(errors, completed)
        ),
        impact: "Benchmark results may be unreliable due to errors",
        suggested_fix: "Check endpoint capacity and error responses in logs",
    });
}

fn check_tail_latency(
    status: &Value,
    settings: &DiagnosisSettings,
    findings: &mut Vec<BenchmarkFinding>,
) {
    let metrics = live_metrics(status);
    let average = metric_stat(&metrics, "request_latency", "avg");
    let p99 = metric_stat(&metrics, "request_latency", "p99");
    let multiplier = settings.high_latency_p99_multiplier;
    if average <= 0.0 || p99 <= 0.0 || p99 <= multiplier * average {
        return;
    }
    findings.push(BenchmarkFinding {
        id: "high_latency",
        severity: "warning",
        title: "High tail latency".to_owned(),
        detail: format!("p99 ({p99:.0}ms) is >{multiplier:.0}x avg ({average:.0}ms)"),
        impact: "Latency outliers may indicate endpoint instability",
        suggested_fix: "Check endpoint load and consider reducing concurrency",
    });
}

/// Surface `status.error` and a `DatasetReady=False` condition as findings.
///
/// A job that failed before it produced metrics trips none of the metric
/// detectors, so without these the report shows nothing about why. A dataset
/// failure sets both to the same text; it is then reported once, as the
/// dataset finding.
#[must_use]
pub fn diagnose_job_failure(status: &Value) -> Vec<BenchmarkFinding> {
    let dataset_findings: Vec<BenchmarkFinding> = status
        .get("conditions")
        .and_then(Value::as_array)
        .map(|conditions| {
            conditions
                .iter()
                .filter(|condition| {
                    condition.get("type").and_then(Value::as_str) == Some("DatasetReady")
                        && condition.get("status").and_then(Value::as_str) == Some("False")
                })
                .map(|condition| BenchmarkFinding {
                    id: "dataset_unavailable",
                    severity: "critical",
                    title: format!(
                        "DatasetReady=False ({})",
                        condition
                            .get("reason")
                            .and_then(Value::as_str)
                            .filter(|reason| !reason.is_empty())
                            .unwrap_or("no reason")
                    ),
                    detail: condition
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    impact: if condition["reason"] == "RemoteDatasetPreflightFailed" {
                        "Remote dataset preflight failed before this attempt created controller/worker-group workloads."
                    } else { "The dataset could not be made ready for the benchmark." },
                    suggested_fix: "Fix the dataset source or credentials the message names, then submit the job again.",
                })
                .collect()
        })
        .unwrap_or_default();
    let mut findings = Vec::new();
    if let Some(error) = status
        .get("error")
        .and_then(Value::as_str)
        .filter(|error| !error.is_empty())
        && dataset_findings
            .iter()
            .all(|finding| finding.detail != error)
    {
        findings.push(BenchmarkFinding {
            id: "job_error",
            severity: "critical",
            title: "Job error (status.error)".to_owned(),
            detail: error.to_owned(),
            impact: "The operator stopped the job for this reason.",
            suggested_fix: "Fix the cause the message names, then submit the job again.",
        });
    }
    findings.extend(dataset_findings);
    findings
}

/// Run every benchmark-metric detector over an `AIPerfJob` `.status`.
///
/// `elapsed_seconds` is the time since the job started and drives the stall
/// detectors; pass `0.0` to skip them. An empty result means nothing tripped,
/// which is not the same as healthy: pod-level problems are reported by the
/// pod classification.
#[must_use]
pub fn diagnose_benchmark(
    status: &Value,
    elapsed_seconds: f64,
    settings: &DiagnosisSettings,
) -> Vec<BenchmarkFinding> {
    let mut findings = Vec::new();
    check_stalled(status, elapsed_seconds, settings, &mut findings);
    check_error_rate(status, settings, &mut findings);
    check_tail_latency(status, settings, &mut findings);
    findings
}

/// Every finding for one job status: the failure facts, then the metric
/// detectors, in that order.
#[must_use]
pub fn diagnose(
    status: &Value,
    elapsed_seconds: f64,
    settings: &DiagnosisSettings,
) -> Vec<BenchmarkFinding> {
    let mut findings = diagnose_job_failure(status);
    findings.extend(diagnose_benchmark(status, elapsed_seconds, settings));
    findings
}

/// Seconds since `status.startTime` (RFC 3339) at `now`, or `0.0` when the
/// start time is absent or unparsable so the stall detectors stay quiet.
#[must_use]
pub fn elapsed_seconds_since_start(status: &Value, now: chrono::DateTime<chrono::Utc>) -> f64 {
    status
        .get("startTime")
        .and_then(Value::as_str)
        .and_then(|start| chrono::DateTime::parse_from_rfc3339(start).ok())
        .map(|start| {
            (now - start.with_timezone(&chrono::Utc))
                .to_std()
                .map_or(0.0, |elapsed| elapsed.as_secs_f64())
        })
        .unwrap_or(0.0)
}
