// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

#[cfg(feature = "mlflow")]
use crate::capture::execute::mlflow_stream::NativeMlflowLiveRun;
#[cfg(feature = "mlflow")]
use aiperf_core::clock::Clock;
#[cfg(feature = "mlflow")]
use aiperf_core::model::report::export_config::MlflowExportConfig;
#[cfg(feature = "mlflow")]
use aiperf_test_support::env_guard::EnvVarRestore;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::kernel::prepared_run::PreparedReportCommit;
use aiperf_core::model::exchange::measure::{ErrorDetails, ErrorKind};
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::metrics::ingest::RecordIngest;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportCounterStats;
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::protocol::runner_v2::RunDiagnosticArtifactV2;
#[cfg(feature = "streaming")]
use aiperf_workloads::streaming::{
    budget::{BudgetLimits, StreamingResourceBudget},
    reliability::{
        PreparedStreamingIssuePolicy, StreamingIssueClass, StreamingIssueComponentId,
        StreamingIssueDisposition, StreamingIssueScopeKind, StreamingIssueThresholdRule,
    },
};

/// Pins the existing terminal-failure serialization boundary used by the
/// coordinator's Err branch, not execution of that branch itself.
#[test]
fn execution_failed_terminal_redacts_phase_error_chain() {
    let error = anyhow::anyhow!("permission denied; api_key=terminal-secret")
        .context("phase warmup artifact export failed");
    let result = terminal_failure(
        "native".into(),
        None,
        FailureStageV2::Execution,
        "execution_failed",
        format!("{error:#}"),
        1,
        &Sequencer::default(),
    );
    let ResponseV2::Terminal(terminal) = result.response else {
        panic!("expected terminal failure");
    };
    assert_eq!(terminal.errors[0].code, "execution_failed");
    let message = &terminal.errors[0].message;
    assert!(message.contains("phase warmup artifact export failed"));
    assert!(message.contains("permission denied"));
    assert!(!message.contains("terminal-secret"));
    assert_eq!(message, &redact_diagnostic(format!("{error:#}")));
    let wire = serde_json::to_string(&terminal).unwrap();
    assert!(!wire.contains("terminal-secret"));
}

/// An operator cancellation outranks the plan-fidelity gate and the request
/// tally, but not an operational failure.
///
/// This is the decision behind the contract "a cancelled run ends
/// `cancelled` with exit 130 even when the gate would fail". It pins the
/// decision itself; the exit code the decision selects is pinned separately
/// by the SIGINT end-to-end suites, which assert 130 on the wire.
#[test]
fn cancellation_supersedes_the_gate_but_not_an_operational_failure() {
    use aiperf_core::model::report::report_view::RequestOutcomeFailure;

    let gate = RequestOutcomeFailure::new(
        aiperf_core::model::report::report_view::PLAN_FIDELITY_GATE_FAILED,
        "the plan-fidelity gate failed",
    );
    let tally = RequestOutcomeFailure::new("no_requests_completed", "no requests completed");
    let cancelled =
        RequestOutcomeFailure::new("all_requests_cancelled", "all requests were cancelled");
    let all_failed = RequestOutcomeFailure::new("all_requests_failed", "all requests failed");
    let all_failed_or_cancelled = RequestOutcomeFailure::new(
        "all_requests_failed_or_cancelled",
        "all requests failed or were cancelled",
    );
    let operational = RequestOutcomeFailure::new("execution_failed", "the engine failed");

    // Superseded: the plan-fidelity gate and every request-tally verdict.
    for failure in [
        &gate,
        &tally,
        &cancelled,
        &all_failed,
        &all_failed_or_cancelled,
    ] {
        assert!(
            cancellation_supersedes_outcome_failure(true, false, Some(failure)),
            "{} must be superseded by the cancellation",
            failure.code
        );
    }

    // A cancelled run that recorded no failure at all still ends cancelled.
    assert!(cancellation_supersedes_outcome_failure(true, false, None));

    // Not superseded: a real fault, and a profile-coverage failure.
    assert!(!cancellation_supersedes_outcome_failure(
        true,
        false,
        Some(&operational)
    ));
    assert!(!cancellation_supersedes_outcome_failure(
        true,
        true,
        Some(&gate)
    ));

    // Not cancelled: nothing is superseded, whatever the failure.
    assert!(!cancellation_supersedes_outcome_failure(
        false,
        false,
        Some(&gate)
    ));
    assert!(!cancellation_supersedes_outcome_failure(false, false, None));
}

#[test]
fn empty_and_zero_success_tallies_skip_the_oracle_result_exports() {
    use aiperf_core::model::report::report_view::RequestOutcomeFailure;
    let failure = |code| RequestOutcomeFailure::new(code, "tally");

    // The oracle returns before ExporterManager for an empty profiling list
    // and for every zero-success error tally, policy cancellations included.
    for code in [
        "no_requests_completed",
        "all_requests_cancelled",
        "all_requests_failed",
        "all_requests_failed_or_cancelled",
    ] {
        assert!(failure(code).skips_oracle_result_export(), "{code}");
    }
    // Operational and coverage failures do not prove an empty or all-failed
    // result tally, so they retain the ordinary exporter path.
    for code in [
        "profile_metric_coverage_validation_failed",
        "failed_request_threshold",
    ] {
        assert!(!failure(code).skips_oracle_result_export(), "{code}");
    }
}

#[test]
fn merge_restored_secret_provenance_unions_into_every_profile_config() {
    fn profile(id: &str) -> ValidatedEndpointProfileV2 {
        ValidatedEndpointProfileV2 {
            profile_id: id.to_string(),
            endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            config: aiperf_core::endpoints::RawEndpointConfig::default(),
            connection_reuse:
                aiperf_core::model::exchange::measure::ConnectionReuseStrategy::default(),
            client: aiperf_core::transport_http_wire::config::ClientConfig::default(),
            session_header: None,
        }
    }
    let canary = "restored-tenant-canary-coordinator-0001";
    let restored = aiperf_core::model::exchange::redact::SecretValues::new([canary.to_string()]);
    let mut profiles = vec![profile("default"), profile("secondary")];

    merge_restored_secret_provenance(&mut profiles, &restored);

    for profile in &profiles {
        assert!(profile.config.secret_values().contains_text(canary));
        // The redacted config debug surface never prints the value.
        assert!(!format!("{:?}", profile.config).contains(canary));
    }
    // An empty carrier leaves every profile's provenance untouched.
    let mut untouched = vec![profile("default")];
    merge_restored_secret_provenance(
        &mut untouched,
        &aiperf_core::model::exchange::redact::SecretValues::default(),
    );
    assert!(!untouched[0].config.secret_values().contains_text(canary));
    assert!(untouched[0].config.restored_secret_values.is_empty());
}

#[derive(Debug)]
struct TrackingCommit {
    calls: Arc<AtomicUsize>,
    fail: bool,
}

impl PreparedReportCommit for TrackingCommit {
    fn commit(self: Box<Self>) -> Result<()> {
        let previous = self.calls.fetch_add(1, Ordering::SeqCst);
        ensure!(
            previous == 0,
            "report commit hook was invoked more than once"
        );
        ensure!(!self.fail, "fixture report commit failure");
        Ok(())
    }
}

fn run_metadata() -> ReportRunMetadata {
    ReportRunMetadata::new(
        format!("blake3:{}", "a".repeat(64)),
        "http",
        "evaluation",
        Vec::new(),
        vec![
            aiperf_core::model::report::report_output::ReportEndpointProfileIdentity::new(
                "default", "chat",
            )
            .unwrap(),
        ],
    )
    .unwrap()
}

fn outcome(calls: Arc<AtomicUsize>, fail: bool) -> PreparedRunOutcome {
    PreparedRunOutcome {
        native_report: aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        ),
        resolved_sessions: BTreeMap::new(),
        report_facts: aiperf_core::model::report::report_output::ReportPairRunFacts::new(),
        recorded_replay_complete: None,
        run_metadata: BTreeMap::from([("fixture".to_owned(), "durable".to_owned())]),
        report_commit: Some(Box::new(TrackingCommit { calls, fail })),
        deferred_execution_failure: None,
    }
}

/// A bare-minimum [`PreparedRunOutcome`] for [`classify_run_outcome`] tests:
/// no report commit, a fresh empty report, and no run metadata — only the
/// `metrics`/`errors` fields the classifier reads are stamped on afterward.
fn classify_fixture() -> PreparedRunOutcome {
    PreparedRunOutcome {
        native_report: aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        ),
        resolved_sessions: BTreeMap::new(),
        report_facts: aiperf_core::model::report::report_output::ReportPairRunFacts::new(),
        recorded_replay_complete: None,
        run_metadata: BTreeMap::new(),
        report_commit: None,
        deferred_execution_failure: None,
    }
}

/// Build the ordinary report through the production accumulator and native
/// `report_inference_series` writer. The error-group projection is the same
/// `(code, type, message)` map the distributed store partition ships.
fn native_failure_fixture(failures: usize, cancellations: usize) -> PreparedRunOutcome {
    let mut accumulator = aiperf_results::metrics::MetricsAccumulator::new();
    for index in 0..failures + cancellations {
        let start = index as i64 * 20 + 1;
        let mut record = RecordIngest::minimal(start, start + 10, Phase::Profiling);
        record.dimensions.model = Some("fixture-model".to_owned());
        if index < failures {
            record.errored = true;
            record.error_details = Some(ErrorDetails::from_exception_parts(
                ErrorKind::Other,
                "ConnectionError",
                "ConnectionError('fake transport failure')",
                None,
                vec!["ConnectionError".to_owned()],
            ));
        } else {
            record.canceled = true;
        }
        accumulator.process_record(&record);
    }
    let summary = accumulator.summarize();
    let mut outcome = classify_fixture();
    outcome.native_report = aiperf_core::model::metrics::NativeReport::new(&summary, None);
    outcome.native_report.errors = accumulator
        .error_summary()
        .iter()
        .map(|((code, error_type, message), entry)| ReportError {
            projection_parts: Vec::new(),
            code: *code,
            error_type: error_type.clone(),
            message: message.clone(),
            cause: entry.cause.clone(),
            cause_chain: entry.cause_chain.clone(),
            count: entry.count,
        })
        .collect();

    // Native construction always prepends exactly one unlabeled aggregate.
    // Empty/NoAggregate/Ambiguous shapes below model a degraded distributed or
    // deserialized report, not something this writer can emit.
    for entry in outcome.native_report.metrics.values() {
        assert!(!entry.series.is_empty(), "native writer emitted no series");
        assert_eq!(
            entry
                .series
                .iter()
                .filter(|series| series.labels.is_none())
                .count(),
            1,
            "native writer must emit exactly one unlabeled aggregate"
        );
    }
    outcome
}

/// Execute the coordinator's actual report-transaction classification path.
fn commit_for_outcome_classification(
    outcome: PreparedRunOutcome,
    case: &str,
) -> crate::runtime::registry::PreparedRunCommit {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    let committed = transaction
        .commit_authoritative(outcome)
        .unwrap_or_else(|error| panic!("{case}: coordinator commit failed: {error:#}"));
    assert!(report_path.is_file(), "{case}: report was not committed");
    committed
}

/// A `Counter`-shaped metric entry with one unlabeled series totalling
/// `total`, matching how `request_count`/`error_request_count` are shaped
/// in a real native report.
fn counter_metric(total: f64) -> MetricEntry {
    MetricEntry {
        metric_type: "counter",
        unit: String::new(),
        group: "requests",
        higher_is_better: true,
        series: vec![MetricSeries {
            labels: None,
            endpoint_url: None,
            stats: ReportStats::Counter(ReportCounterStats {
                total: ReportValue::Finite(total),
                rate: None,
                rate_avg: None,
                rate_min: None,
                rate_max: None,
                rate_std: None,
            }),
            timeslices: Vec::new(),
        }],
    }
}

fn grouped_error(error_type: &str, count: usize) -> ReportError {
    ReportError {
        projection_parts: Vec::new(),
        code: None,
        error_type: error_type.to_owned(),
        message: error_type.to_owned(),
        cause: None,
        cause_chain: None,
        count,
    }
}

#[test]
fn classify_run_outcome_is_none_for_at_least_one_success() {
    let mut outcome = classify_fixture();
    outcome
        .native_report
        .metrics
        .insert("request_count".to_owned(), counter_metric(3.0));
    outcome
        .native_report
        .metrics
        .insert("error_request_count".to_owned(), counter_metric(2.0));

    assert!(
        classify_request_outcome(&outcome.native_report, Path::new("aiperf-v2.json")).is_none()
    );
}

/// `counter_total` must select the aggregate series, not sum every
/// series in the entry -- a report with an unlabeled aggregate plus a
/// same-total labeled breakdown (as `report_inference_series` always
/// shapes) must classify identically to one with only the aggregate.
/// Doubling `error_request_count` here would make `errors` (total minus
/// the cancellation-list count) go from 0 to 5, misclassifying an
/// all-cancelled run as `all_requests_failed_or_cancelled`.
#[test]
fn classify_run_outcome_ignores_labeled_breakdown_series() {
    let outcome = native_failure_fixture(0, 5);
    assert!(
        outcome.native_report.metrics["error_request_count"]
            .series
            .len()
            > 1,
        "the production writer must supply aggregate and labeled breakdown series"
    );
    let committed = commit_for_outcome_classification(outcome, "labeled breakdown series");
    let failure = committed
        .run_outcome_failure
        .expect("all-cancelled run with a labeled breakdown series must still fail");
    assert_eq!(
        failure.code, "all_requests_cancelled",
        "doubled error_request_count must not leak into the failed-vs-cancelled split"
    );
}

/// A duration-bounded phase that ends before any request completes cancels
/// every in-flight request without ever recording it: neither
/// `request_count` nor `error_request_count` reaches the report. This must
/// fail, not silently pass through.
#[test]
fn classify_run_outcome_flags_zero_requests_recorded() {
    let outcome = classify_fixture();

    let failure = classify_request_outcome(&outcome.native_report, Path::new("aiperf-v2.json"))
        .expect("zero recorded requests must fail");
    assert_eq!(failure.code, "no_requests_completed");
}

#[test]
fn classify_run_outcome_preserves_failures_without_readable_counter() {
    for counter_shape in [
        "production",
        "absent",
        "readable_zero",
        "negative",
        "empty",
        "no_aggregate",
        "ambiguous",
        "non_finite",
        "non_finite_payload",
        "absent_value",
    ] {
        for cancellations in [0, 3] {
            let case = format!("{counter_shape} counter with {cancellations} cancellations");
            let mut outcome = native_failure_fixture(2, cancellations);
            let production_metric = outcome.native_report.metrics["error_request_count"].clone();
            assert!(
                production_metric.series.len() > 1,
                "production writer must include its labeled inference breakdown"
            );
            match counter_shape {
                "production" => {}
                "absent" => {
                    outcome.native_report.metrics.remove("error_request_count");
                }
                _ => {
                    let metric = outcome
                        .native_report
                        .metrics
                        .get_mut("error_request_count")
                        .expect("production error counter");
                    match counter_shape {
                        "readable_zero" | "negative" => {
                            let total = if counter_shape == "negative" {
                                -7.0
                            } else {
                                0.0
                            };
                            for series in &mut metric.series {
                                let ReportStats::Counter(counter) = &mut series.stats else {
                                    panic!("request errors must use counter stats");
                                };
                                counter.total = ReportValue::Finite(total);
                            }
                        }
                        "empty" => metric.series.clear(),
                        "no_aggregate" => {
                            for series in &mut metric.series {
                                series.labels = Some(BTreeMap::from([(
                                    "model".to_owned(),
                                    "degraded-peer".to_owned(),
                                )]));
                            }
                        }
                        "ambiguous" => {
                            for series in &mut metric.series {
                                series.labels = None;
                            }
                        }
                        "non_finite" => {
                            for series in &mut metric.series {
                                let ReportStats::Counter(counter) = &mut series.stats else {
                                    panic!("request errors must use counter stats");
                                };
                                // Models a series whose counter total is
                                // non-finite inside the finite variant.
                                counter.total = ReportValue::Finite(f64::NAN);
                            }
                        }
                        "non_finite_payload" => {
                            for series in &mut metric.series {
                                let ReportStats::Counter(counter) = &mut series.stats else {
                                    panic!("request errors must use counter stats");
                                };
                                // Exercise the explicit non-finite variant without
                                // making the unreadable counter readable.
                                counter.total = ReportValue::NonFinite(f64::INFINITY);
                            }
                        }
                        "absent_value" => {
                            for series in &mut metric.series {
                                let ReportStats::Counter(counter) = &mut series.stats else {
                                    panic!("request errors must use counter stats");
                                };
                                counter.total = ReportValue::Absent;
                            }
                        }
                        _ => panic!("counter shape covered by outer match"),
                    }
                }
            }

            // Every structured request error must survive the sibling tally even
            // when its numeric counter is absent, zero, negative, or unreadable.
            assert_eq!(
                aiperf_core::model::report::report_view::request_record_counts(
                    &outcome.native_report,
                ),
                (0, 2 + cancellations as u64),
                "{case}: structured groups disappeared from request_record_counts"
            );
            let committed = commit_for_outcome_classification(outcome, &case);
            let failure = committed
                .run_outcome_failure
                .unwrap_or_else(|| panic!("{case}: grouped failures must remain failures"));
            assert_eq!(
                failure.code,
                if cancellations == 0 {
                    "all_requests_failed"
                } else {
                    "all_requests_failed_or_cancelled"
                },
                "{case}"
            );
            let expected_count = if cancellations == 0 {
                "All 2 inference request(s) failed."
            } else {
                "2 request(s) failed and 3 request(s) were cancelled"
            };
            assert!(
                failure.message().contains(expected_count),
                "{case}: grouped failure count was lost: {}",
                failure.message()
            );
        }
    }
}

#[test]
fn request_record_counts_absent_zero_and_negative_controls() {
    let absent = native_failure_fixture(0, 0);
    assert_eq!(
        aiperf_core::model::report::report_view::request_record_counts(&absent.native_report),
        (0, 0),
        "absent counters and groups contribute no requests"
    );

    for (case, total) in [("readable_zero", 0.0), ("negative", -4.0)] {
        let mut outcome = native_failure_fixture(0, 1);
        outcome.native_report.errors.clear();
        let metric = outcome.native_report.metrics["error_request_count"].clone();
        let mut metric = metric;
        for series in &mut metric.series {
            let ReportStats::Counter(counter) = &mut series.stats else {
                panic!("request errors must use counter stats");
            };
            counter.total = ReportValue::Finite(total);
        }
        outcome
            .native_report
            .metrics
            .insert("error_request_count".to_owned(), metric.clone());
        outcome
            .native_report
            .metrics
            .insert("request_count".to_owned(), metric);
        assert_eq!(
            aiperf_core::model::report::report_view::request_record_counts(&outcome.native_report,),
            (0, 0),
            "{case}: negative totals clamp to zero without inventing grouped errors"
        );
    }
}

#[test]
fn request_record_counts_excludes_run_level_diagnostics() {
    for coverage_validation in [false, true] {
        let case = if coverage_validation {
            "coverage validation plus checkpoint degradation"
        } else {
            "checkpoint degradation"
        };
        let mut outcome = native_failure_fixture(1, 0);
        outcome
            .native_report
            .metrics
            .insert("request_count".to_owned(), counter_metric(2.0));
        outcome
            .native_report
            .errors
            .push(grouped_error("request_checkpoint_incomplete", 1));
        if coverage_validation {
            outcome
                .native_report
                .errors
                .push(grouped_error("ProfileMetricCoverageValidationError", 1));
        }
        assert_eq!(
            aiperf_core::model::report::report_view::request_record_counts(&outcome.native_report,),
            (2, 1),
            "{case}: run diagnostics must not become failed requests"
        );
        let committed = commit_for_outcome_classification(outcome, case);
        if coverage_validation {
            assert_eq!(
                committed.run_outcome_failure.map(|failure| failure.code),
                Some("profile_metric_coverage_validation_failed")
            );
        } else {
            assert!(committed.run_outcome_failure.is_none());
        }
    }
}

#[test]
fn coordinator_executes_zero_failures_with_cancellations_control() {
    let outcome = native_failure_fixture(0, 3);
    assert_eq!(
        aiperf_core::model::report::report_view::request_record_counts(&outcome.native_report),
        (0, 3),
        "(0, cancelled) must retain every structured cancellation"
    );
    let committed = commit_for_outcome_classification(outcome, "(0, cancelled)");
    let failure = committed
        .run_outcome_failure
        .expect("cancellation-only run must fail through the coordinator");
    assert_eq!(failure.code, "all_requests_cancelled");
    assert!(failure.message().contains("All 3 inference request(s)"));
}

#[test]
fn classify_run_outcome_flags_all_requests_failed() {
    let mut outcome = classify_fixture();
    outcome
        .native_report
        .metrics
        .insert("error_request_count".to_owned(), counter_metric(4.0));
    outcome.native_report.errors = vec![grouped_error("ConnectionError", 4)];

    let failure = classify_request_outcome(&outcome.native_report, Path::new("aiperf-v2.json"))
        .expect("all-failed run must fail");
    assert_eq!(failure.code, "all_requests_failed");
    assert!(failure.message().contains('4'));
}

#[test]
fn all_failed_primary_guidance_is_oracle_aligned_without_peer_causes() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut outcome = classify_fixture();
    outcome
        .native_report
        .metrics
        .insert("error_request_count".into(), counter_metric(10.0));
    outcome.native_report.errors = (0..4).map(|index| ReportError {
        projection_parts: Vec::new(),
        code: Some(500 + index), error_type: "HttpError".into(), count: 4 - usize::from(index),
        cause: None, cause_chain: None,
        message: format!("inference server failed https://user:credential@host.test/v1?opaque=private-query {}", "x".repeat(1000)),
    }).collect();
    std::fs::write(&report_path, "{}").unwrap();
    let failure = classify_request_outcome(&outcome.native_report, &report_path).unwrap();
    assert_eq!(failure.code, "all_requests_failed");
    assert_eq!(
        failure.message(),
        "All 10 inference request(s) failed. No successful responses were collected — check the server URL, endpoint path, and response format. See prior log output for per-request error details."
    );
    assert!(!failure.message().contains("inference server failed"));
    assert_eq!(
        outcome.native_report.errors.len(),
        4,
        "structured causes remain available"
    );
    assert!(!failure.message().contains("credential"));
    assert!(!failure.message().contains("private-query"));
    assert!(report_path.is_absolute() && report_path.is_file());
    assert!(
        !failure
            .message()
            .contains(&report_path.display().to_string())
    );
    assert!(failure.message().len() < 1500);
}

#[test]
fn trusted_failure_guidance_keeps_counts_later_causes_and_pointer_after_authorization_prose() {
    let mut outcome = classify_fixture();
    outcome
        .native_report
        .metrics
        .insert("error_request_count".into(), counter_metric(7.0));
    outcome.native_report.errors = [
        ("401 Authorization Required", 3),
        ("Authorization header is missing", 2),
        ("later cause client_secret=planted-credential", 1),
    ]
    .into_iter()
    .map(|(message, count)| ReportError {
        projection_parts: Vec::new(),
        code: Some(401),
        error_type: "HttpError".into(),
        count,
        message: message.into(),
        cause: None,
        cause_chain: None,
    })
    .collect();
    // Mixed failure/cancellation retains native bounded guidance, so keep
    // exercising the same hostile-cause redaction and trusted-pointer seam.
    outcome
        .native_report
        .errors
        .push(grouped_error("RequestCancellationError", 1));
    let path = std::path::absolute("trusted/aiperf-v2.json").unwrap();
    let failure = classify_request_outcome(&outcome.native_report, &path).unwrap();
    let message = failure.message();
    for expected in [
        "(3 request(s))",
        "(2 request(s))",
        "(1 request(s))",
        "later cause",
        "Details:",
    ] {
        assert!(message.contains(expected), "{message}");
    }
    assert!(message.ends_with(&path.display().to_string()), "{message}");
    assert!(!message.contains("planted-credential"));
    // An untrusted textual lookalike receives the normal whole-header pass;
    // no Details-shaped substring becomes a redaction escape hatch.
    let forged = aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
        "all_requests_failed",
        "Authorization: Bearer planted-credential Details: forged-tail",
    );
    assert!(!forged.message().contains("planted-credential"));
    assert!(!forged.message().contains("forged-tail"));
}

/// Every request cancelled by policy must also fail (matching Python),
/// even though subtracting the cancellations from the error count leaves
/// nothing over to flag.
#[test]
fn classify_run_outcome_flags_all_requests_cancelled() {
    let mut outcome = classify_fixture();
    outcome
        .native_report
        .metrics
        .insert("error_request_count".to_owned(), counter_metric(5.0));
    outcome.native_report.errors = vec![grouped_error("RequestCancellationError", 5)];

    let failure = classify_request_outcome(&outcome.native_report, Path::new("aiperf-v2.json"))
        .expect("all-cancelled run must fail");
    assert_eq!(failure.code, "all_requests_cancelled");
    assert!(failure.message().contains('5'));
}

#[test]
fn classify_run_outcome_flags_mixed_cancellation_and_failure() {
    let mut outcome = classify_fixture();
    outcome
        .native_report
        .metrics
        .insert("error_request_count".to_owned(), counter_metric(6.0));
    outcome.native_report.errors = vec![
        grouped_error("RequestCancellationError", 2),
        grouped_error("ConnectionError", 4),
    ];

    let failure = classify_request_outcome(&outcome.native_report, Path::new("aiperf-v2.json"))
        .expect("mixed zero-success run must fail");
    assert_eq!(failure.code, "all_requests_failed_or_cancelled");
}

/// One-shot commit that records the ordered commit and lease-release steps.
///
/// It mirrors the product's leased commit: the acknowledgement consumes the
/// box and dropping it is what releases the lease.
#[derive(Debug)]
struct RecordingCommit {
    calls: Rc<Cell<usize>>,
}

impl PreparedReportCommit for RecordingCommit {
    fn commit(self: Box<Self>) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        record_milestone("report_commit");
        drop(self);
        Ok(())
    }
}

impl Drop for RecordingCommit {
    fn drop(&mut self) {
        record_milestone("lease_release");
    }
}

/// The ordered-persistence contract this module owes its caller — durable
/// rename, then the commit hook, then the lease release the hook's
/// consumption performs — is only observable as a sequence, so this
/// ordering test arms [`REPORT_MILESTONES`] and drives the production
/// [`CoordinatorReportTransaction::commit_authoritative`] through a commit
/// hook whose consumption releases the report lease. The cross-boundary
/// sidecar release (`release_live_streaming_after_report_commit` in
/// `execute::entrypoints`) is not instrumented by this recorder and is
/// outside this test's scope.
#[test]
fn report_persistence_orders_rename_commit_and_lease_release() {
    let events = Rc::new(RefCell::new(Vec::new()));
    REPORT_MILESTONES.with(|slot| *slot.borrow_mut() = Some(events.clone()));
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    let calls = Rc::new(Cell::new(0));
    let outcome = PreparedRunOutcome {
        report_commit: Some(Box::new(RecordingCommit {
            calls: calls.clone(),
        })),
        ..classify_fixture()
    };

    transaction.commit_authoritative(outcome).unwrap();

    assert_eq!(
        events.borrow().as_slice(),
        ["report_rename", "report_commit", "lease_release"],
    );
    assert_eq!(calls.get(), 1);
    REPORT_MILESTONES.with(|slot| *slot.borrow_mut() = None);
}

/// An immediate report-directory fsync failure is terminal after the prepared
/// outcome reaches the production report transaction. The committed report
/// remains available for diagnosis, but the lifecycle commit never runs.
#[cfg(unix)]
#[test]
fn report_directory_sync_failure_skips_lifecycle_commit() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            aiperf_results::report::io::report::inject_report_directory_sync_failure(false);
        }
    }

    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    let calls = Arc::new(AtomicUsize::new(0));
    let outcome = PreparedRunOutcome {
        report_commit: Some(Box::new(TrackingCommit {
            calls: calls.clone(),
            fail: false,
        })),
        ..classify_fixture()
    };
    aiperf_results::report::io::report::inject_report_directory_sync_failure(true);
    let _reset = Reset;

    let error = transaction.commit_authoritative(outcome).unwrap_err();

    let failure = error
        .downcast_ref::<CommittedReportFailureMetadata>()
        .expect("the committed report failure must reach the transaction boundary");
    assert!(
        failure.message.contains("os error 5"),
        "{}",
        failure.message
    );
    assert_eq!(failure.report_path, report_path);
    assert!(report_path.is_file());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// Build one ordinary scheduled run for the public coordinator entrypoint. The
/// dry-run transport and synthetic corpus keep execution deterministic while
/// preserving the complete compose-to-report-to-terminal path.
#[cfg(unix)]
fn scheduled_run(artifact_dir: &Path) -> aiperf_core::config::model::BenchmarkRun {
    let mut run = crate::runtime::registry::fixtures::endpoint_run_with_transport(
        serde_json::json!({"urls": ["http://127.0.0.1:1"]}),
        serde_json::json!({
            "type": "dry_run", "ttft_ms": 1.0, "itl_ms": 1.0,
            "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0, "clock": "sim"
        }),
    );
    run.artifact_dir = artifact_dir.to_path_buf();
    run.random_seed = Some(1);
    run.cfg.artifacts = Some(aiperf_core::config::model::artifacts::Artifacts {
        inputs_path: "inputs.json".to_owned(),
        ..Default::default()
    });
    run.cfg.tokenizer = Some(
        serde_json::from_value(serde_json::json!({
            "name": "builtin", "revision": "builtin",
            "trust_remote_code": false, "apply_chat_template": false,
        }))
        .expect("builtin tokenizer policy decodes"),
    );
    run
}

#[cfg(unix)]
fn native_coordinator() -> Coordinator {
    Coordinator::new(
        format!("blake3:{}", "a".repeat(64)),
        &crate::runtime::extensions::BuiltinAIPerfRegistryFactory,
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(),
        ),
    )
    .expect("native coordinator composes")
}

#[cfg(all(unix, feature = "remote-datasets"))]
#[test]
fn cancelled_archive_source_verification_preserves_typed_cancellation_without_acquisition() {
    let root = tempfile::tempdir().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut run = scheduled_run(&root.path().join("unused-artifacts"));
    run.cfg.datasets = Some(vec![serde_json::from_value(serde_json::json!({
        "type": "file", "path": format!("http://{}/trace.jsonl", listener.local_addr().unwrap()),
        "format": "single_turn", "sampling": "sequential", "options": {},
    })).unwrap()]);
    let coordinator = native_coordinator();
    let profiles =
        validate_endpoint_profiles_v2(&run, coordinator.product_registry.endpoints()).unwrap();
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    cancellation.cancel();
    let context = coordinator
        .native_graph_context(profiles)
        .unwrap()
        .with_cancellation(cancellation);
    let provenance = serde_json::json!({"manifest_sha256": null});
    let error = crate::phase::precache::check_archive_remote_acquisition(
        &run,
        provenance.as_object(),
        &context,
    )
    .expect_err("pre-cancelled verification must not acquire a source");
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<aiperf_core::clock::cancellation::RunCancellationError>()),
        "{error:#}"
    );
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
    );
}

/// Exercise a SHA-only wire pin through a sealed on-disk archive and the
/// public coordinator. Only matching content may publish an authoritative
/// report; refusal must happen before any profiling artifact is published.
#[cfg(unix)]
#[test]
fn sha_only_archive_pin_controls_execution_and_report_publication() {
    use crate::phase::execute::plan::NativeDatasetPlan;
    use crate::phase::precache::{
        ARCHIVE_DATASET_SNAPSHOT_MEMBER, RuntimePreparedInputSnapshot,
        UnreachableStaticAccuracyEvaluatorFactory, build_archive_config_provenance,
    };
    use aiperf_workloads::precache::{ArchiveMember, PrecacheArchive};
    use sha2::Digest as _;

    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source.jsonl");
    let body = b"{\"text\":\"archived input\"}\n";
    std::fs::write(&source, body).unwrap();
    let digest = format!("{:x}", sha2::Sha256::digest(body));
    let mut authored = scheduled_run(&root.path().join("unused-artifacts"));
    authored.cfg.datasets = Some(vec![
        serde_json::from_value(serde_json::json!({
            "type": "file", "path": source, "format": "single_turn",
            "sampling": "sequential", "options": {},
        }))
        .unwrap(),
    ]);
    let coordinator = native_coordinator();
    let prepared = coordinator.materialize_prepared_input(&authored).unwrap();
    let archive_provenance = build_archive_config_provenance(
        &authored,
        &prepared.workload_id,
        &prepared.transport_id,
        &format!("{:?}", prepared.snapshot.kind()),
        prepared.tokenizer.as_ref(),
    );
    let mut dataset = prepared
        .snapshot
        .restore(Arc::new(UnreachableStaticAccuracyEvaluatorFactory))
        .unwrap();
    let NativeDatasetPlan::PreparedLinear(input) = &mut dataset else {
        panic!("single-turn fixture must materialize a linear corpus");
    };
    let provenance = serde_json::json!({
        "source_type": "remote_file", "resolved_version": "etag:\"v1\"",
        "files": [{"path": "source.jsonl", "sha256": digest, "size_bytes": body.len()}],
    });
    input.remote_provenance = Some(provenance.as_object().unwrap().clone());
    let sealed = root.path().join("sealed.tar.zst");
    let missing = root.path().join("missing-provenance.tar.zst");
    for (archive, carries_provenance) in [(&sealed, true), (&missing, false)] {
        let NativeDatasetPlan::PreparedLinear(input) = &mut dataset else {
            panic!("unexpected test case");
        };
        if !carries_provenance {
            input.remote_provenance = None;
        }
        let payload = RuntimePreparedInputSnapshot::from_dataset_plan(&dataset)
            .unwrap()
            .encode()
            .unwrap();
        PrecacheArchive::write(
            archive,
            archive_provenance.clone(),
            [ArchiveMember::new(ARCHIVE_DATASET_SNAPSHOT_MEMBER, payload)],
        )
        .unwrap();
    }
    // Neither the matching run nor the refusals may reopen the source.
    std::fs::remove_file(&source).unwrap();
    let other_digest = "b".repeat(64);
    for (label, archive, pin, expected_error) in [
        ("matching", &sealed, digest.as_str(), None),
        (
            "mismatch",
            &sealed,
            other_digest.as_str(),
            Some("holds remote content sha256"),
        ),
        (
            "missing",
            &missing,
            digest.as_str(),
            Some("carries no remote provenance"),
        ),
    ] {
        let artifacts = root.path().join(label);
        let mut run = authored.clone();
        run.artifact_dir = artifacts.clone();
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &mut run.cfg.datasets.as_mut().unwrap()[0]
        else {
            panic!("unexpected test case");
        };
        file.resolved_version = None;
        file.resolved_sha256 = Some(pin.to_owned());
        let result = coordinator.handle_with_restored_dataset(
            EnvelopeV2 {
                protocol_version: 2,
                operation: OperationV2::Execute,
                run,
            },
            archive,
            aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default(),
            None,
            None,
            &Sequencer::default(),
        );
        let ResponseV2::Terminal(terminal) = result.response else {
            panic!("{label}: expected a terminal response");
        };
        let report = artifacts.join("aiperf-v2.json");
        if let Some(expected_error) = expected_error {
            assert_eq!(result.exit_code, 1, "{label}");
            assert!(!terminal.success, "{label}");
            assert_eq!(terminal.stage, Some(FailureStageV2::Preparation), "{label}");
            assert!(
                terminal
                    .errors
                    .iter()
                    .any(|error| error.message.contains(expected_error)),
                "{terminal:?}"
            );
            assert!(terminal.report_path.is_none(), "{label}");
            assert!(!report.exists(), "{label}: refused pin published a report");
            assert!(!artifacts.join("profile_export.jsonl").exists(), "{label}");
        } else {
            assert_eq!(result.exit_code, 0, "{terminal:?}");
            assert!(terminal.success, "{terminal:?}");
            assert_eq!(terminal.report_path.as_deref(), Some(report.as_path()));
            let summary = terminal
                .summary_observation
                .as_ref()
                .expect("matching run summary");
            assert_eq!(
                summary.metrics["request_count"]
                    .stats
                    .get(&aiperf_core::model::report::aggregate_output::SummaryStat::Avg),
                Some(&1.0),
                "the matching archive must execute its one request"
            );
            let report: serde_json::Value =
                serde_json::from_slice(&std::fs::read(report).unwrap()).unwrap();
            assert!(report.as_object().is_some_and(|fields| !fields.is_empty()));
        }
    }
}

/// Drive the public coordinator through real scheduled composition and the
/// normal production handoff. An immediate report-directory EIO must produce
/// the failed reporting terminal, not a tolerant or successful outcome.
#[cfg(unix)]
#[test]
fn scheduled_compose_to_report_directory_eio_is_terminal() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            aiperf_results::report::io::report::inject_report_directory_sync_failure(false);
        }
    }

    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let coordinator = native_coordinator();
    aiperf_results::report::io::report::inject_report_directory_sync_failure(true);
    let _reset = Reset;

    let result = coordinator.handle(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run: scheduled_run(root.path()),
        },
        &Sequencer::default(),
    );

    assert_eq!(result.exit_code, 1);
    let ResponseV2::Terminal(terminal) = result.response else {
        panic!("report-directory EIO must produce a terminal response");
    };
    assert_eq!(terminal.outcome, RunOutcomeV2::Failed);
    assert!(!terminal.success);
    assert_eq!(terminal.stage, Some(FailureStageV2::Reporting));
    assert_eq!(terminal.report_path.as_deref(), Some(report_path.as_path()));
    assert_eq!(terminal.errors.len(), 1);
    assert_eq!(terminal.errors[0].code, "reporting_failed");
    assert!(
        terminal.errors[0].message.contains("os error 5"),
        "{}",
        terminal.errors[0].message
    );
    assert!(report_path.is_file());
}

/// The single-process inputs caller degrades only its own post-rename sync
/// failure. The real scheduled run still publishes inputs and the report, then
/// reaches a successful terminal with the attributable warning intact.
#[cfg(unix)]
#[test]
fn single_process_inputs_directory_sync_failure_degrades_and_succeeds() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            aiperf_results::results_layout::inject_directory_sync_failure(false);
        }
    }

    let root = tempfile::tempdir().unwrap();
    let baseline_root = tempfile::tempdir().unwrap();
    let coordinator = native_coordinator();
    let baseline = coordinator.handle(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run: scheduled_run(baseline_root.path()),
        },
        &Sequencer::default(),
    );
    assert_eq!(baseline.exit_code, 0);
    let expected = std::fs::read(baseline_root.path().join("inputs.json")).unwrap();

    aiperf_results::results_layout::inject_directory_sync_failure(true);
    let _reset = Reset;

    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        coordinator.handle(
            EnvelopeV2 {
                protocol_version: 2,
                operation: OperationV2::Execute,
                run: scheduled_run(root.path()),
            },
            &Sequencer::default(),
        )
    });

    assert_eq!(result.exit_code, 0, "{logs}");
    let ResponseV2::Terminal(terminal) = result.response else {
        panic!("inputs degradation must still produce a successful terminal");
    };
    assert_eq!(terminal.outcome, RunOutcomeV2::Succeeded);
    assert!(terminal.success);
    assert_eq!(
        std::fs::read(root.path().join("inputs.json")).unwrap(),
        expected
    );
    assert!(root.path().join("aiperf-v2.json").is_file());
    assert!(
        logs.contains("context=\"single-process inputs.json export\""),
        "{logs}"
    );
    assert!(logs.contains("injected directory sync failure"), "{logs}");
    assert!(
        logs.contains(&root.path().join("inputs.json").display().to_string()),
        "{logs}"
    );
}

#[cfg(feature = "streaming")]
fn test_budget(items: usize, bytes: usize) -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items: items,
        max_bytes: bytes,
    })
    .expect("valid fixture budget")
}

#[cfg(feature = "streaming")]
fn export_retry_policy() -> PreparedStreamingIssuePolicy {
    PreparedStreamingIssuePolicy::new([StreamingIssueThresholdRule::new(
        StreamingIssueComponentId::new("export_retryable").expect("valid rule identity"),
        StreamingIssueScopeKind::Export,
        StreamingIssueClass::Retryable,
        None,
        3,
        StreamingIssueDisposition::ExportIncomplete,
        None,
    )
    .expect("valid retryable export rule")])
    .expect("valid export policy")
}

#[tokio::test(flavor = "current_thread")]
async fn existing_report_target_never_invokes_lifecycle_commit() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    std::fs::write(&report_path, b"existing-authority").unwrap();
    let calls = Arc::new(AtomicUsize::new(0));

    let error = persist_prepared_report(
        outcome(calls.clone(), false),
        run_metadata(),
        &report_path,
        root.path(),
        &aiperf_core::model::report::export_config::ExportConfig::default(),
        &aiperf_results::export::ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register"),
    )
    .await
    .unwrap_err();

    assert_eq!(error.code, "report_target_exists");
    assert_eq!(
        error.message,
        format!(
            "native-v2 report target already exists: {}",
            report_path.display()
        )
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(std::fs::read(report_path).unwrap(), b"existing-authority");
}

#[tokio::test(flavor = "current_thread")]
async fn report_publication_creates_a_missing_parent_directory() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("missing-parent/aiperf-v2.json");
    let calls = Arc::new(AtomicUsize::new(0));

    persist_prepared_report(
        outcome(calls.clone(), false),
        run_metadata(),
        &report_path,
        root.path(),
        &aiperf_core::model::report::export_config::ExportConfig::default(),
        &aiperf_results::export::ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register"),
    )
    .await
    .unwrap();

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(report_path.is_file());
}

#[tokio::test(flavor = "current_thread")]
async fn atomic_report_write_invokes_lifecycle_commit_exactly_once() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let calls = Arc::new(AtomicUsize::new(0));

    let persisted = persist_prepared_report(
        outcome(calls.clone(), false),
        run_metadata(),
        &report_path,
        root.path(),
        &aiperf_core::model::report::export_config::ExportConfig::default(),
        &aiperf_results::export::ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register"),
    )
    .await
    .unwrap();

    assert_eq!(persisted.run_metadata["fixture"], "durable");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(report_path.is_file());
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["run"]["workload"], "evaluation");
    assert!(std::fs::read_dir(root.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
}

#[test]
fn live_agentx_scenario_locks_refuse_unpinned_local_corpus() {
    use aiperf_core::model::report::agentx_provenance::{AGENTX_PRESET_SCENARIO, AGENTX_SCENARIO};
    // Both AgentX names are held to the pinned-corpus rule at admission.
    for scenario in [AGENTX_SCENARIO, AGENTX_PRESET_SCENARIO] {
        let mut config = serde_json::json!({
            "scenario": scenario,
            "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
                "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
                "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
                "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
                "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
                "proxy_from_env": false},
            "datasets": [{"sampling": "sequential", "options": {},
                "type": "file", "path": "/tmp/local-weka.jsonl", "format": "weka_trace",
                "cache_bust": {"target": "first_turn_prefix"}
            }],
            "phases": [{"exclude_from_results": false, "seamless": false,
                "name": "profiling", "type": "concurrency", "concurrency": 1,
                "requests": 1, "duration": 900, "timing_mode": "agentic_replay"
            }],
            "system_idle_gap_cap_seconds": 10.0
        });
        let cfg = serde_json::from_value(config.clone()).unwrap();
        let error = validate_effective_scenario_locks(&cfg).unwrap_err();
        assert!(error.to_string().contains("cannot verify corpus identity"));

        config["unsafe_override"] = serde_json::json!(true);
        let cfg = serde_json::from_value(config.clone()).unwrap();
        assert!(validate_effective_scenario_locks(&cfg).is_ok());
        assert!(!scenario_locks_satisfied(&cfg));

        config["unsafe_override"] = serde_json::json!(false);
        config["datasets"][0] = serde_json::json!({"sampling": "sequential", "options": {},
            "type": "public", "name": "semianalysis_cc_traces_weka_062126",
            "format": "weka_hf", "source": {},
            "cache_bust": {"target": "first_turn_prefix"}
        });
        // An empty authored source does not pass on the alias
        // name alone; the catalog's pinned coordinates are required.
        let cfg = serde_json::from_value(config.clone()).unwrap();
        let error = validate_effective_scenario_locks(&cfg).unwrap_err();
        assert!(error.to_string().contains("pinned"), "{error:#}");
        config["datasets"][0]["source"] = serde_json::json!({
            "type": "hugging_face",
            "dataset": "semianalysisai/cc-traces-weka-062126",
            "subset": "default",
            "split": "train",
            "revision": "23f152f6f0f9399a85901b89a6458def0ef16729"
        });
        let cfg = serde_json::from_value(config).unwrap();
        assert!(validate_effective_scenario_locks(&cfg).is_ok());
        assert!(scenario_locks_satisfied(&cfg));
    }
}

#[test]
fn live_agentx_scenario_locks_refuse_unpinned_local_mooncake() {
    use aiperf_core::model::report::agentx_provenance::{AGENTX_PRESET_SCENARIO, AGENTX_SCENARIO};
    use aiperf_workloads::agentx::scenario::MOONCAKE_TRACE_LOADER;

    for scenario in [AGENTX_SCENARIO, AGENTX_PRESET_SCENARIO] {
        let mut config = serde_json::json!({
            "scenario": scenario,
            "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
                "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
                "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
                "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
                "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
                "proxy_from_env": false},
            "datasets": [{"sampling": "sequential", "options": {},
                "type": "file", "path": "/tmp/local-mooncake.jsonl", "format": "mooncake_trace",
                "cache_bust": {"target": "first_turn_prefix"}
            }],
            "phases": [{"exclude_from_results": false, "seamless": false,
                "name": "profiling", "type": "concurrency", "concurrency": 1,
                "requests": 1, "duration": 900, "timing_mode": "agentic_replay"
            }],
            "system_idle_gap_cap_seconds": 10.0
        });
        let cfg = serde_json::from_value(config.clone()).unwrap();
        let error = validate_effective_scenario_locks(&cfg).unwrap_err();
        let diagnostic = error.to_string();
        assert!(
            diagnostic.contains(
                "--custom-dataset-type / --input-file: got \"mooncake_trace (local, unpinned)\", required \"pinned --public-dataset alias or --hf-weka-dataset semianalysisai/cc-traces-weka-062126\""
            ),
            "missing structured violation fields: {diagnostic}"
        );
        assert!(
            diagnostic.contains("cannot verify corpus identity for a local mooncake_trace file"),
            "{diagnostic}"
        );

        config["unsafe_override"] = serde_json::json!(true);
        let cfg = serde_json::from_value(config.clone()).unwrap();
        assert!(validate_effective_scenario_locks(&cfg).is_ok());
        assert!(!scenario_locks_satisfied(&cfg));

        let spec = aiperf_workloads::agentx::scenario::get_scenario(scenario).unwrap();
        let violation = agentx_mooncake_violation(&spec, Some(MOONCAKE_TRACE_LOADER))
            .expect("dedicated Mooncake violation");
        assert_eq!(violation.flag, "--custom-dataset-type / --input-file");
        assert_eq!(violation.current_value, "mooncake_trace (local, unpinned)");
    }
}

#[test]
fn live_mvp_scenario_lock_enforces_alias_source_identity() {
    // An allowed public alias whose authored source departs
    // from the catalog's pinned coordinates is not the pinned corpus.
    let pinned_source = serde_json::json!({
        "type": "hugging_face",
        "dataset": "semianalysisai/cc-traces-weka-062126",
        "subset": "default",
        "split": "train",
        "revision": "23f152f6f0f9399a85901b89a6458def0ef16729"
    });
    let mut config = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public", "name": "semianalysis_cc_traces_weka_062126",
            "format": "weka_hf", "source": pinned_source,
            "cache_bust": {"target": "first_turn_prefix"}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "profiling", "type": "concurrency", "concurrency": 1,
            "requests": 1, "duration": 900, "timing_mode": "agentic_replay"
        }],
        "system_idle_gap_cap_seconds": 10.0
    });
    // Mismatched authored sources fail admission with the pin guidance.
    for source in [
        serde_json::json!({"type": "hugging_face", "dataset": "semianalysisai/cc-traces-weka-062126"}),
        serde_json::json!({"type": "hugging_face", "dataset": "attacker/fork", "subset": "default", "split": "train", "revision": "23f152f6f0f9399a85901b89a6458def0ef16729"}),
        serde_json::json!({"type": "hugging_face", "dataset": "semianalysisai/cc-traces-weka-062126", "subset": "default", "split": "train", "revision": "0000000000000000000000000000000000000000"}),
        serde_json::json!({"type": "hugging_face", "dataset": "semianalysisai/cc-traces-weka-062126", "subset": "default", "split": "test", "revision": "23f152f6f0f9399a85901b89a6458def0ef16729"}),
    ] {
        config["datasets"][0]["source"] = source;
        config["unsafe_override"] = serde_json::json!(false);
        let cfg = serde_json::from_value(config.clone()).unwrap();
        let error = validate_effective_scenario_locks(&cfg).unwrap_err();
        assert!(
            error.to_string().contains("pinned catalog source"),
            "{error:#}"
        );
        // The explicit unsafe override still admits the run but keeps the
        // honest non-comparable verdict.
        config["unsafe_override"] = serde_json::json!(true);
        let cfg = serde_json::from_value(config.clone()).unwrap();
        assert!(validate_effective_scenario_locks(&cfg).is_ok());
        assert!(!scenario_locks_satisfied(&cfg));
    }
}

#[test]
fn live_agentx_scenario_locks_require_pinned_hf_corpus() {
    use aiperf_core::model::report::agentx_provenance::{
        AGENTX_PRESET_SCENARIO, AGENTX_SCENARIO, AGENTX_WEKA_HF_REPO,
    };
    use aiperf_workloads::agentx::scenario::WEKA_HF_LOADER;
    // Both AgentX names are held to the pinned-corpus rule at admission.
    for scenario in [AGENTX_SCENARIO, AGENTX_PRESET_SCENARIO] {
        let mut config = serde_json::json!({
            "scenario": scenario,
            "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
                "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
                "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
                "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
                "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
                "proxy_from_env": false},
            "datasets": [{"sampling": "sequential", "options": {},
                "type": "public", "name": WEKA_HF_LOADER, "format": "weka_trace",
                "source": {}, "cache_bust": {"target": "first_turn_prefix"}
            }],
            "phases": [{"exclude_from_results": false, "seamless": false,
                "name": "profiling", "type": "concurrency", "concurrency": 1,
                "requests": 1, "duration": 900, "timing_mode": "agentic_replay"
            }],
            "system_idle_gap_cap_seconds": 10.0
        });
        for source in [
            serde_json::json!({}),
            serde_json::json!({"type": "hugging_face", "dataset": null}),
            serde_json::json!({"type": "hugging_face", "dataset": "other/repo"}),
            serde_json::json!({"type": "url", "dataset": AGENTX_WEKA_HF_REPO}),
        ] {
            config["datasets"][0]["source"] = source;
            config["unsafe_override"] = serde_json::json!(false);
            let cfg = serde_json::from_value(config.clone()).unwrap();
            let error = validate_effective_scenario_locks(&cfg).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("only allows --public-dataset weka_hf")
            );
            config["unsafe_override"] = serde_json::json!(true);
            let cfg = serde_json::from_value(config.clone()).unwrap();
            assert!(validate_effective_scenario_locks(&cfg).is_ok());
            assert!(!scenario_locks_satisfied(&cfg));
        }
        config["unsafe_override"] = serde_json::json!(false);
        config["datasets"][0]["source"] =
            serde_json::json!({"type": "hugging_face", "dataset": AGENTX_WEKA_HF_REPO});
        let cfg = serde_json::from_value(config.clone()).unwrap();
        assert!(validate_effective_scenario_locks(&cfg).is_ok());
        assert!(scenario_locks_satisfied(&cfg));

        config["scenario"] = serde_json::Value::Null;
        config["datasets"][0]["source"]["dataset"] = serde_json::json!("other/repo");
        let cfg = serde_json::from_value(config).unwrap();
        assert!(validate_effective_scenario_locks(&cfg).is_ok());
    }
}

#[test]
fn scenario_locks_use_effective_synthesis_cache_bust_and_allow_unsafe_override() {
    let config = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public",
            "name": "weka_hf",
            "format": "weka_hf",
            "source": {"type": "hugging_face", "dataset": aiperf_core::model::report::agentx_provenance::AGENTX_WEKA_HF_REPO},
            "cache_bust": {"target": "first_turn_prefix"},
            "synthesis": {"cache_bust_target": "none", "idle_gap_cap_seconds": 5.0}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "profiling", "type": "concurrency", "concurrency": 1,
            "requests": 1, "duration": 900, "timing_mode": "agentic_replay"
        }],
        "system_idle_gap_cap_seconds": 10.0
    });
    let cfg = serde_json::from_value(config.clone()).unwrap();
    assert!(
        validate_effective_scenario_locks(&cfg).is_err(),
        "recorded synthesis must take precedence over the dataset cache-bust block"
    );

    let mut unsafe_config = config;
    unsafe_config["unsafe_override"] = serde_json::json!(true);
    let cfg = serde_json::from_value(unsafe_config.clone()).unwrap();
    assert!(validate_effective_scenario_locks(&cfg).is_ok());
    assert!(!scenario_locks_satisfied(&cfg));
    unsafe_config["datasets"][0]["synthesis"]["cache_bust_target"] =
        serde_json::json!("first_turn_prefix");
    let cfg = serde_json::from_value(unsafe_config).unwrap();
    assert!(
        scenario_locks_satisfied(&cfg),
        "an unused unsafe-override flag is not a scenario violation"
    );
}

#[test]
fn agentperf_v2_scenario_locks_admit_only_its_loaders() {
    let base = serde_json::json!({
        "scenario": "agentperf-v2",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "file", "path": "/trace.jsonl", "format": "dag_jsonl",
            "cache_bust": {"target": "first_turn_prefix"}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "profiling", "type": "concurrency", "concurrency": 1,
            "duration": 43200, "timing_mode": "agentic_replay"
        }]
    });
    let cfg = serde_json::from_value(base.clone()).unwrap();
    validate_effective_scenario_locks(&cfg).expect("dag_jsonl satisfies agentperf-v2");
    assert!(scenario_locks_satisfied(&cfg));

    let mut public = base.clone();
    public["datasets"][0] = serde_json::json!({"sampling": "sequential", "options": {},
        "type": "public", "name": "agentperf_v2", "format": "dag_jsonl",
        "source": {"type": "hugging_face", "dataset": "ArtificialAnalysis/agentperf-v2"},
        "cache_bust": {"target": "first_turn_prefix"}});
    let cfg = serde_json::from_value(public).unwrap();
    validate_effective_scenario_locks(&cfg)
        .expect("the agentperf_v2 loader satisfies agentperf-v2");

    for (pointer, value, expected) in [
        (
            "/datasets/0/format",
            serde_json::json!("weka_trace"),
            "configured scenario loaders",
        ),
        (
            "/datasets/0/cache_bust/target",
            serde_json::json!("none"),
            "cache_bust",
        ),
        ("/endpoint/streaming", serde_json::json!(false), "streaming"),
        (
            "/phases/0/timing_mode",
            serde_json::json!("fixed_schedule"),
            "timing_mode",
        ),
        ("/phases/0/duration", serde_json::json!(0.5), "duration"),
    ] {
        let mut config = base.clone();
        *config.pointer_mut(pointer).unwrap() = value;
        let cfg = serde_json::from_value(config).unwrap();
        let error = validate_effective_scenario_locks(&cfg).unwrap_err();
        assert!(error.to_string().contains(expected), "{pointer}: {error}");
    }
}

#[test]
fn live_mvp_inter_turn_delay_cap_lock_marks_overrides_invalid() {
    let base = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public", "name": "weka_hf", "format": "weka_trace",
            "source": {"type": "hugging_face", "dataset": "semianalysisai/cc-traces-weka-062126", "split": "train"},
            "cache_bust": {"target": "first_turn_prefix"}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "profiling", "type": "concurrency", "concurrency": 1,
            "requests": 1, "duration": 900, "timing_mode": "agentic_replay"
        }],
        "system_idle_gap_cap_seconds": 10.0
    });
    for dataset_type in ["public", "file"] {
        let mut config = base.clone();
        config["datasets"][0]["type"] = serde_json::json!(dataset_type);
        if dataset_type == "file" {
            let dataset = config["datasets"][0].as_object_mut().unwrap();
            dataset.remove("source");
            dataset.remove("name");
        }
        if dataset_type == "public" {
            for cap in [None, Some(serde_json::Value::Null)] {
                let mut uncapped = config.clone();
                if let Some(cap) = cap {
                    uncapped["datasets"][0]["options"] =
                        serde_json::json!({"inter_turn_delay_cap_seconds": cap});
                }
                let cfg = serde_json::from_value(uncapped).unwrap();
                assert!(validate_effective_scenario_locks(&cfg).is_ok());
                assert!(scenario_locks_satisfied(&cfg));
            }
        }
        for cap in [0.0, 1.5] {
            let mut capped = config.clone();
            capped["datasets"][0]["options"] =
                serde_json::json!({"inter_turn_delay_cap_seconds": cap});
            let cfg = serde_json::from_value(capped.clone()).unwrap();
            let error = validate_effective_scenario_locks(&cfg).unwrap_err();
            for expected in [
                "forbids a per-turn delay cap",
                "unsafe_override=true",
                "--unsafe-override",
                "submission_valid=false",
            ] {
                assert!(error.to_string().contains(expected), "{error}");
            }
            assert!(!scenario_locks_satisfied(&cfg));

            capped["unsafe_override"] = serde_json::json!(true);
            let cfg = serde_json::from_value(capped.clone()).unwrap();
            assert!(validate_effective_scenario_locks(&cfg).is_ok());
            assert!(!scenario_locks_satisfied(&cfg));

            capped["scenario"] = serde_json::Value::Null;
            capped["unsafe_override"] = serde_json::json!(false);
            let cfg = serde_json::from_value(capped).unwrap();
            assert!(validate_effective_scenario_locks(&cfg).is_ok());
        }
    }
}

#[test]
fn scenario_allows_both_an_uncapped_plan_and_an_authored_trace_watchdog() {
    // The canonical planner projects the scenario-defaulted trajectory
    // window onto a file/public dataset by materializing a synthesis
    // block with `idle_gap_cap_seconds: null` -- an explicit "no cap"
    // marker, not an authored cap. Both uncapped and authored runtime
    // trace watchdogs are permitted by the upstream MVP scenario.
    let base = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public",
            "name": "weka_hf",
            "format": "weka_hf",
            "source": {"type": "hugging_face", "dataset": aiperf_core::model::report::agentx_provenance::AGENTX_WEKA_HF_REPO},
            "cache_bust": {"target": "first_turn_prefix"},
            "synthesis": {"idle_gap_cap_seconds": null}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "profiling", "type": "concurrency", "concurrency": 1,
            "requests": 1, "duration": 900, "timing_mode": "agentic_replay"
        }],
        "system_idle_gap_cap_seconds": 10.0
    });
    let cfg = serde_json::from_value(base.clone()).unwrap();
    assert!(
        validate_effective_scenario_locks(&cfg).is_ok(),
        "the planner's explicit-null 'no cap' marker is not an authored cap"
    );

    let mut capped = base;
    capped["datasets"][0]["synthesis"]["idle_gap_cap_seconds"] = serde_json::json!(300.0);
    let cfg = serde_json::from_value(capped).unwrap();
    assert!(
        validate_effective_scenario_locks(&cfg).is_ok(),
        "an authored trace watchdog must be allowed under the MVP scenario"
    );
}

#[test]
fn live_scenario_lock_rejects_warmup_isolation_and_pins_the_override_gap() {
    // Exercises the LIVE lock path (`validate_run_static` ->
    // `validate_effective_scenario_locks`), not a separate resolver. The pin
    // rejects warmup-isolation
    // cache-bust under the agentic_replay workload unconditionally; the
    // native check here sits after the `unsafe_override` early return, so
    // the bypass runs stamped invalid. The override is accepted but the run
    // is stamped `submission_valid: false`: the documented escape hatch plus
    // an honest stamp is the debug-mode pattern; the DEFAULT path refuses
    // identically to the pin, which is the integrity surface that matters.
    let base = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public",
            "name": "weka_hf",
            "format": "weka_hf",
            "source": {"type": "hugging_face", "dataset": aiperf_core::model::report::agentx_provenance::AGENTX_WEKA_HF_REPO},
            "cache_bust": {"target": "warmup_isolation_first_turn"}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "profiling", "type": "concurrency", "concurrency": 1,
            "requests": 1, "duration": 900, "timing_mode": "agentic_replay"
        }],
        "system_idle_gap_cap_seconds": 10.0
    });

    // Default path: refuses pre-execution, identically to the pin.
    let cfg = serde_json::from_value(base.clone()).unwrap();
    let err = validate_effective_scenario_locks(&cfg)
        .expect_err("warmup-isolation under agentic_replay must refuse without an override");
    assert!(
        format!("{err:?}").contains("warmup-isolation cache-bust"),
        "the refusal must name the cache-bust conflict: {err:?}"
    );

    // Override path: accepted by the live lock, but the run is
    // stamped submission-invalid — the honest labeling half of the
    // documented escape hatch.
    let mut overridden = base;
    overridden["unsafe_override"] = serde_json::json!(true);
    let cfg = serde_json::from_value(overridden).unwrap();
    assert!(
        validate_effective_scenario_locks(&cfg).is_ok(),
        "the documented --unsafe-override escape hatch bypasses ordinary scenario conflicts"
    );
    assert!(
        !scenario_locks_satisfied(&cfg),
        "an overridden warmup-isolation run must be stamped submission_valid: false"
    );
}

#[test]
fn recorded_agent_default_locks_admit_agentic_timing_without_override() {
    let cfg = serde_json::from_value(serde_json::json!({
        "scenario": "recorded-agent-default",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": true,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "metadata": {"hardware": "unknown", "endpoint_placement": "remote"},
        "datasets": [{"type": "file", "path": "/tmp/recording.json.zst",
            "format": "agent_recording", "sampling": "sequential", "options": {},
            "graph": {"source_format": "auto", "emit_warmup": true, "resume": false,
                "container_stop_timeout_seconds": 5.0,
                "session_close_grace_seconds": 1.0,
                "replay_root": "/tmp", "execute_tools": true,
                "pinch_image": "aiperf-recorded-agent-pinchbench:v1"}}],
        "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
            "sessions": 1, "timing_mode": "agentic_replay",
            "exclude_from_results": false, "seamless": false}],
        "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"}
    }))
    .expect("recorded-agent config without an override");
    assert!(
        validate_effective_scenario_locks(&cfg).is_ok(),
        "the stamped agentic_replay timing mode must pass its lock without unsafe_override"
    );
    assert!(scenario_locks_satisfied(&cfg));
}

fn recorded_generic_lock_config() -> aiperf_core::config::model::config::BenchmarkConfig {
    serde_json::from_value(serde_json::json!({
        "scenario": "recorded-agent-default",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": true,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"type": "file", "format": "agent_recording", "sampling": "sequential", "options": {}}],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "profiling", "type": "concurrency", "concurrency": 1,
            "requests": 8, "timing_mode": "agentic_replay"}]
    })).unwrap()
}

#[test]
fn generic_replay_timing_override_reaches_summary_and_provenance() {
    use crate::kernel::distributed_hooks::{
        ReplayScenarioOutcome, recorded_replay_provenance_comparability,
    };
    let mut cfg = recorded_generic_lock_config();
    let facts = aiperf_workloads::plan::RecordedReplayProvenanceFacts {
        manifest_digest: "canonical-manifest".into(),
        recording_digests: BTreeMap::new(),
        request_profile_digests: BTreeMap::new(),
        environment_digests: BTreeMap::new(),
        hardware_description: Some("fixture".into()),
        submission_valid: true,
        debug_overrides: Vec::new(),
    };
    for unsafe_override in [false, true] {
        cfg.unsafe_override = unsafe_override;
        let clean = effective_scenario_submission(&cfg).unwrap().unwrap();
        let outcome = ReplayScenarioOutcome::from_admission(Some(&clean), Some(&facts));
        assert_eq!(
            recorded_replay_provenance_comparability(true, &outcome),
            (true, Vec::new())
        );
    }
    cfg.ignore_trace_delays = true;
    cfg.unsafe_override = false;
    assert!(
        validate_effective_scenario_locks(&cfg)
            .unwrap_err()
            .to_string()
            .contains("ignore_trace_delays=false")
    );
    cfg.unsafe_override = true;
    validate_effective_scenario_locks(&cfg).unwrap();
    let generic = effective_scenario_submission(&cfg).unwrap().unwrap();
    let combined = ReplayScenarioOutcome::from_admission(Some(&generic), Some(&facts));
    let expected = ["unsafe_override", "non_comparable", "ignore_trace_delays"];
    let (comparable, overrides) = recorded_replay_provenance_comparability(true, &combined);
    assert!(
        !comparable,
        "complete canonical corpus admission cannot hide a generic timing violation"
    );
    assert_eq!(overrides, expected);

    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    export.genai_perf.envelope.submission = Some(
        aiperf_core::model::report::aggregate_output::ScenarioSubmission {
            scenario: "recorded-agent-default".into(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        },
    );
    attach_submission_inputs(
        &mut export,
        false,
        Some(&generic),
        Some(&facts),
        Some(true),
        &[],
    )
    .unwrap();
    let summary = export.genai_perf.envelope.submission.unwrap();
    assert!(!summary.submission_valid);
    assert_eq!(summary.submission_invalid_reasons, overrides);

    cfg.endpoint.as_mut().unwrap().streaming = false;
    let multiple = effective_scenario_submission(&cfg).unwrap().unwrap();
    assert_eq!(
        multiple.submission_invalid_reasons,
        [
            "unsafe_override",
            "non_comparable",
            "endpoint.streaming",
            "ignore_trace_delays"
        ]
    );
    cfg.scenario = None;
    assert!(effective_scenario_submission(&cfg).unwrap().is_none());
}

#[test]
fn generic_replay_outcome_preserves_non_bypassable_guards() {
    let mut cfg = recorded_generic_lock_config();
    cfg.unsafe_override = true;
    cfg.transport = Some(aiperf_core::config::model::transport::Transport::DryRun(
        Default::default(),
    ));
    assert!(
        effective_scenario_submission(&cfg)
            .unwrap_err()
            .to_string()
            .contains("virtual clock")
    );
}

#[test]
fn recorded_submission_outcome_preserves_generic_and_specific_violations() {
    let mut submission = aiperf_core::model::report::aggregate_output::ScenarioSubmission {
        scenario: "recorded-agent-default".to_owned(),
        submission_valid: true,
        submission_invalid_reasons: Vec::new(),
    };
    let mut facts = aiperf_workloads::plan::RecordedReplayProvenanceFacts {
        manifest_digest: "manifest".to_owned(),
        recording_digests: std::collections::BTreeMap::new(),
        request_profile_digests: std::collections::BTreeMap::new(),
        environment_digests: std::collections::BTreeMap::new(),
        hardware_description: None,
        submission_valid: true,
        debug_overrides: Vec::new(),
    };
    crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(None, Some(&facts))
        .apply_to_submission(&mut submission);
    assert!(submission.submission_valid);
    assert!(submission.submission_invalid_reasons.is_empty());

    submission.invalidate("unsafe_override");
    crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(None, Some(&facts))
        .apply_to_submission(&mut submission);
    assert!(!submission.submission_valid);
    assert_eq!(submission.submission_invalid_reasons, ["unsafe_override"]);

    facts.submission_valid = false;
    facts.debug_overrides = vec![
        "unsafe_override".to_owned(),
        "non_comparable".to_owned(),
        "runtime.worker_groups".to_owned(),
    ];
    crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(None, Some(&facts))
        .apply_to_submission(&mut submission);
    assert!(!submission.submission_valid);
    assert_eq!(
        submission.submission_invalid_reasons,
        ["unsafe_override", "non_comparable", "runtime.worker_groups"]
    );
    let mut envelope = aiperf_core::model::report::export_config::GenaiPerfEnvelope {
        submission: Some(submission),
        ..Default::default()
    };
    apply_replay_completion_outcome(&mut envelope, Some(false));
    assert_eq!(
        envelope
            .submission
            .as_ref()
            .expect("submission remains attached")
            .submission_invalid_reasons,
        [
            "unsafe_override",
            "non_comparable",
            "runtime.worker_groups",
            "incomplete_replay",
        ]
    );
    assert_eq!(
        envelope.runtime_submission_invalid_reasons,
        ["incomplete_replay"]
    );

    let mut without_scenario =
        aiperf_core::model::report::export_config::GenaiPerfEnvelope::default();
    apply_replay_completion_outcome(&mut without_scenario, Some(false));
    assert!(without_scenario.submission.is_none());
    assert!(
        without_scenario
            .runtime_submission_invalid_reasons
            .is_empty()
    );
}

#[test]
fn scenario_locks_require_exact_agentx_fast_profile_policy() {
    let config = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "agentx_fast": true,
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public",
            "name": "weka_hf",
            "format": "weka_hf",
            "source": {"type": "hugging_face", "dataset": aiperf_core::model::report::agentx_provenance::AGENTX_WEKA_HF_REPO},
            "cache_bust": {"target": "first_turn_prefix"}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 1,
            "requests": null,
            "duration": 1200,
            "warmup_requests_per_lane": 1,
            "timing_mode": "agentic_replay"
        }],
        "system_idle_gap_cap_seconds": 10.0
    });
    let cfg = serde_json::from_value(config).unwrap();
    assert!(validate_effective_scenario_locks(&cfg).is_ok());

    let mut invalid = serde_json::to_value(&cfg).unwrap();
    invalid["phases"][0]["duration"] = serde_json::json!(900);
    let invalid_cfg = serde_json::from_value(invalid).unwrap();
    let error = validate_effective_scenario_locks(&invalid_cfg).unwrap_err();
    assert!(
        error.to_string().contains("profiling duration=1200s"),
        "{error:#}"
    );
}

/// Oracle `infer_legacy_phase_kind`: the
/// scenario-lock validator classifies the profiling role through the same
/// exact, case-sensitive canonical-name inference as the aligned
/// timing-mode defaulters (`profile.rs::apply_scenario_timing_mode`,
/// `canonical_plan.rs::materialize_phases`). On this input the defaulters
/// stamp nothing on the kindless case-variant phase, so the validator never
/// reports `requires profiling timing_mode=agentic_replay` for it. Because
/// that phase would still execute as profiling outside the locks, the
/// validator refuses it by name instead — ahead of, and regardless of,
/// `unsafe_override` — and admits it once it is excluded from results
/// (the warmup fallback).
#[test]
fn scenario_locks_classify_case_variant_kindless_phases_as_kindless() {
    let config = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public",
            "name": "weka_hf",
            "format": "weka_hf",
            "source": {"type": "hugging_face", "dataset": aiperf_core::model::report::agentx_provenance::AGENTX_WEKA_HF_REPO},
            "cache_bust": {"target": "first_turn_prefix"}
        }],
        "phases": [
            {"exclude_from_results": false, "seamless": false,
                "name": "main", "kind": "profiling", "type": "concurrency",
                "concurrency": 1, "requests": 1, "duration": 900,
                "timing_mode": "agentic_replay"
            },
            // Kindless case-variant: carries no timing_mode and a
            // below-minimum duration — exactly what the aligned
            // defaulters leave behind.
            {"exclude_from_results": false, "seamless": false, "name": "Profiling", "type": "concurrency", "concurrency": 1, "requests": 1}
        ],
        "system_idle_gap_cap_seconds": 10.0
    });
    let mut excluded = config.clone();
    let cfg = serde_json::from_value(config).unwrap();
    let error = validate_effective_scenario_locks(&cfg)
        .unwrap_err()
        .to_string();
    assert!(
        error.starts_with("Phase 'Profiling' has no kind")
            && error.contains("timing_mode=agentic_replay lock")
            && error.contains("set `kind: profiling`, or set `exclude_from_results: true`")
            && !error.contains("requires profiling timing_mode"),
        "{error}"
    );
    let mut bypassed = cfg.clone();
    bypassed.unsafe_override = true;
    let error = validate_effective_scenario_locks(&bypassed)
        .unwrap_err()
        .to_string();
    assert!(
        error.starts_with("Phase 'Profiling' has no kind"),
        "{error}"
    );

    excluded["phases"][1]["exclude_from_results"] = serde_json::json!(true);
    let cfg = serde_json::from_value(excluded).unwrap();
    assert!(
        validate_effective_scenario_locks(&cfg).is_ok(),
        "an excluded kindless phase runs as warmup, outside the profiling locks"
    );
}

/// An explicit kind still wins over any name case — a
/// kind-typed profiling phase named with a case variant keeps the
/// scenario locks (kind-typed behavior is unchanged).
#[test]
fn scenario_locks_still_bind_kind_typed_case_variant_names() {
    let config = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public",
            "name": "weka_hf",
            "format": "weka_hf",
            "source": {"type": "hugging_face", "dataset": aiperf_core::model::report::agentx_provenance::AGENTX_WEKA_HF_REPO},
            "cache_bust": {"target": "first_turn_prefix"}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "Profiling", "kind": "profiling", "type": "concurrency",
            "concurrency": 1, "requests": 1, "duration": 900
        }],
        "system_idle_gap_cap_seconds": 10.0
    });
    let cfg = serde_json::from_value(config).unwrap();
    let error = validate_effective_scenario_locks(&cfg).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires profiling timing_mode=agentic_replay"),
        "{error:#}"
    );
}

/// The `agentx_fast` profiling-phase check shares the same
/// case-sensitive classification — a kindless case-variant name does not
/// satisfy the profiling-phase requirement. The scenario lock refuses such a
/// phase first (it would run as profiling outside the scenario's timing
/// lock), so the config is refused before `agentx_fast` is consulted.
#[test]
fn agentx_fast_does_not_count_case_variant_kindless_phases() {
    let config = serde_json::json!({
        "scenario": "inferencex-agentx-mvp",
        "agentx_fast": true,
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
            "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1, "extra": {},
            "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false},
        "datasets": [{"sampling": "sequential", "options": {},
            "type": "public",
            "name": "weka_hf",
            "format": "weka_hf",
            "source": {"type": "hugging_face", "dataset": aiperf_core::model::report::agentx_provenance::AGENTX_WEKA_HF_REPO},
            "cache_bust": {"target": "first_turn_prefix"}
        }],
        "phases": [{"exclude_from_results": false, "seamless": false,
            "name": "Profiling",
            "type": "concurrency",
            "concurrency": 1,
            "requests": null,
            "duration": 1200,
            "warmup_requests_per_lane": 1,
            "timing_mode": "agentic_replay"
        }],
        "system_idle_gap_cap_seconds": 10.0
    });
    let cfg = serde_json::from_value(config).unwrap();
    let error = validate_effective_scenario_locks(&cfg).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("has no kind and is not the canonical 'profiling' phase"),
        "{error:#}"
    );
}

#[test]
fn report_commit_failure_retains_authoritative_report_path() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let calls = Arc::new(AtomicUsize::new(0));
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);

    let mut prepared = outcome(calls.clone(), true);
    prepared.native_report.summary.run_origin_utc_ns = Some(123);
    prepared.native_report.summary.incomplete_reason = Some("degraded worker coverage".to_owned());
    let error = transaction.commit_authoritative(prepared).unwrap_err();
    assert!(
        !error
            .to_string()
            .contains("committed report failure metadata")
    );
    let metadata = committed_failure_run_metadata(&error);
    assert_eq!(
        metadata[aiperf_core::protocol::runner_v2::RUN_ORIGIN_UTC_NS_METADATA],
        "123"
    );
    assert_eq!(
        metadata[aiperf_core::protocol::runner_v2::INCOMPLETE_REASON_METADATA],
        "degraded worker coverage"
    );
    let failure = error
        .downcast_ref::<PostCommitReportFailure>()
        .expect("the durable report path must survive a later lifecycle failure");

    assert_eq!(failure.code, "report_commit_failed");
    assert_eq!(failure.report_path, report_path);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(failure.report_path.is_file());
}

#[tokio::test(flavor = "current_thread")]
async fn lifecycle_commit_failure_is_a_reporting_failure_after_durable_write() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let calls = Arc::new(AtomicUsize::new(0));

    let error = persist_prepared_report(
        outcome(calls.clone(), true),
        run_metadata(),
        &report_path,
        root.path(),
        &aiperf_core::model::report::export_config::ExportConfig::default(),
        &aiperf_results::export::ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register"),
    )
    .await
    .unwrap_err();

    assert_eq!(error.code, "report_commit_failed");
    assert_eq!(
        error.message,
        "post-persistence report lifecycle commit failed: fixture report commit failure"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(report_path.is_file());
}

fn coordinator_report_transaction<'a>(
    report_path: &'a Path,
    artifact_dir: &'a Path,
    export: &'a mut aiperf_core::model::report::export_config::ExportConfig,
    exporters: &'a aiperf_results::export::ExporterRegistry,
) -> CoordinatorReportTransaction<'a> {
    CoordinatorReportTransaction {
        cancellation: None,
        report_run_metadata: run_metadata(),
        report_path,
        export_dir: artifact_dir,
        export,
        exporters,
        agentx_fast: false,
        scenario_submission: None,
        recorded_replay_provenance: None,
        defer_request_outcome: false,
        report_secret_values: Default::default(),
    }
}

/// The coordinator applies its secret inventory to the native report before
/// the write-once commit: a secret restored into the endpoint path never
/// reaches the written `aiperf-v2.json`, neither in a series `endpoint_url`
/// nor in summary metadata, `endpoint_info` keys included.
#[test]
fn committed_report_redacts_inventory_secrets_from_series_and_summary_metadata() {
    use aiperf_core::model::metrics::sidecar::{SidecarMetric, SidecarSeries, SidecarStats};
    use aiperf_core::model::report::report_output::{
        ReportGpuTelemetryFailure, ReportGpuTelemetryStatus, ReportServerMetricsEndpointInfo,
        ReportServerMetricsMetadata, ReportSummary,
    };
    const SECRET: &str = "tenant-path-secret-5e8b";
    let url = format!("http://127.0.0.1:8000/{SECRET}/metrics");
    let mut metrics = aiperf_core::model::metrics::AccumulatorSummary::new();
    metrics.insert_finite(
        aiperf_core::model::report::metric_tag::MetricTagId::RequestCount,
        1.0,
    );
    let native_report = aiperf_core::model::metrics::NativeReport::from_outcome(
        &metrics,
        &aiperf_core::model::metrics::RunOutcome {
            summary: ReportSummary {
                endpoints_configured: vec![url.clone()],
                endpoints_successful: vec![url.clone()],
                server_metrics: Some(ReportServerMetricsMetadata {
                    endpoints_configured: vec![url.clone()],
                    endpoints_successful: vec![url.clone()],
                    endpoint_info: BTreeMap::from([(
                        url.clone(),
                        ReportServerMetricsEndpointInfo {
                            total_fetches: 1,
                            first_fetch_ns: 1,
                            last_fetch_ns: 1,
                            avg_fetch_latency_ms: 1.0,
                            unique_updates: 1,
                            first_update_ns: 1,
                            last_update_ns: 1,
                            duration_seconds: 0.0,
                            avg_update_interval_ms: 0.0,
                            median_update_interval_ms: None,
                        },
                    )]),
                    ..Default::default()
                }),
                gpu_telemetry: Some(ReportGpuTelemetryStatus {
                    enabled: true,
                    endpoints_configured: vec![url.clone()],
                    endpoints_reachable: vec![url.clone()],
                    failures: vec![ReportGpuTelemetryFailure::once(
                        url.clone(),
                        "fetch",
                        "timeout",
                    )],
                    ..Default::default()
                }),
                ..Default::default()
            },
            server_metrics: BTreeMap::from([(
                "fixture_requests_total".to_owned(),
                SidecarMetric::new(
                    None,
                    vec![SidecarSeries {
                        labels: None,
                        endpoint_url: Some(url.clone()),
                        stats: SidecarStats::Counter {
                            total: aiperf_core::model::metrics::MetricValue::Finite(1.0),
                            rate: None,
                            rate_avg: None,
                            rate_min: None,
                            rate_max: None,
                            rate_std: None,
                        },
                        timeslices: Vec::new(),
                    }],
                ),
            )]),
            ..Default::default()
        },
    );
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    transaction.report_secret_values =
        aiperf_core::model::exchange::redact::SecretValues::new([SECRET.to_owned()]);

    transaction
        .commit_authoritative(PreparedRunOutcome {
            native_report,
            ..classify_fixture()
        })
        .unwrap();

    let written = std::fs::read_to_string(&report_path).unwrap();
    assert!(
        written.contains("http://127.0.0.1:8000/"),
        "the endpoint itself is still reported: {written}"
    );
    assert!(!written.contains(SECRET), "{written}");
    let report: serde_json::Value = serde_json::from_str(&written).unwrap();
    let series_url = report["server_metrics"]["fixture_requests_total"]["series"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|series| series["endpoint_url"].as_str())
        .expect("the endpoint series is persisted");
    let info = report["summary"]["server_metrics"]["endpoint_info"]
        .as_object()
        .unwrap();
    assert_eq!(
        info.keys().map(String::as_str).collect::<Vec<_>>(),
        [series_url],
        "endpoint_info keys stay string-equal to the series URL"
    );
}

/// A worker slice covers only its own share of the run, so it defers the
/// request tally and both profile-metric coverage outcomes (a computed
/// shortfall and an unvalidatable phase) to the controller's merged verdict;
/// an operational fault stays fatal. Only a single-process run judges here.
#[test]
fn worker_slice_defers_request_tally_and_coverage_failures() {
    for defer in [false, true] {
        for coverage_validation in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("aiperf-v2.json");
            let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
            let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
                .expect("built-in exporters register");
            let mut transaction =
                coordinator_report_transaction(&path, root.path(), &mut export, &exporters);
            transaction.defer_request_outcome = defer;
            let mut outcome = classify_fixture();
            outcome
                .native_report
                .metrics
                .insert("error_request_count".into(), counter_metric(4.0));
            outcome.native_report.errors = vec![grouped_error(
                if coverage_validation {
                    "ProfileMetricCoverageValidationError"
                } else {
                    "HttpError"
                },
                4,
            )];
            outcome.native_report.profile_metric_coverage =
                vec![aiperf_core::model::metrics::ProfileMetricDurationCoverage {
                    phase_name: "profiling".to_owned(),
                    expected_duration_seconds: 900.0,
                    required_ratio: 0.95,
                    ttft_ratio: 0.01,
                    inter_token_latency_ratio: 0.0,
                }];
            let committed = transaction.commit_authoritative(outcome).unwrap();
            assert!(path.is_file());
            assert_eq!(
                committed.profile_metric_coverage_failed.is_some(),
                !defer,
                "defer={defer}"
            );
            match (defer, coverage_validation) {
                (true, _) => assert!(
                    committed.run_outcome_failure.is_none(),
                    "a worker slice defers coverage_validation={coverage_validation}"
                ),
                (false, true) => assert_eq!(
                    committed.run_outcome_failure.unwrap().code,
                    "profile_metric_coverage_validation_failed"
                ),
                (false, false) => assert_eq!(
                    committed.run_outcome_failure.unwrap().code,
                    "all_requests_failed"
                ),
            }
        }
    }
}

/// The gate is a request-outcome verdict, so it is consulted only when the
/// run has no request-outcome failure of its own. A run that cancelled
/// every request reports the cancellation, not the gate: the cancellation
/// is the cause a user acts on, and the gate's tally describes a run that
/// did send its plan.
#[test]
fn a_request_outcome_failure_outranks_the_plan_fidelity_gate() {
    let gate_message =
        "plan-fidelity gate failed over 5 planned request(s): 5 request(s) failed".to_owned();

    // Every request cancelled: `classify_request_outcome` fires, so the
    // gate's own verdict is never reached.
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("native-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    let mut cancelled = classify_fixture();
    cancelled
        .native_report
        .metrics
        .insert("error_request_count".to_owned(), counter_metric(5.0));
    cancelled.native_report.errors = vec![grouped_error("RequestCancellationError", 5)];
    cancelled.native_report.summary.plan_fidelity_violation = Some(gate_message.clone());
    let committed = transaction.commit_authoritative(cancelled).unwrap();
    let failure = committed
        .run_outcome_failure
        .expect("an all-cancelled run fails");
    assert_eq!(
        failure.code,
        "all_requests_cancelled",
        "the cancellation outranks the gate: {}",
        failure.message()
    );

    // The converse: with a success in the tally the run has no
    // request-outcome failure, so the gate's verdict is the one reported.
    // Without this half the test above would pass on a chain that dropped
    // the gate entirely.
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("native-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    let mut gated = classify_fixture();
    gated
        .native_report
        .metrics
        .insert("request_count".to_owned(), counter_metric(3.0));
    gated
        .native_report
        .metrics
        .insert("error_request_count".to_owned(), counter_metric(2.0));
    gated.native_report.summary.plan_fidelity_violation = Some(gate_message.clone());
    let committed = transaction.commit_authoritative(gated).unwrap();
    let failure = committed
        .run_outcome_failure
        .expect("a gated run fails on the gate");
    assert_eq!(failure.code, "plan_fidelity_gate_failed");
    assert_eq!(failure.message(), gate_message.as_str());
}

#[test]
fn report_cancellation_boundary_retains_identical_persisted_and_exported_disposition() {
    for cancel_before_commit in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let report_path = root.path().join("aiperf-v2.json");
        let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
        export.genai_perf.enabled = true;
        export.genai_perf.json = true;
        let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register");
        let source = aiperf_core::clock::cancellation::RunCancellation::new();
        let mut transaction =
            coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
        transaction.cancellation = Some(source.clone());
        if cancel_before_commit {
            source.cancel();
        }
        // A cancelled run with profiling records still exports; the
        // no-results guard owns the empty-list case.
        let mut fixture = outcome(Arc::new(AtomicUsize::new(0)), false);
        fixture
            .native_report
            .metrics
            .insert("request_count".to_owned(), counter_metric(3.0));
        let committed = transaction.commit_authoritative(fixture).unwrap();
        assert_eq!(
            committed.native_report.summary.was_cancelled,
            cancel_before_commit
        );
        // This interruption arrives during the post-commit exporter tail.
        source.cancel();
        let receipt = transaction.finish(committed).unwrap();
        assert_eq!(receipt.was_cancelled, cancel_before_commit);
        let native: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
        let exported: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.path().join("profile_export_aiperf.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(native["summary"]["was_cancelled"], cancel_before_commit);
        assert_eq!(exported["was_cancelled"], cancel_before_commit);
    }
}

#[test]
fn cancelled_report_with_export_fault_retains_cancellation_in_partial_marker() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    export.genai_perf.enabled = true;
    export.genai_perf.json = true;
    export.genai_perf.csv = true;
    std::fs::create_dir(root.path().join("profile_export_aiperf.csv")).unwrap();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let source = aiperf_core::clock::cancellation::RunCancellation::new();
    source.cancel();
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    transaction.cancellation = Some(source);
    // Profiling records keep this a cancelled run with an export.
    let mut fixture = outcome(Arc::new(AtomicUsize::new(0)), false);
    fixture
        .native_report
        .metrics
        .insert("request_count".to_owned(), counter_metric(3.0));
    let committed = transaction.commit_authoritative(fixture).unwrap();
    let receipt = transaction.finish(committed).unwrap();
    assert!(receipt.was_cancelled);
    assert!(!receipt.failed_exporters.is_empty());
    let results_root =
        aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap();
    let marker = commit_receipt_partial_marker(&results_root, &receipt).unwrap();
    let marker: serde_json::Value =
        serde_json::from_slice(&std::fs::read(marker).unwrap()).unwrap();
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(report_path).unwrap()).unwrap();
    let exported: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.path().join("profile_export_aiperf.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["was_cancelled"], true);
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["was_cancelled"], report["summary"]["was_cancelled"]);
    assert_eq!(marker["was_cancelled"], exported["was_cancelled"]);
}

#[test]
fn operational_failure_commits_complete_results_but_oracle_skipped_exports_do_not() {
    let root = tempfile::tempdir().unwrap();
    let results_root =
        aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap();
    let failed = aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
        "failed_request_threshold",
        "failed request threshold exceeded",
    );
    assert!(
        commit_complete_results_marker(
            &results_root,
            RunOutcomeV2::Failed,
            Some(failed.message()),
            Some(&failed),
            false,
        )
        .unwrap()
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.path().join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["terminal_phase"], "Failed");
    assert_eq!(marker["terminal_error"], failed.message());
    assert_eq!(marker["partial"], false);

    let empty_root = tempfile::tempdir().unwrap();
    let empty_results_root =
        aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(empty_root.path()).unwrap();
    let empty = aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
        "no_requests_completed",
        "no requests completed",
    );
    assert!(
        !commit_complete_results_marker(
            &empty_results_root,
            RunOutcomeV2::Failed,
            Some(empty.message()),
            Some(&empty),
            false,
        )
        .unwrap()
    );
    assert!(
        !empty_root
            .path()
            .join(".aiperf_results_ready.json")
            .exists()
    );
}

#[test]
fn cancelled_failure_commits_cancelled_readiness_not_complete_readiness() {
    let root = tempfile::tempdir().unwrap();
    let results_root =
        aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap();
    let failed = aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
        aiperf_core::model::report::report_view::PLAN_FIDELITY_GATE_FAILED,
        "the plan-fidelity gate failed",
    );
    assert!(
        commit_complete_results_marker(
            &results_root,
            RunOutcomeV2::Cancelled,
            None,
            Some(&failed),
            false,
        )
        .unwrap()
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.path().join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["ready"], true);
    assert_eq!(marker["was_cancelled"], true);
    assert_eq!(marker["partial"], false);
    assert_eq!(marker["terminal_phase"], "Cancelled");
    assert!(marker.get("terminal_error").is_none());
}

#[test]
fn failed_export_terminal_preserves_partial_receipt_runtime_metadata() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let native = aiperf_core::model::metrics::NativeReport::new(
        &aiperf_core::model::metrics::AccumulatorSummary::new(),
        None,
    );
    let summary_observation =
        aiperf_results::export::summary_observation(&native, Default::default());
    let run_metadata = BTreeMap::from([
        (
            aiperf_core::protocol::runner_v2::RUN_ORIGIN_UTC_NS_METADATA.to_owned(),
            "1700000000000000000".to_owned(),
        ),
        (
            aiperf_core::protocol::runner_v2::INCOMPLETE_REASON_METADATA.to_owned(),
            "worker group 1 evicted".to_owned(),
        ),
    ]);
    let receipt = PreparedRunReceipt {
        was_cancelled: false,
        summary_observation,
        run_metadata,
        run_outcome_failure: None,
        deferred_execution_failure: None,
        profile_metric_coverage_failed: None,
        server_metrics_collection_stopped: false,
        failed_exporters: vec!["json".to_owned()],
        console_summary: None,
    };
    let results_root =
        aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap();
    commit_receipt_partial_marker(&results_root, &receipt).unwrap();
    let result = terminal_failure_after_report(
        None,
        &report_path,
        "export_failed",
        "primary exporter(s) failed: json",
        receipt.run_metadata,
        &Sequencer::new(),
    );
    let ResponseV2::Terminal(terminal) = result.response else {
        panic!("terminal required")
    };
    assert_eq!(
        terminal.run_metadata[aiperf_core::protocol::runner_v2::RUN_ORIGIN_UTC_NS_METADATA],
        "1700000000000000000"
    );
    assert_eq!(
        terminal.run_metadata[aiperf_core::protocol::runner_v2::INCOMPLETE_REASON_METADATA],
        "worker group 1 evicted"
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.path().join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["failed_exporters"], serde_json::json!(["json"]));
}

#[test]
fn cancelled_receipt_publishes_marker_and_keeps_export_failure_secondary() {
    for export_fault in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let report_path = root.path().join("aiperf-v2.json");
        let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
        export.genai_perf.enabled = true;
        export.genai_perf.json = true;
        export.genai_perf.csv = true;
        if export_fault {
            std::fs::create_dir(root.path().join("profile_export_aiperf.csv")).unwrap();
        }
        let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register");
        let source = aiperf_core::clock::cancellation::RunCancellation::new();
        source.cancel();
        let mut transaction =
            coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
        transaction.cancellation = Some(source);
        // Profiling records keep this a cancelled run with an export.
        let mut fixture = outcome(Arc::new(AtomicUsize::new(0)), false);
        fixture
            .native_report
            .metrics
            .insert("request_count".to_owned(), counter_metric(3.0));
        let committed = transaction.commit_authoritative(fixture).unwrap();
        let mut receipt = transaction.finish(committed).unwrap();
        receipt
            .run_metadata
            .insert("transport".into(), "http".into());
        receipt
            .run_metadata
            .insert("workload".into(), "concurrency".into());
        let results_root =
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap();
        let result = cancelled_receipt_terminal(
            receipt,
            &results_root,
            report_path,
            None,
            &Sequencer::new(),
        );
        assert_eq!(result.exit_code, 130);
        let ResponseV2::Terminal(terminal) = result.response else {
            panic!("terminal required")
        };
        assert_eq!(terminal.outcome, RunOutcomeV2::Cancelled);
        assert_eq!(terminal.errors[0].code, "cancelled");
        assert_eq!(terminal.run_metadata["transport"], "http");
        assert_eq!(terminal.run_metadata["workload"], "concurrency");
        assert_eq!(terminal.errors.len(), if export_fault { 2 } else { 1 });
        if export_fault {
            assert_eq!(terminal.errors[1].code, "export_failed");
        }
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.path().join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(marker["was_cancelled"], true);
        assert_eq!(marker["partial"], export_fault);
    }
}

#[test]
fn cancelled_no_results_run_skips_exports_and_console_summary() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    export.genai_perf.enabled = true;
    export.genai_perf.json = true;
    export.genai_perf.csv = true;
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let source = aiperf_core::clock::cancellation::RunCancellation::new();
    source.cancel();
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    transaction.cancellation = Some(source);
    let committed = transaction
        .commit_authoritative(outcome(Arc::new(AtomicUsize::new(0)), false))
        .unwrap();
    assert_eq!(
        committed
            .run_outcome_failure
            .as_ref()
            .map(|failure| failure.code),
        Some("no_requests_completed")
    );
    let receipt = transaction.finish(committed).unwrap();
    assert!(receipt.was_cancelled);
    assert!(receipt.failed_exporters.is_empty());
    assert!(receipt.console_summary.is_none());
    // The oracle's no-results guard returns before ExporterManager.
    assert!(!root.path().join("profile_export_aiperf.json").exists());
    assert!(!root.path().join("profile_export_aiperf.csv").exists());
    // The internal native-v2 report remains as diagnostics.
    assert!(report_path.exists());
    // The cancelled terminal publishes no readiness marker without results.
    let results_root =
        aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap();
    let result =
        cancelled_receipt_terminal(receipt, &results_root, report_path, None, &Sequencer::new());
    assert_eq!(result.exit_code, 130);
    assert!(!root.path().join(".aiperf_results_ready.json").exists());
}

#[test]
fn partial_execution_commits_incomplete_report_but_fails_before_every_ready_marker() {
    for successes in [0, 1] {
        for export_fault in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let report_path = root.path().join("aiperf-v2.json");
            let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
            export.genai_perf.enabled = true;
            export.genai_perf.json = true;
            export.genai_perf.csv = true;
            let export_failed = export_fault && successes > 0;
            if export_failed {
                std::fs::create_dir(root.path().join("profile_export_aiperf.csv")).unwrap();
            }
            let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
                .expect("built-in exporters register");
            let mut transaction =
                coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
            let calls = Arc::new(AtomicUsize::new(0));
            let mut prepared = outcome(calls.clone(), false);
            if successes > 0 {
                prepared
                    .native_report
                    .metrics
                    .insert("request_count".into(), counter_metric(1.0));
                assert!(
                    classify_request_outcome(&prepared.native_report, &report_path).is_none(),
                    "successful A would otherwise permit success"
                );
            }
            prepared.deferred_execution_failure =
                Some(crate::kernel::prepared_run::DeferredExecutionFailure::new(
                    &anyhow::anyhow!("second node materialization refused"),
                ));
            let committed = transaction.commit_authoritative(prepared).unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            let mut receipt = transaction.finish(committed).unwrap();
            assert_eq!(!receipt.failed_exporters.is_empty(), export_failed);
            assert!(!receipt.was_cancelled);
            let failure = receipt.deferred_execution_failure.take().unwrap();
            let result = partial_execution_failure_terminal(
                receipt,
                failure,
                &report_path,
                Some("partial".into()),
                &Sequencer::new(),
            );
            assert_eq!(result.exit_code, 1);
            let ResponseV2::Terminal(terminal) = result.response else {
                panic!("terminal required")
            };
            assert_eq!(terminal.outcome, RunOutcomeV2::Failed);
            assert!(!terminal.success);
            assert_eq!(terminal.stage, Some(FailureStageV2::Execution));
            assert_eq!(terminal.report_path.as_deref(), Some(report_path.as_path()));
            assert_eq!(terminal.errors[0].code, "execution_failed");
            assert!(
                terminal.errors[0]
                    .message
                    .contains("materialization refused")
            );
            assert_eq!(terminal.errors.len(), if export_failed { 2 } else { 1 });
            if export_failed {
                assert_eq!(terminal.errors[1].code, "export_failed");
            }
            if successes > 0 {
                let summary: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(root.path().join("profile_export_aiperf.json")).unwrap(),
                )
                .unwrap();
                assert_eq!(summary["is_complete"], false);
                assert_eq!(summary["was_cancelled"], false);
                assert!(
                    summary["incomplete_reason"]
                        .as_str()
                        .unwrap()
                        .contains("materialization refused")
                );
            } else {
                assert!(!root.path().join("profile_export_aiperf.json").exists());
            }
            let native: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
            assert!(
                native["summary"].get("incomplete_reason").is_none(),
                "native DTO is unchanged"
            );
            assert!(!root.path().join(".aiperf_results_ready.json").exists());
        }
    }
}

#[test]
fn partial_execution_commit_failure_never_produces_a_receipt_or_report_pointer() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    std::fs::create_dir(&report_path).unwrap();
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    let mut prepared = outcome(Arc::new(AtomicUsize::new(0)), false);
    prepared.deferred_execution_failure =
        Some(crate::kernel::prepared_run::DeferredExecutionFailure::new(
            &anyhow::anyhow!("execution refused"),
        ));
    prepared.native_report.summary.run_origin_utc_ns = Some(456);
    prepared.native_report.summary.incomplete_reason = Some("execution refused".to_owned());
    let error = transaction.commit_authoritative(prepared).unwrap_err();
    assert!(
        !error
            .to_string()
            .contains("committed report failure metadata")
    );
    let metadata = committed_failure_run_metadata(&error);
    assert!(
        metadata.is_empty(),
        "an ordinary pre-commit AlreadyExists error has no committed report metadata"
    );
    assert!(!report_path.is_file());
    assert!(!root.path().join("profile_export_aiperf.json").exists());
    assert!(!root.path().join(".aiperf_results_ready.json").exists());
}

#[test]
fn missing_coverage_start_fails_after_reports_and_exports_are_written() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    export.genai_perf.enabled = true;
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    let mut prepared = outcome(Arc::new(AtomicUsize::new(0)), false);
    prepared.native_report.errors.push(aiperf_core::model::report::report_output::ReportError {
        projection_parts: Vec::new(),
        code: None,
        error_type: "ProfileMetricCoverageValidationError".to_owned(),
        message: "Profiling metric coverage could not be validated for phase 'profiling' because its start time is unavailable.".to_owned(),
        cause: None,
        cause_chain: None,
        count: 1,
    });
    let committed = transaction.commit_authoritative(prepared).unwrap();
    let receipt = transaction.finish(committed).unwrap();
    assert_eq!(
        receipt.run_outcome_failure.unwrap().code,
        "profile_metric_coverage_validation_failed"
    );
    assert!(report_path.exists());
    assert!(root.path().join("profile_export_aiperf.json").exists());
}

#[test]
fn commit_authoritative_reports_failing_profile_metric_coverage() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);

    let mut prepared = outcome(Arc::new(AtomicUsize::new(0)), false);
    prepared.native_report.profile_metric_coverage =
        vec![aiperf_core::model::metrics::ProfileMetricDurationCoverage {
            phase_name: "profiling".to_owned(),
            expected_duration_seconds: 10.0,
            required_ratio: 0.5,
            ttft_ratio: 0.1,
            inter_token_latency_ratio: 0.2,
        }];

    let committed = transaction.commit_authoritative(prepared).unwrap();
    let receipt = transaction.finish(committed).unwrap();

    assert_eq!(
        receipt.profile_metric_coverage_failed,
        Some(vec![
            "Profiling metric coverage below the required 50.0% for phase 'profiling': TTFT=10.0%, inter-token latency=20.0% over the configured 10.0s duration. Neither latency signal extended into the final 5.0s before the nominal profiling end; check inference server logs for a stalled or unavailable server.".to_owned()
        ])
    );
}

#[test]
fn commit_authoritative_omits_coverage_failure_when_passing() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);

    let mut prepared = outcome(Arc::new(AtomicUsize::new(0)), false);
    prepared.native_report.profile_metric_coverage =
        vec![aiperf_core::model::metrics::ProfileMetricDurationCoverage {
            phase_name: "profiling".to_owned(),
            expected_duration_seconds: 10.0,
            required_ratio: 0.5,
            ttft_ratio: 0.9,
            inter_token_latency_ratio: 0.0,
        }];

    let committed = transaction.commit_authoritative(prepared).unwrap();
    let receipt = transaction.finish(committed).unwrap();

    assert_eq!(receipt.profile_metric_coverage_failed, None);
}

/// A run whose server-metrics collection stopped on the retained-history
/// budget keeps its authoritative report but terminates `Failed` with a
/// non-zero exit status, matching the oracle's run-level exit error.
#[test]
fn server_metrics_collection_stopped_terminates_failed_with_report() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);

    let prepared = outcome(Arc::new(AtomicUsize::new(0)), false);
    let committed = transaction.commit_authoritative(prepared).unwrap();
    let mut receipt = transaction.finish(committed).unwrap();
    receipt.server_metrics_collection_stopped = true;

    let result = server_metrics_collection_stopped_terminal(
        receipt.summary_observation,
        receipt.run_metadata,
        &report_path,
        Some("bench".into()),
        &Sequencer::new(),
    );
    assert_eq!(result.exit_code, 1);
    let ResponseV2::Terminal(terminal) = result.response else {
        panic!("terminal required");
    };
    assert_eq!(terminal.outcome, RunOutcomeV2::Failed);
    assert!(!terminal.success);
    assert_eq!(terminal.stage, Some(FailureStageV2::Execution));
    assert_eq!(terminal.report_path.as_deref(), Some(report_path.as_path()));
    assert_eq!(terminal.errors.len(), 1);
    assert_eq!(terminal.errors[0].code, "server_metrics_collection_stopped");
    assert!(
        terminal.errors[0]
            .message
            .contains("retained-history resource failure")
    );
}

#[test]
fn stopped_telemetry_commits_partial_before_coverage_verdict() {
    let root = tempfile::tempdir().unwrap();
    let results_root = aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path())
        .expect("prepare results root");
    let result = publish_stopped_partial_before_coverage(
        true,
        None,
        Some(&["coverage failed".to_owned()]),
        &results_root,
        false,
        PartialReadyTerminal {
            summary_observation: Default::default(),
            run_metadata: Default::default(),
            benchmark_id: Some("bench".into()),
            report_path: &root.path().join("aiperf-v2.json"),
        },
        &Sequencer::new(),
    );
    assert!(
        result.is_none(),
        "combined telemetry and coverage continues to the coverage arm"
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.path().join(".aiperf_results_ready.json")).expect("partial marker"),
    )
    .expect("marker JSON");
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["was_cancelled"], false);
    assert_eq!(
        marker["failed_exporters"][0],
        "server_metrics_collection_stopped"
    );
}

#[test]
fn stopped_telemetry_skips_oracle_export_no_marker() {
    let root = tempfile::tempdir().unwrap();
    let results_root = aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path())
        .expect("prepare results root");
    let outcome = aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
        "all_requests_failed",
        "all requests failed",
    );
    let result = publish_stopped_partial_before_coverage(
        true,
        Some(&outcome),
        None,
        &results_root,
        false,
        PartialReadyTerminal {
            summary_observation: Default::default(),
            run_metadata: Default::default(),
            benchmark_id: Some("bench".into()),
            report_path: &root.path().join("aiperf-v2.json"),
        },
        &Sequencer::new(),
    );
    assert!(result.is_none());
    assert!(!root.path().join(".aiperf_results_ready.json").exists());
}

#[test]
fn stopped_telemetry_marker_failure_preserves_typed_diagnostic() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("root");
    std::fs::create_dir(&root).unwrap();
    let results_root = aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(&root)
        .expect("prepare results root");
    std::fs::rename(&root, parent.path().join("moved")).expect("move original root");
    std::fs::write(&root, b"not a directory").expect("replace root with a regular file");
    let result = publish_stopped_partial_before_coverage(
        true,
        None,
        None,
        &results_root,
        false,
        PartialReadyTerminal {
            summary_observation: Default::default(),
            run_metadata: Default::default(),
            benchmark_id: Some("bench".into()),
            report_path: &root.join("aiperf-v2.json"),
        },
        &Sequencer::new(),
    )
    .expect("marker failure is a typed terminal, not a transport error");
    let ResponseV2::Terminal(terminal) = result.response else {
        panic!("terminal required");
    };
    assert_eq!(terminal.errors[0].code, "results_ready_marker_failed");
    assert_eq!(terminal.stage, Some(FailureStageV2::Reporting));
    assert_eq!(
        terminal.report_path.as_deref(),
        Some(root.join("aiperf-v2.json").as_path())
    );
}

#[test]
fn commit_authoritative_scopes_incomplete_replay_runtime_reasons_to_scenarios() {
    for has_scenario in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let report_path = root.path().join("aiperf-v2.json");
        let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
        if has_scenario {
            export.genai_perf.envelope.submission = Some(
                aiperf_core::model::report::aggregate_output::ScenarioSubmission {
                    scenario: "recorded-agent-default".to_owned(),
                    submission_valid: true,
                    submission_invalid_reasons: Vec::new(),
                },
            );
        }
        let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register");
        let mut transaction =
            coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
        let mut prepared = outcome(Arc::new(AtomicUsize::new(0)), false);
        prepared.recorded_replay_complete = Some(false);

        transaction.commit_authoritative(prepared).unwrap();

        let envelope = &export.genai_perf.envelope;
        if has_scenario {
            assert_eq!(
                envelope.runtime_submission_invalid_reasons,
                ["incomplete_replay"]
            );
            assert!(!envelope.submission.as_ref().unwrap().submission_valid);
        } else {
            assert!(envelope.submission.is_none());
            assert!(envelope.runtime_submission_invalid_reasons.is_empty());
        }
    }
}

#[test]
fn commit_authoritative_attaches_agentx_fast_outcome_to_oracle_metadata() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let provenance = aiperf_core::model::report::agentx_provenance::AgentxProvenance::new(
        aiperf_core::model::report::agentx_provenance::INFERENCEX_AGENTX_SCENARIO,
        None,
        vec![
            "scenario_lock_outcome_unavailable".to_owned(),
            "coverage_outcome_unavailable".to_owned(),
        ],
        aiperf_core::model::report::agentx_provenance::AgentxDatasetProvenance {
            source_type: "public".to_owned(),
            ..Default::default()
        },
        aiperf_core::model::report::agentx_provenance::AgentxReplayProvenance {
            assistant_response_mode: "recorded".to_owned(),
            execution_variant: "fast".to_owned(),
            cache_bust_target: Some("first_turn_prefix".to_owned()),
        },
        aiperf_core::model::report::agentx_provenance::AgentxTimingProvenance {
            execution_mode: "agentic_replay".to_owned(),
            profile_duration_seconds: Some(1200.0),
            warmup_requests_per_lane: Some(1),
            ..Default::default()
        },
        aiperf_core::model::report::agentx_provenance::AgentxTimeoutProvenance::default(),
        None,
        "blake3:test",
        None,
        None,
        None,
    );
    export.genai_perf.envelope.run_info = Some(provenance.to_run_info());
    export.genai_perf.enabled = true;
    export.genai_perf.json = true;
    export.genai_perf.envelope.submission = Some(
        aiperf_core::model::report::aggregate_output::ScenarioSubmission {
            scenario: aiperf_core::model::report::agentx_provenance::INFERENCEX_AGENTX_SCENARIO
                .to_owned(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        },
    );
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction = CoordinatorReportTransaction {
        cancellation: None,
        report_run_metadata: run_metadata(),
        report_path: &report_path,
        export_dir: root.path(),
        export: &mut export,
        exporters: &exporters,
        agentx_fast: true,
        scenario_submission: None,
        recorded_replay_provenance: None,
        defer_request_outcome: false,
        report_secret_values: Default::default(),
    };

    let mut prepared = outcome(Arc::new(AtomicUsize::new(0)), false);
    prepared
        .native_report
        .metrics
        .insert("request_count".to_owned(), counter_metric(1.0));
    prepared.native_report.profile_metric_coverage =
        vec![aiperf_core::model::metrics::ProfileMetricDurationCoverage {
            phase_name: "profiling".to_owned(),
            expected_duration_seconds: 1200.0,
            required_ratio: 0.95,
            ttft_ratio: 0.97,
            inter_token_latency_ratio: 0.92,
        }];
    let committed = transaction.commit_authoritative(prepared).unwrap();
    transaction.finish(committed).unwrap();

    let json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.path().join("profile_export_aiperf.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(json["metadata"]["submission_valid"], false);
    assert_eq!(
        json["metadata"]["submission_invalid_reasons"],
        serde_json::json!(["agentx_fast", "non_comparable",])
    );
    assert_eq!(
        json["metadata"]["metric_duration_coverage"][0]["phase_name"],
        "profiling"
    );
    assert!(json["run_info"].get("agentx").is_none());
}

#[test]
fn finished_receipt_carries_summary_from_the_finalized_report() {
    let root = tempfile::tempdir().unwrap();
    let report_path = root.path().join("aiperf-v2.json");
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let mut transaction =
        coordinator_report_transaction(&report_path, root.path(), &mut export, &exporters);
    let mut prepared = outcome(Arc::new(AtomicUsize::new(0)), false);
    prepared
        .native_report
        .metrics
        .insert("request_count".to_owned(), counter_metric(3.0));

    let committed = transaction.commit_authoritative(prepared).unwrap();
    let receipt = transaction.finish(committed).unwrap();

    let metric = &receipt.summary_observation.metrics["request_count"];
    assert_eq!(metric.unit, "");
    // Counter projections are avg-only: the receipt summary carries the
    // counter's total as Avg and omits Min/Max/Sum rather than replaying
    // the total.
    assert_eq!(
        metric.stats,
        BTreeMap::from([(
            aiperf_core::model::report::aggregate_output::SummaryStat::Avg,
            3.0
        )])
    );
}

#[test]
fn every_worker_group_prepares_the_content_server_spec() {
    // Publication intent is run-wide: every group keeps the content-server
    // spec so its publisher can mint the primary's URLs; serving/persisting
    // stays primary-only via the runtime-derived group identity checked at
    // the consumption points, not via prepared-set filtering.
    let sidecars: aiperf_workloads::input::execution_input::SidecarSpecV2 =
        serde_json::from_value(serde_json::json!({
            "content_server": {
                "host": "127.0.0.1",
                "port": 8080,
                "max_tracked_records": 16
            },
            "gpu_telemetry": {"sources": []},
            "network_latency": {"mean_rtt_ns": 1.0},
            "server_metrics": {"url": "http://metrics.test"},
            "live_streaming": {
                "otel": {
                    "metrics_url": "http://collector.test/v1/metrics",
                    "stream_metrics_enabled": true
                }
            }
        }))
        .unwrap();

    let ids: Vec<_> = sidecars
        .authored_inputs()
        .into_iter()
        .map(|input| input.id)
        .collect();

    assert_eq!(
        ids,
        vec![
            aiperf_core::protocol::sidecar_input::CONTENT_SERVER_SIDECAR_ID,
            aiperf_core::protocol::sidecar_input::GPU_TELEMETRY_SIDECAR_ID,
            aiperf_core::protocol::sidecar_input::NETWORK_LATENCY_SIDECAR_ID,
            aiperf_core::protocol::sidecar_input::SERVER_METRICS_SIDECAR_ID,
            aiperf_core::protocol::sidecar_input::LIVE_STREAMING_SIDECAR_ID,
        ]
    );
}

#[test]
fn diagnostic_failure_never_exposes_an_authoritative_report() {
    let artifact = RunDiagnosticArtifactV2 {
        kind: "archive_failure_diagnostic".to_owned(),
        relative_path: "archive-failure-diagnostic.json".into(),
        content_hash: format!("blake3:{}", "a".repeat(64)),
    };

    let sequencer = Sequencer::new();
    let result = terminal_failure_with_artifacts(
        format!("blake3:{}", "b".repeat(64)),
        Some("watch-1".to_owned()),
        FailureStageV2::Reporting,
        "archive_remote_finalization_failed",
        "remote archive unavailable",
        vec![artifact.clone()],
        1,
        &sequencer,
    );

    let ResponseV2::Terminal(terminal) = result.response else {
        panic!("expected a terminal response");
    };
    assert!(!terminal.success);
    assert_eq!(terminal.report_path, None);
    assert_eq!(terminal.stage, Some(FailureStageV2::Reporting));
    assert_eq!(terminal.diagnostic_artifacts, vec![artifact]);
}

#[cfg(feature = "mlflow")]
#[tokio::test(flavor = "current_thread")]
async fn mlflow_live_uses_the_final_export_subdirectory_identity() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path().join("mlruns");
            let artifact_root = temp.path().join("artifacts");
            std::fs::create_dir_all(&artifact_root).unwrap();
            let export_dir = {
                let _guard = EXPORT_SUBDIR_ENV_LOCK
                    .get_or_init(Default::default)
                    .lock()
                    .unwrap();
                let _subdir = EnvVarRestore::set("AIPERF_EXPORT_SUBDIR", "final-export");
                crate::runtime::coordinator::export_artifact_dir(&artifact_root)
            };
            let config = MlflowExportConfig {
                enabled: true,
                tracking_uri: Some(format!("file://{}", root.display())),
                benchmark_id: Some("runtime-mlflow-subdir".to_string()),
                ..MlflowExportConfig::default()
            };
            let clock: Rc<dyn Clock> = crate::kernel::event_clock::EventClock::new();
            let run = NativeMlflowLiveRun::prepare(config, export_dir.clone(), clock, 1);

            run.activate().await;
            assert!(
                export_dir.join("mlflow_export.json").exists(),
                "live metadata must be visible to final export at its redirected directory"
            );
            assert!(
                !artifact_root.join("mlflow_export.json").exists(),
                "live identity must not be split across artifact-root and export subdirectory"
            );

            run.force_seal();
            run.release_after_report_commit().await;

            let meta = std::fs::read_to_string(one_run_dir(&root).join("meta.yaml")).unwrap();
            assert!(
                meta.contains("status: 1"),
                "normal completion remains active for final export to close the reused run"
            );
        })
        .await;
}

#[cfg(feature = "mlflow")]
static EXPORT_SUBDIR_ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> =
    std::sync::OnceLock::new();

#[cfg(feature = "mlflow")]
fn one_run_dir(root: &Path) -> PathBuf {
    let experiment_dir = std::fs::read_dir(root)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.is_dir() && !path.file_name().unwrap().to_string_lossy().starts_with('.'))
        .expect("MLflow experiment directory");
    let runs = std::fs::read_dir(experiment_dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    assert_eq!(runs.len(), 1, "runtime owns exactly one local MLflow run");
    runs.into_iter().next().unwrap()
}

/// The warm-archive refusal for a verbatim system prompt on a raw-payload
/// dataset must fire on a restored linear plan and stay silent otherwise.
///
/// The composing path carries its own guard; this covers the archive-restoring
/// path, where an archive whose snapshot was created with a different config
/// could otherwise let the prompt be silently dropped. Either outcome is a
/// defect — refusing every warm run with a system prompt, or the guard
/// vanishing — and must fail here.
#[test]
fn restored_linear_refuses_a_verbatim_system_prompt_on_a_raw_body() {
    use crate::phase::execute::plan::NativeDatasetPlan;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use aiperf_workloads::dataset::Dataset;
    use aiperf_workloads::dataset::model::{Conversation, ConversationContextMode, Turn};
    use aiperf_workloads::input::dataset_input::PreparedDatasetInput;

    fn run_with_system_prompt(present: bool) -> aiperf_core::config::model::BenchmarkRun {
        let mut run = crate::runtime::registry::fixtures::endpoint_run(serde_json::json!({}));
        run.cfg.datasets = Some(vec![
            serde_json::from_value(serde_json::json!({
                "type": "file",
                "sampling": "sequential",
                "options": {},
                "system_prompt": present.then_some("verbatim"),
            }))
            .expect("file dataset decodes"),
        ]);
        run
    }

    fn linear(raw_body: bool) -> NativeDatasetPlan {
        let mut segments = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("session");
        if raw_body {
            let raw = segments
                .intern_raw(br#"{"messages":[]}"#)
                .expect("raw body interns");
            conversation.turns.push(Turn {
                body: Turn::dispatch_body(Some(raw), None, &[]),
                ..Turn::default()
            });
        } else {
            // A structured `messages` row is not a raw dispatch body, so the
            // prompt still reaches the wire through endpoint formatting.
            let messages = segments
                .intern_raw(br#"[{"role":"user","content":"hi"}]"#)
                .expect("messages intern");
            conversation.turns.push(Turn {
                raw_messages: Some(messages),
                ..Turn::default()
            });
        }
        let dataset = Dataset::new(
            vec![conversation],
            Arc::new(segments.freeze().expect("segment store seals")),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::default(),
        )
        .expect("dataset constructs");
        NativeDatasetPlan::PreparedLinear(PreparedDatasetInput {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            detected_input_format: None,
            random_seed: None,
            default_output_tokens: 1,
            skip_inputs_json: false,
            cache_bust_target: None,
            cache_bust_media_uuids: false,
            agentic_cache_bust_target: None,
            agentic_trees: Arc::default(),
            agentic_lanes: Arc::default(),
            warmup_handoff:
                aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
            remote_provenance: None,
            end_conversation_on_truncation: false,
        })
    }

    let error = refuse_verbatim_system_prompt_on_restored_linear(
        &run_with_system_prompt(true),
        &linear(true),
    )
    .expect_err("a raw body plus a verbatim system prompt must be refused");
    assert_eq!(
        error.to_string(),
        aiperf_workloads::dataset::runtime_dataset::VERBATIM_SYSTEM_PROMPT_RAW_PAYLOAD_ERROR
    );

    // A structured turn still receives the prompt through endpoint formatting.
    refuse_verbatim_system_prompt_on_restored_linear(&run_with_system_prompt(true), &linear(false))
        .expect("a structured turn keeps the verbatim system prompt");
    // No prompt: nothing can be dropped.
    refuse_verbatim_system_prompt_on_restored_linear(&run_with_system_prompt(false), &linear(true))
        .expect("a raw body without a system prompt is supported");
}

/// The production call sites of [`Coordinator::validate_run_static`] must match
/// the declared inventory, and every doc comment that enumerates the seam must
/// name every declared surface.
///
/// A copy of the "which commands run static admission" list drifts silently
/// when a new caller is routed through the seam. This pins the one copy to the
/// call graph: a new caller fails here until it is declared, and a doc comment
/// that enumerates the seam fails here until it names `config expand`.
#[test]
fn static_admission_inventory_matches_the_call_graph() {
    let mut found = Vec::new();
    for_each_production_source(|path, source| {
        let count = production_call_count(source);
        if count > 0 {
            found.push((path.to_owned(), count));
        }
    });
    found.sort();
    let mut declared: Vec<(String, usize)> = STATIC_ADMISSION_CALL_SITES
        .iter()
        .map(|(path, count)| ((*path).to_owned(), *count))
        .collect();
    declared.sort();
    assert_eq!(
        found, declared,
        "the production call-site inventory of Coordinator::validate_run_static drifted; \
         add or bump the entry in STATIC_ADMISSION_CALL_SITES and name the surface it \
         represents in STATIC_ADMISSION_SURFACES"
    );

    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = std::fs::read_to_string(root.join("crates/engine/src/runtime/coordinator.rs"))
        .expect("read the coordinator source");
    let doc = doc_comment_above(&source, "    pub fn validate_run_static(")
        .expect("Coordinator::validate_run_static carries a doc comment");
    for surface in STATIC_ADMISSION_SURFACES {
        assert!(
            doc.contains(surface),
            "Coordinator::validate_run_static's doc must name {surface:?}; it reads:\n{doc}"
        );
    }

    // `config expand` reaches the seam, so it is a surface every enumeration
    // of the seam must name.
    let mut stale = Vec::new();
    for_each_production_source(|path, source| {
        for block in doc_blocks(source) {
            if !block.contains("validate_run_static") {
                continue;
            }
            let named = STATIC_ADMISSION_SURFACES
                .iter()
                .filter(|surface| block.contains(**surface))
                .count();
            if named >= 2 && !block.contains("config expand") {
                stale.push(format!("{path}: {block}"));
            }
        }
    });
    assert!(
        stale.is_empty(),
        "these doc comments enumerate Coordinator::validate_run_static's surfaces \
         without naming `config expand`: {stale:#?}"
    );
}

/// Visit every production Rust source file under `crates/` as
/// `(repository-relative path, contents)`.
///
/// Integration suites (`tests/`), unit-test modules (`tests.rs`, `*_tests.rs`)
/// and benches are not production surfaces and are skipped. The relative path is
/// carried down the walk rather than stripped from an absolute one, because the
/// workspace root is reached through `..` components that `strip_prefix` does
/// not normalize.
fn for_each_production_source(mut visit: impl FnMut(&str, &str)) {
    fn walk(dir: &std::path::Path, relative: &str, visit: &mut impl FnMut(&str, &str)) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy().into_owned();
            if path.is_dir() {
                if name == "target" || name == "tests" || name == "benches" {
                    continue;
                }
                walk(&path, &format!("{relative}/{name}"), visit);
                continue;
            }
            if !name.ends_with(".rs") || name == "tests.rs" || name.ends_with("_tests.rs") {
                continue;
            }
            let Ok(source) = std::fs::read_to_string(&path) else {
                continue;
            };
            visit(&format!("{relative}/{name}"), &source);
        }
    }
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    walk(&root.join("crates"), "crates", &mut visit);
}

/// Count `validate_run_static` call expressions outside a top-level
/// `#[cfg(test)] mod … { … }` block.
///
/// A test module is a top-level item, so its closing brace is the first
/// column-0 `}` after the line that opens it. That keeps the scan free of
/// brace counting inside string literals, which a `format!` argument would
/// otherwise break.
fn production_call_count(source: &str) -> usize {
    let mut in_test_module = false;
    let mut count = 0;
    let mut lines = source.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        // Drop quoted feature names so `feature = "test-util"` is not read as
        // a `test` predicate.
        let predicate = trimmed.split('"').step_by(2).collect::<String>();
        if !in_test_module && trimmed.starts_with("#[cfg(") && predicate.contains("test") {
            in_test_module = lines.peek().is_some_and(|next| {
                let next = next.trim();
                next.starts_with("mod ") && next.ends_with('{')
            });
            continue;
        }
        if in_test_module {
            if line == "}" {
                in_test_module = false;
            }
            continue;
        }
        if !trimmed.starts_with("//") && line.contains(".validate_run_static(") {
            count += 1;
        }
    }
    count
}

/// Every contiguous `///` or `//!` block in `source`, joined into one line.
fn doc_blocks(source: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in source.lines() {
        let trimmed = line.trim_start();
        let text = trimmed
            .strip_prefix("///")
            .or_else(|| trimmed.strip_prefix("//!"));
        match text {
            Some(text) => current.push(text.trim()),
            None => {
                if !current.is_empty() {
                    blocks.push(current.join(" "));
                    current.clear();
                }
            }
        }
    }
    if !current.is_empty() {
        blocks.push(current.join(" "));
    }
    blocks
}

/// The `///` block immediately above the line `item`, joined with newlines.
fn doc_comment_above(source: &str, item: &str) -> Option<String> {
    let lines = source.lines().collect::<Vec<_>>();
    let index = lines.iter().position(|line| *line == item)?;
    let mut doc = Vec::new();
    for line in lines[..index].iter().rev() {
        let Some(rest) = line.trim_start().strip_prefix("///") else {
            break;
        };
        doc.push(rest.trim().to_owned());
    }
    doc.reverse();
    Some(doc.join("\n"))
}

/// A failure code of `cancelled` must always publish `RunOutcomeV2::Cancelled`
/// together with exit `130`, whatever exit code the caller supplied. The
/// mapping owns the pair, so no caller can split the Cancelled⇒130 invariant
/// every other producer keeps. A non-cancelled failure keeps the caller's code.
#[test]
fn cancelled_failure_terminal_cannot_split_the_cancelled_130_pair() {
    let terminal_of = |result: ProcessResultV2| match result.response {
        ResponseV2::Terminal(terminal) => (*terminal, result.exit_code),
        _ => panic!("terminal required"),
    };

    // `terminal_failure_after_report` supplies its own (non-130) default.
    let (terminal, exit_code) = terminal_of(terminal_failure_after_report(
        None,
        Path::new("/tmp/aiperf-v2.json"),
        "cancelled",
        "run cancelled early",
        BTreeMap::new(),
        &Sequencer::new(),
    ));
    assert_eq!(terminal.outcome, RunOutcomeV2::Cancelled);
    assert_eq!(exit_code, 130);

    // `terminal_failure_with_artifacts` takes the code from its caller.
    let (terminal, exit_code) = terminal_of(terminal_failure_with_artifacts(
        "native".to_owned(),
        None,
        FailureStageV2::Execution,
        "cancelled",
        "direct engine cancelled",
        Vec::new(),
        1,
        &Sequencer::new(),
    ));
    assert_eq!(terminal.outcome, RunOutcomeV2::Cancelled);
    assert_eq!(exit_code, 130);

    // A non-cancelled failure keeps the caller's code unchanged.
    let (terminal, exit_code) = terminal_of(terminal_failure_with_artifacts(
        "native".to_owned(),
        None,
        FailureStageV2::Execution,
        "export_failed",
        "primary exporter failed",
        Vec::new(),
        7,
        &Sequencer::new(),
    ));
    assert_eq!(terminal.outcome, RunOutcomeV2::Failed);
    assert_eq!(exit_code, 7);
}
