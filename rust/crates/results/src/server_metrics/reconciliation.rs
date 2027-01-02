// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact listener/server reconciliation for an exclusively owned phase window.
//!
//! Server lifetime totals are never compared directly to phase-local records.
//! The caller supplies boundary scrapes and an explicit engine-specific series
//! selector. Shared traffic, counter resets, unavailable token accounting and
//! missing request-ID evidence cannot establish full reconciliation.

use std::collections::BTreeMap;
#[cfg(any(test, feature = "test-util"))]
use std::collections::BTreeSet;

use serde::Serialize;
use thiserror::Error;

#[cfg(any(test, feature = "test-util"))]
use aiperf_core::model::metrics::server_metrics::{
    MetricSample, PrometheusMetricType, ServerMetricsRecord,
};

/// One explicitly selected counter series (normalized family name and exact
/// labels). No substring/fuzzy inference or cross-model aggregation is used.
#[derive(Clone, Debug)]
pub struct CounterSeries {
    /// Parser-normalized family name (`_total` removed).
    pub family: String,
    /// Complete labels of the single phase-owned series.
    pub labels: BTreeMap<String, String>,
}

/// Content-free refusal to claim comparable server observations.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum ReconciliationError {
    /// Scrapes do not bracket one endpoint in chronological order.
    #[error("server reconciliation boundary identity or order mismatch")]
    Boundary,
    /// An exact counter series is absent, duplicated or not a scalar counter.
    #[error("server reconciliation counter series unavailable")]
    CounterUnavailable,
    /// A counter is not a finite nonnegative exactly represented integer.
    #[error("server reconciliation counter value is not an exact integer")]
    CounterValue,
    /// The counter reset inside the window.
    #[error("server reconciliation counter reset")]
    CounterReset,
    /// Request IDs are duplicated or not complete for the observed count.
    #[error("server reconciliation request-ID evidence incomplete")]
    RequestIds,
}

/// Computes a phase-local counter delta from two boundary snapshots. Both
/// samples must exist; absence is not a zero baseline. f64 integer precision
/// beyond 2^53 is refused, even when a rounded value looks integral.
///
/// A counter reset is refused exactly when it manifests as a decrease between
/// the two boundary samples. A reset that recovers to or above the earlier
/// sample within one window is indistinguishable from ordinary traffic by any
/// boundary-delta method; the boundary-scrape cadence is the detection bound
#[cfg(any(test, feature = "test-util"))]
pub fn counter_delta(
    before: &ServerMetricsRecord,
    after: &ServerMetricsRecord,
    series: &CounterSeries,
) -> Result<u64, ReconciliationError> {
    if before.endpoint_url != after.endpoint_url || before.timestamp_ns >= after.timestamp_ns {
        return Err(ReconciliationError::Boundary);
    }
    let before = counter(before, series)?;
    let after = counter(after, series)?;
    after
        .checked_sub(before)
        .ok_or(ReconciliationError::CounterReset)
}

#[cfg(any(test, feature = "test-util"))]
fn counter(
    record: &ServerMetricsRecord,
    series: &CounterSeries,
) -> Result<u64, ReconciliationError> {
    let family = record
        .metrics
        .get(&series.family)
        .ok_or(ReconciliationError::CounterUnavailable)?;
    if family.metric_type != PrometheusMetricType::Counter {
        return Err(ReconciliationError::CounterUnavailable);
    }
    let mut samples = family
        .samples
        .iter()
        .filter(|sample| sample.labels() == &series.labels);
    let Some(MetricSample::Scalar { value, .. }) = samples.next() else {
        return Err(ReconciliationError::CounterUnavailable);
    };
    if samples.next().is_some() {
        return Err(ReconciliationError::CounterUnavailable);
    }
    if !value.is_finite()
        || *value < 0.0
        || *value >= 9_007_199_254_740_992.0
        || value.fract() != 0.0
    {
        return Err(ReconciliationError::CounterValue);
    }
    Ok(*value as u64)
}

/// One side's phase-local model observations. Token totals and IDs are absent
/// when that source cannot observe them, not fabricated zeros or empty sets.
#[derive(Clone)]
pub struct ModelObservations {
    /// Completed or failed requests included by the same declared count scope.
    pub requests: u64,
    /// Prompt tokens from endpoint usage accounting, if present for every call.
    pub prompt_tokens: Option<u64>,
    /// Completion tokens from endpoint usage accounting, if present for every call.
    pub completion_tokens: Option<u64>,
    /// Full phase-local IDs if this source exposes them. Kept private: the
    /// result never serializes IDs or error text that includes them, and the
    /// `Debug` rendering redacts them to a count.
    pub request_ids: Option<Vec<String>>,
}

impl std::fmt::Debug for ModelObservations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelObservations")
            .field("requests", &self.requests)
            .field("prompt_tokens", &self.prompt_tokens)
            .field("completion_tokens", &self.completion_tokens)
            .field(
                "request_ids",
                &self
                    .request_ids
                    .as_ref()
                    .map(|ids| format!("<{} ids>", ids.len())),
            )
            .finish()
    }
}

/// One measured equality comparison.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CountComparison {
    /// Listener total.
    pub listener: u64,
    /// Server total.
    pub server: u64,
}

impl CountComparison {
    /// Exact equality, never a tolerance or rounded comparison.
    pub const fn is_equal(self) -> bool {
        self.listener == self.server
    }
}

/// Reconciliation facts. `None` is explicitly unavailable evidence. Even when
/// counts match, no full pass is claimed without token and request-ID proof.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ModelReconciliation {
    /// Call count equality.
    pub requests: CountComparison,
    /// Prompt-token equality, absent if either source lacks full usage.
    pub prompt_tokens: Option<CountComparison>,
    /// Completion-token equality, absent if either source lacks full usage.
    pub completion_tokens: Option<CountComparison>,
    /// Exact ID-set equality, absent if either source does not expose IDs.
    pub request_ids_equal: Option<bool>,
}

impl ModelReconciliation {
    /// Any observed inequality requires `partial(bypass)`; both directions
    /// count, including equal counts with different IDs or token totals.
    pub fn has_mismatch(&self) -> bool {
        !self.requests.is_equal()
            || self.prompt_tokens.is_some_and(|count| !count.is_equal())
            || self
                .completion_tokens
                .is_some_and(|count| !count.is_equal())
            || self.request_ids_equal == Some(false)
    }

    /// Full pass requires all four sources of equality; unavailable stays
    /// unavailable and cannot be silently treated as matching.
    pub fn is_complete_match(&self) -> bool {
        !self.has_mismatch()
            && self.prompt_tokens.is_some()
            && self.completion_tokens.is_some()
            && self.request_ids_equal == Some(true)
    }
}

/// Reconciles two observations from the same isolated phase window. The caller
/// owns scope/endpoint admission; this pure comparison does not scrape a server.
#[cfg(any(test, feature = "test-util"))]
pub fn reconcile_model_observations(
    listener: &ModelObservations,
    server: &ModelObservations,
) -> Result<ModelReconciliation, ReconciliationError> {
    let listener_ids = ids(listener)?;
    let server_ids = ids(server)?;
    let compare = |listener, server| CountComparison { listener, server };
    Ok(ModelReconciliation {
        requests: compare(listener.requests, server.requests),
        prompt_tokens: listener
            .prompt_tokens
            .zip(server.prompt_tokens)
            .map(|(l, s)| compare(l, s)),
        completion_tokens: listener
            .completion_tokens
            .zip(server.completion_tokens)
            .map(|(l, s)| compare(l, s)),
        request_ids_equal: listener_ids.zip(server_ids).map(|(l, s)| l == s),
    })
}

#[cfg(any(test, feature = "test-util"))]
fn ids(observations: &ModelObservations) -> Result<Option<BTreeSet<&str>>, ReconciliationError> {
    let Some(ids) = &observations.request_ids else {
        return Ok(None);
    };
    let unique: BTreeSet<_> = ids.iter().map(String::as_str).collect();
    if unique.len() != ids.len() || ids.len() as u64 != observations.requests || unique.contains("")
    {
        return Err(ReconciliationError::RequestIds);
    }
    Ok(Some(unique))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::server_metrics::MetricFamily;

    fn observations() -> ModelObservations {
        ModelObservations {
            requests: 2,
            prompt_tokens: Some(16),
            completion_tokens: Some(8),
            request_ids: Some(vec!["a".into(), "b".into()]),
        }
    }

    #[test]
    fn equal_totals_do_not_hide_id_or_token_mismatch() {
        let listener = observations();
        let mut server = observations();
        assert!(
            reconcile_model_observations(&listener, &server)
                .unwrap()
                .is_complete_match()
        );
        server.request_ids.as_mut().unwrap()[1] = "c".into();
        assert!(
            reconcile_model_observations(&listener, &server)
                .unwrap()
                .has_mismatch()
        );
        server = observations();
        server.completion_tokens = Some(9);
        assert!(
            reconcile_model_observations(&listener, &server)
                .unwrap()
                .has_mismatch()
        );
        server.request_ids = None;
        server.completion_tokens = None;
        let partial = reconcile_model_observations(&listener, &server).unwrap();
        assert!(!partial.has_mismatch());
        assert!(!partial.is_complete_match());
        assert_eq!(partial.request_ids_equal, None);
    }

    #[test]
    fn count_inequality_is_bidirectional_and_bad_ids_fail_closed() {
        let listener = observations();
        for count in [1, 3] {
            let mut server = observations();
            server.requests = count;
            server.request_ids = None;
            assert!(
                reconcile_model_observations(&listener, &server)
                    .unwrap()
                    .has_mismatch()
            );
        }
        let mut server = observations();
        server.request_ids = Some(vec!["a".into(), "a".into()]);
        assert_eq!(
            reconcile_model_observations(&listener, &server),
            Err(ReconciliationError::RequestIds)
        );
    }

    fn snapshot(value: f64, timestamp_ns: i64) -> ServerMetricsRecord {
        ServerMetricsRecord {
            endpoint_url: "http://owned/metrics".into(),
            timestamp_ns,
            endpoint_latency_ns: None,
            request_sent_ns: None,
            first_byte_ns: None,
            is_duplicate: false,
            benchmark_phase: None,
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics: BTreeMap::from([(
                "requests".into(),
                MetricFamily {
                    metric_type: PrometheusMetricType::Counter,
                    description: String::new(),
                    samples: vec![MetricSample::Scalar {
                        labels: BTreeMap::new(),
                        value,
                    }],
                },
            )]),
        }
    }

    #[test]
    fn deltas_require_exact_present_monotonic_series() {
        let series = CounterSeries {
            family: "requests".into(),
            labels: BTreeMap::new(),
        };
        assert_eq!(
            counter_delta(&snapshot(100.0, 1), &snapshot(102.0, 2), &series),
            Ok(2)
        );
        assert_eq!(
            counter_delta(&snapshot(100.0, 1), &snapshot(2.0, 2), &series),
            Err(ReconciliationError::CounterReset)
        );
        for invalid in [-1.0, 0.5, f64::NAN, f64::INFINITY, 9_007_199_254_740_992.0] {
            assert_eq!(
                counter_delta(&snapshot(0.0, 1), &snapshot(invalid, 2), &series),
                Err(ReconciliationError::CounterValue)
            );
        }
        assert_eq!(
            counter_delta(&snapshot(0.0, 2), &snapshot(1.0, 1), &series),
            Err(ReconciliationError::Boundary)
        );
        let mut absent = snapshot(0.0, 1);
        absent.metrics.clear();
        assert_eq!(
            counter_delta(&absent, &snapshot(1.0, 2), &series),
            Err(ReconciliationError::CounterUnavailable)
        );
    }

    #[test]
    fn duplicate_endpoint_mismatch_and_non_counter_series_are_typed_refusals() {
        let series = CounterSeries {
            family: "requests".into(),
            labels: BTreeMap::new(),
        };
        // The exact selector matching two samples is unavailable evidence.
        let mut duplicated = snapshot(100.0, 1);
        duplicated
            .metrics
            .get_mut("requests")
            .unwrap()
            .samples
            .push(MetricSample::Scalar {
                labels: BTreeMap::new(),
                value: 100.0,
            });
        assert_eq!(
            counter_delta(&duplicated, &snapshot(102.0, 2), &series),
            Err(ReconciliationError::CounterUnavailable)
        );
        // The boundaries must scrape one endpoint.
        let mut other_endpoint = snapshot(102.0, 2);
        other_endpoint.endpoint_url = "http://other/metrics".into();
        assert_eq!(
            counter_delta(&snapshot(100.0, 1), &other_endpoint, &series),
            Err(ReconciliationError::Boundary)
        );
        // A family that is not a counter is unavailable evidence.
        let mut gauge = snapshot(100.0, 1);
        gauge.metrics.get_mut("requests").unwrap().metric_type = PrometheusMetricType::Gauge;
        assert_eq!(
            counter_delta(&gauge, &snapshot(102.0, 2), &series),
            Err(ReconciliationError::CounterUnavailable)
        );
    }

    #[test]
    fn debug_redacts_request_ids() {
        let rendered = format!("{:?}", observations());
        assert!(rendered.contains("<2 ids>"), "{rendered}");
        assert!(!rendered.contains("\"a\""), "{rendered}");
        assert!(!rendered.contains("\"b\""), "{rendered}");
        let mut anonymous = observations();
        anonymous.request_ids = None;
        assert!(
            format!("{anonymous:?}").contains("request_ids: None"),
            "{anonymous:?}"
        );
    }
}
