// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accepted adaptive-SLA metric spellings and their catalog tags.
//!
//! An adaptive SLA filter is authored as `METRIC:STAT:OP:THRESHOLD`, and the
//! metric may use any accepted spelling: the catalog tag itself, or one of the
//! short aliases (`ttft`, `itl`, `tpot`, `throughput`, `error_rate`, ...).
//!
//! Two consumers read that tag and they must agree on what it names:
//!
//! * the adaptive window evaluator, which resolves aliases to its own metric
//!   family (`SlaMetric`), and
//! * the sweep post-processors, which look the tag up in a sweep aggregate's
//!   per-combination metrics map. That map is keyed by **catalog** tags, so a
//!   filter carrying an alias finds nothing there.
//!
//! Keeping the accepted spellings in one table is what makes those two agree:
//! [`canonical_sla_metric_tag`] is the single owner of the alias set, and both
//! consumers route through it rather than each carrying its own copy.
//!
//! Spellings that name an adaptive-only concept with no catalog tag
//! (`goodput_ratio`, `success_rate`, `cancellation_rate`) are returned
//! unchanged: they are valid filter tags for the window evaluator, and a
//! sweep aggregate simply has no such column.

/// Resolve an adaptive-SLA metric spelling to the catalog tag it names.
///
/// Returns `None` for a spelling the adaptive SLA vocabulary does not accept,
/// so a caller can distinguish "unknown metric" from "known metric with no
/// sweep-aggregate column".
///
/// ```
/// assert_eq!(
///     aiperf_core::model::metrics::canonical_sla_metric_tag("ttft"),
///     Some("time_to_first_token")
/// );
/// assert_eq!(
///     aiperf_core::model::metrics::canonical_sla_metric_tag("throughput"),
///     Some("request_throughput")
/// );
/// assert_eq!(aiperf_core::model::metrics::canonical_sla_metric_tag("tokens"), None);
/// ```
#[must_use]
pub fn canonical_sla_metric_tag(tag: &str) -> Option<&'static str> {
    Some(match tag {
        "request_latency" => "request_latency",
        "time_to_first_token" | "ttft" => "time_to_first_token",
        "inter_token_latency" | "itl" | "tpot" => "inter_token_latency",
        // `throughput` is the adaptive vocabulary's own spelling for the
        // catalog's `request_throughput` metric.
        "throughput" | "request_throughput" | "completed_request_throughput" => {
            "request_throughput"
        }
        "output_token_throughput" => "output_token_throughput",
        "goodput" => "goodput",
        // Adaptive-only families: no sweep-aggregate column exists, so the
        // spelling is preserved rather than rewritten.
        "goodput_ratio" => "goodput_ratio",
        "success_rate" | "request_success_rate" => "success_rate",
        "error_rate" | "request_error_rate" => "request_error_rate",
        "cancellation_rate" | "request_cancellation_rate" => "cancellation_rate",
        _ => return None,
    })
}

/// Validate one authored adaptive SLA filter before controller construction.
///
/// Authoring admission and the runtime evaluator share this vocabulary and
/// metric-family policy so a preview cannot bless an unusable filter.
pub fn validate_adaptive_sla_filter(
    metric_tag: &str,
    stat: &str,
    op: &str,
    threshold: f64,
) -> Result<(), String> {
    if !matches!(
        stat,
        "avg" | "min" | "max" | "p1" | "p5" | "p10" | "p25" | "p50" | "p75" | "p90" | "p95" | "p99"
    ) {
        return Err(format!("unsupported adaptive SLA statistic {stat:?}"));
    }
    if !matches!(op, "lt" | "le" | "gt" | "ge") {
        return Err(format!("unsupported adaptive SLA operator {op:?}"));
    }
    let metric = canonical_sla_metric_tag(metric_tag).ok_or_else(|| {
        format!("adaptive scale supports request_latency, time_to_first_token, inter_token_latency, request throughput, output_token_throughput, goodput, goodput_ratio, success_rate, error_rate, and cancellation_rate; got {metric_tag:?}")
    })?;
    if !threshold.is_finite() {
        return Err("adaptive SLA threshold must be finite".to_owned());
    }
    let quality = matches!(
        metric,
        "request_latency" | "time_to_first_token" | "inter_token_latency"
    );
    if !quality && !matches!(stat, "avg" | "min" | "max") {
        return Err(format!("unsupported {metric_tag} SLA statistic {stat}"));
    }
    if metric == "request_error_rate" && !(0.0..=100.0).contains(&threshold) {
        return Err(format!(
            "error_rate SLA threshold is in percentage points and must be within [0, 100], got {threshold}"
        ));
    }
    Ok(())
}

/// Require a per-request quality gate whenever an adaptive SLA uses goodput.
pub fn validate_adaptive_sla_quality<'a>(
    tags: impl Iterator<Item = &'a str>,
) -> Result<(), String> {
    let mut has_goodput = false;
    let mut has_quality = false;
    for tag in tags {
        match canonical_sla_metric_tag(tag) {
            Some("goodput" | "goodput_ratio") => has_goodput = true,
            Some("request_latency" | "time_to_first_token" | "inter_token_latency") => {
                has_quality = true
            }
            _ => {}
        }
    }
    if has_goodput && !has_quality {
        return Err("quality goodput SLA requires at least one request_latency, time_to_first_token, or inter_token_latency quality filter".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_accepted_spelling_resolves_to_a_stable_tag() {
        for (authored, expected) in [
            ("request_latency", "request_latency"),
            ("time_to_first_token", "time_to_first_token"),
            ("ttft", "time_to_first_token"),
            ("inter_token_latency", "inter_token_latency"),
            ("itl", "inter_token_latency"),
            ("tpot", "inter_token_latency"),
            ("throughput", "request_throughput"),
            ("request_throughput", "request_throughput"),
            ("completed_request_throughput", "request_throughput"),
            ("output_token_throughput", "output_token_throughput"),
            ("goodput", "goodput"),
            ("goodput_ratio", "goodput_ratio"),
            ("success_rate", "success_rate"),
            ("request_success_rate", "success_rate"),
            ("error_rate", "request_error_rate"),
            ("request_error_rate", "request_error_rate"),
            ("cancellation_rate", "cancellation_rate"),
            ("request_cancellation_rate", "cancellation_rate"),
        ] {
            assert_eq!(
                canonical_sla_metric_tag(authored),
                Some(expected),
                "spelling {authored:?}"
            );
        }
    }

    #[test]
    fn canonical_spellings_are_idempotent() {
        for tag in [
            "request_latency",
            "time_to_first_token",
            "inter_token_latency",
            "request_throughput",
            "output_token_throughput",
            "goodput",
            "goodput_ratio",
            "success_rate",
            "request_error_rate",
            "cancellation_rate",
        ] {
            assert_eq!(canonical_sla_metric_tag(tag), Some(tag));
        }
    }

    #[test]
    fn adaptive_filter_shape_and_goodput_quality_are_validated() {
        for stat in [
            "avg", "min", "max", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99",
        ] {
            for op in ["lt", "le", "gt", "ge"] {
                validate_adaptive_sla_filter("ttft", stat, op, 10.0).unwrap();
            }
        }
        for (metric, stat, op, threshold) in [
            ("unknown", "avg", "le", 1.0),
            ("ttft", "p98", "le", 1.0),
            ("ttft", "p99", "eq", 1.0),
            ("throughput", "p99", "ge", 1.0),
            ("error_rate", "avg", "le", 101.0),
            ("request_latency", "avg", "le", f64::NAN),
        ] {
            assert!(validate_adaptive_sla_filter(metric, stat, op, threshold).is_err());
        }
        assert!(validate_adaptive_sla_quality(["goodput", "goodput_ratio"].into_iter()).is_err());
        validate_adaptive_sla_quality(["goodput", "ttft"].into_iter()).unwrap();
    }

    #[test]
    fn unknown_spellings_are_refused() {
        for tag in ["", "tokens", "TTFT", "request_latency ", "osl"] {
            assert_eq!(canonical_sla_metric_tag(tag), None, "spelling {tag:?}");
        }
    }
}
