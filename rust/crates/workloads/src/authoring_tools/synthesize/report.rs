// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Shared statistics primitives for the synthesize reporting producers.
//!
//! Mirrors `aiperf.dataset.agentic_code_gen.models.{PercentileStats, _percentile_stats}`
//! from the upstream Python implementation. Closely matches numpy.percentile's
//! default linear-interpolation rule so the resulting floats are numerically
//! equivalent to the Python `np.percentile(arr, q)` calls in the reference
//! implementation's `percentile_stats`.

use aiperf_core::cpython_compat::round::round_digits;
use serde::Serialize;

use super::trace::ParsedTurn;

/// Reconstruct the cumulative input length for every turn of a session.
///
/// Returns a vector the same length as `turns` where element `i` is:
///
/// ```text
///   Σ input_length[0..=i] + Σ output_length[0..<i]
/// ```
///
/// Semantics: turn *i*'s cumulative input is the number of tokens the
/// model has in context when generating turn *i*'s output. Per-turn
/// `input_length` in the JSONL is only the increment added during that
/// turn; observers that want "context size seen by the model" must run
/// this renderer.
///
/// Mirrors `reporting.trace.reconstruct_cumulative_context` from the
/// upstream Python implementation (ai-dynamo/aiperf @ 911a1aa8).
pub fn reconstruct_cumulative_context(turns: &[ParsedTurn]) -> Vec<i64> {
    let mut cumulative: i64 = 0;
    let mut out = Vec::with_capacity(turns.len());
    for turn in turns {
        // Saturating: a row's incremental lengths are not bounded by the row
        // model, so a crafted or degenerate trace must not overflow the sum.
        cumulative = cumulative.saturating_add(turn.input_length);
        out.push(cumulative);
        cumulative = cumulative.saturating_add(turn.output_length);
    }
    out
}

/// Percentile statistics for one observed distribution.
///
/// Field order matches Pydantic `PercentileStats.model_dump()` byte-for-byte,
/// so serialization is byte-equal to what the upstream Python writer emits.
#[derive(Clone, Debug, Serialize)]
pub struct PercentileStats {
    pub count: usize,
    pub mean: f64,
    pub std: f64,
    pub median: f64,
    pub p05: f64,
    pub p25: f64,
    pub p75: f64,
    pub p95: f64,
    pub p99: f64,
}

/// Compute statistics. `digits` matches the upstream `digits` parameter; an empty
/// slice disables rounding (upstream callers pass `None` for the report display
/// and `2` for the JSON-stored quality report).
///
/// An empty slice returns the zeroed placeholder (mirrors the reference
/// implementation's `percentile_stats`), so that pure-empty datasets don't crash the
/// unconditional stats calls in `build_report_data`.
pub fn percentile_stats(values: &[f64], digits: Option<u32>) -> PercentileStats {
    if values.is_empty() {
        return PercentileStats {
            count: 0,
            mean: 0.0,
            std: 0.0,
            median: 0.0,
            p05: 0.0,
            p25: 0.0,
            p75: 0.0,
            p95: 0.0,
            p99: 0.0,
        };
    }

    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let var = values
        .iter()
        .map(|v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / values.len() as f64;
    let std = var.sqrt();
    let median = percentile(values, 50.0);
    let p05 = percentile(values, 5.0);
    let p25 = percentile(values, 25.0);
    let p75 = percentile(values, 75.0);
    let p95 = percentile(values, 95.0);
    let p99 = percentile(values, 99.0);

    let r = |x: f64| round_to(x, digits);
    PercentileStats {
        count: values.len(),
        mean: r(mean),
        std: r(std),
        median: r(median),
        p05: r(p05),
        p25: r(p25),
        p75: r(p75),
        p95: r(p95),
        p99: r(p99),
    }
}

fn percentile(values: &[f64], q: f64) -> f64 {
    // numpy.percentile default linear interpolation, identical to upstream.
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let rank = (q / 100.0) * (sorted.len() as f64 - 1.0);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = rank - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn round_to(x: f64, digits: Option<u32>) -> f64 {
    match digits {
        None => x,
        Some(d) => round_digits(x, d),
    }
}

/// Compute the absolute percentage error used by both quality and comparison reports.
pub fn pct_error(target: f64, observed: f64) -> f64 {
    if target == 0.0 {
        0.0
    } else {
        (observed - target).abs() / target * 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_empty_returns_zero() {
        let s = percentile_stats(&[], Some(2));
        assert_eq!(s.count, 0);
        assert_eq!(s.mean, 0.0);
    }

    #[test]
    fn percentile_matches_numpy_known() {
        // matches numpy.percentile([1,2,3,4,5], 25) == 2.0, p75 == 4.0, median == 3.0
        let s = percentile_stats(&[1.0, 2.0, 3.0, 4.0, 5.0], Some(2));
        assert_eq!(s.median, 3.0);
        assert_eq!(s.p25, 2.0);
        assert_eq!(s.p75, 4.0);
    }

    #[test]
    fn pct_error_zero_target_returns_zero() {
        assert_eq!(pct_error(0.0, 1.0), 0.0);
        assert_eq!(pct_error(100.0, 110.0), 10.0);
    }
}
