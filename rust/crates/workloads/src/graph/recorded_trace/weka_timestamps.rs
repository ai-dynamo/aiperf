// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Corpus-wide WEKA subagent nested-timestamp basis resolution, ported from the
//! upstream Python canonicalization, which resolves the nested-timestamp basis
//! once per corpus.
//!
//! A WEKA `subagent` marker carries its own root-trace spawn timestamp `t`, but
//! the producer convention for the nested request timestamps is ambiguous: some
//! captures record root-trace (absolute) values and others record offsets from
//! the marker (relative). The policy here resolves one basis for the whole
//! corpus -- never per request -- validates every raw timestamp scalar, and
//! rewrites the nested timestamps to root-absolute coordinates so every
//! downstream consumer (graph lowering, AgentX trajectory scheduling) shares one
//! timeline.
//!
//! Both native WEKA consumers drive this module over their own trace
//! representation: scan every trace and subagent, resolve the configured (or
//! auto-inferred) basis once, then canonicalize every subagent's inner
//! timestamps in place. The resulting [`WekaTimestampResolution`] provenance is
//! runtime-only diagnostics; it is never serialized onto any wire or artifact.

use crate::graph::recorded_trace::RecordedTraceError;

/// Epsilon for pre-marker timestamp comparisons, in seconds (1 microsecond).
///
/// A child timestamp inside `[marker - eps, marker)` is recording jitter and is
/// clamped to the marker under the absolute basis; a child below
/// `marker - eps` is relative-basis evidence (auto) or a hard rejection
/// (explicit absolute).
pub const JOIN_EPSILON_SECONDS: f64 = 1e-6;

/// Configured corpus-wide interpretation of timestamps nested inside WEKA
/// subagent markers (`weka_nested_timestamp_basis` /
/// `--weka-nested-timestamp-basis`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WekaNestedTimestampBasis {
    /// Select relative for the entire corpus when any child precedes its marker
    /// by more than [`JOIN_EPSILON_SECONDS`], otherwise absolute. The heuristic
    /// cannot certify uniform producer conventions.
    #[default]
    Auto,
    /// Nested timestamps are root-trace timestamps.
    Absolute,
    /// Nested timestamps are offsets added to their subagent marker timestamp.
    Relative,
}

impl WekaNestedTimestampBasis {
    /// Parse the strict Config-v2 / CLI spelling.
    pub fn parse(value: &str) -> Result<Self, RecordedTraceError> {
        match value {
            "auto" => Ok(Self::Auto),
            "absolute" => Ok(Self::Absolute),
            "relative" => Ok(Self::Relative),
            other => Err(RecordedTraceError(format!(
                "weka_nested_timestamp_basis must be 'auto', 'absolute', or 'relative'; got {other:?}"
            ))),
        }
    }

    /// Strict Config-v2 spelling of this basis.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Absolute => "absolute",
            Self::Relative => "relative",
        }
    }
}

/// Resolved interpretation applied to every nested timestamp in the corpus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WekaResolvedBasis {
    /// Nested timestamps are root-trace timestamps.
    Absolute,
    /// Nested timestamps are offsets added to their subagent marker timestamp.
    Relative,
}

impl WekaResolvedBasis {
    /// Upstream diagnostic spelling of this basis.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Absolute => "absolute",
            Self::Relative => "relative",
        }
    }
}

/// Rule that selected the resolved basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WekaTimestampResolutionReason {
    /// The auto heuristic inspected corpus ordering evidence.
    AutoHeuristic,
    /// No nested requests exist, so no basis decision was required.
    NotApplicable,
    /// Every populated subagent marker is zero, where the relative and absolute
    /// interpretations are equivalent.
    AmbiguousButEquivalent,
    /// The basis was explicitly configured.
    Configured,
}

/// Provenance for one corpus timestamp canonicalization.
#[derive(Debug, Clone, PartialEq)]
pub struct WekaTimestampResolution {
    /// Resolved interpretation of the raw nested timestamps.
    pub basis: WekaResolvedBasis,
    /// Rule that selected the resolved basis.
    pub reason: WekaTimestampResolutionReason,
    /// Number of traces validated.
    pub trace_count: usize,
    /// Number of subagents validated.
    pub subagent_count: usize,
    /// Number of nested requests validated.
    pub inner_request_count: usize,
    /// Number of within-epsilon timestamps clamped to their marker.
    pub clamped_request_count: usize,
    /// Number of requests that supported the relative auto heuristic.
    pub heuristic_evidence_count: usize,
    /// Location of the first request supporting relative auto selection.
    pub first_relative_evidence: Option<String>,
    /// Optional diagnostic for the selected interpretation.
    pub warning: Option<String>,
}

impl WekaTimestampResolution {
    /// One auditable corpus-level summary line (upstream
    /// `_log_timestamp_resolution` message shapes).
    pub fn summary_line(&self) -> String {
        let mut decision = match self.reason {
            WekaTimestampResolutionReason::AutoHeuristic => match self.basis {
                WekaResolvedBasis::Relative => {
                    let mut decision = format!(
                        "auto heuristic found {} nested request(s) with inner.t < marker.t - 1e-6 and selected relative for the whole corpus",
                        self.heuristic_evidence_count
                    );
                    if let Some(evidence) = &self.first_relative_evidence {
                        decision.push_str(&format!("; first relative witness: {evidence}"));
                    }
                    decision
                }
                WekaResolvedBasis::Absolute => {
                    "auto heuristic found no nested request with inner.t < marker.t - 1e-6 and selected absolute for the whole corpus".to_string()
                }
            },
            WekaTimestampResolutionReason::AmbiguousButEquivalent => {
                "auto selected absolute because every populated subagent marker is zero, where relative and absolute interpretations are equivalent".to_string()
            }
            WekaTimestampResolutionReason::NotApplicable => {
                "timestamp basis is not applicable because no nested requests exist"
                    .to_string()
            }
            WekaTimestampResolutionReason::Configured => {
                "basis was explicitly configured".to_string()
            }
        };
        if self.reason == WekaTimestampResolutionReason::AutoHeuristic {
            decision.push_str(
                "; this heuristic is not proof of the producer format and cannot reliably detect mixed producer conventions",
            );
        }
        format!(
            "Weka nested timestamp basis '{}' ({decision}); validated {} trace(s), {} subagent(s), and {} inner request(s); clamped {} sub-microsecond pre-marker timestamp(s).",
            self.basis.as_str(),
            self.trace_count,
            self.subagent_count,
            self.inner_request_count,
            self.clamped_request_count,
        )
    }
}

/// Basis decision produced by [`WekaTimestampScan::resolve`]; completed into a
/// [`WekaTimestampResolution`] once the canonicalization pass reports its
/// clamp count.
#[derive(Debug, Clone, PartialEq)]
pub struct WekaTimestampBasisDecision {
    /// Resolved interpretation of the raw nested timestamps.
    pub basis: WekaResolvedBasis,
    /// Rule that selected the resolved basis.
    pub reason: WekaTimestampResolutionReason,
    /// Optional diagnostic for the selected interpretation.
    pub warning: Option<String>,
}

impl WekaTimestampBasisDecision {
    /// Fold the scan counters and canonicalization clamp count into the final
    /// provenance record.
    pub fn complete(
        self,
        scan: &WekaTimestampScan,
        clamped_request_count: usize,
    ) -> WekaTimestampResolution {
        WekaTimestampResolution {
            basis: self.basis,
            reason: self.reason,
            trace_count: scan.trace_count,
            subagent_count: scan.subagent_count,
            inner_request_count: scan.inner_request_count,
            clamped_request_count,
            heuristic_evidence_count: scan.relative_evidence_count,
            first_relative_evidence: scan.first_relative_evidence.clone(),
            warning: self.warning,
        }
    }
}

/// Timestamp-basis evidence accumulator for one corpus (upstream
/// `_WekaTimestampScan` plus `_scan_weka_trace_timestamps`).
///
/// The consumer drives one scan over the traces it will compile: the AgentX
/// trajectory loader scans the full loaded corpus (matching the upstream
/// pre-selection preflight), while the graph compiler scans the selected
/// corpus because selection must stop before decoding unselected documents.
/// [`WekaTimestampScan::note_trace`] once per trace,
/// [`WekaTimestampScan::validate_timestamp`] for each top-level request
/// timestamp, and [`WekaTimestampScan::scan_subagent`] for each subagent
/// marker with its inner timestamps, in source order so the recorded first
/// evidence is deterministic.
#[derive(Debug, Clone)]
pub struct WekaTimestampScan {
    first_absolute_evidence: Option<String>,
    first_relative_evidence: Option<String>,
    relative_evidence_count: usize,
    subagent_count: usize,
    trace_count: usize,
    inner_request_count: usize,
    all_populated_markers_zero: bool,
}

impl Default for WekaTimestampScan {
    fn default() -> Self {
        Self::new()
    }
}

impl WekaTimestampScan {
    /// Start an empty scan; `all_populated_markers_zero` begins true and is
    /// cleared by the first populated subagent whose marker is nonzero.
    pub fn new() -> Self {
        Self {
            first_absolute_evidence: None,
            first_relative_evidence: None,
            relative_evidence_count: 0,
            subagent_count: 0,
            trace_count: 0,
            inner_request_count: 0,
            all_populated_markers_zero: true,
        }
    }

    /// Validate one raw timestamp scalar (upstream `_validate_weka_timestamp`):
    /// finite, non-negative, and still finite in milliseconds.
    pub fn validate_timestamp(
        value: f64,
        location: &str,
        field: &str,
    ) -> Result<(), RecordedTraceError> {
        if !value.is_finite() || value < 0.0 || !(value * 1000.0).is_finite() {
            return Err(RecordedTraceError(format!(
                "{location}: {field} must be finite, non-negative, and representable in milliseconds, got {value:?}"
            )));
        }
        Ok(())
    }

    /// Count one scanned trace.
    pub fn note_trace(&mut self) {
        self.trace_count += 1;
    }

    /// Scan one subagent marker and its inner request timestamps, validating
    /// every scalar and accumulating basis evidence in encounter order.
    pub fn scan_subagent(
        &mut self,
        location: &str,
        agent_id: &str,
        marker_t: f64,
        inner_ts: &[f64],
    ) -> Result<(), RecordedTraceError> {
        Self::validate_timestamp(
            marker_t,
            location,
            &format!("subagent '{agent_id}' marker t"),
        )?;
        self.subagent_count += 1;
        if !inner_ts.is_empty() && marker_t != 0.0 {
            self.all_populated_markers_zero = false;
        }
        for (inner_idx, inner_t) in inner_ts.iter().enumerate() {
            Self::validate_timestamp(
                *inner_t,
                location,
                &format!("subagent '{agent_id}' inner request[{inner_idx}].t"),
            )?;
            self.inner_request_count += 1;
            if *inner_t < marker_t - JOIN_EPSILON_SECONDS {
                self.relative_evidence_count += 1;
                if self.first_relative_evidence.is_none() {
                    self.first_relative_evidence = Some(format!(
                        "{location}, subagent '{agent_id}', inner request[{inner_idx}] (marker={marker_t:?}, inner={inner_t:?})"
                    ));
                }
            }
        }
        if inner_ts.is_empty() {
            return Ok(());
        }
        let first_t = inner_ts[0];
        let looks_absolute = (first_t - marker_t).abs() <= JOIN_EPSILON_SECONDS;
        if looks_absolute
            && marker_t > JOIN_EPSILON_SECONDS
            && self.first_absolute_evidence.is_none()
        {
            self.first_absolute_evidence = Some(format!(
                "{location}, subagent '{agent_id}' (marker={marker_t:?}, first_inner={first_t:?})"
            ));
        }
        Ok(())
    }

    /// Resolve the configured basis (upstream `_infer_weka_timestamp_basis`
    /// plus the configured/warning portion of
    /// `_canonicalize_weka_nested_timestamps`). `None` and `Some(Auto)` both
    /// run the corpus heuristic.
    pub fn resolve(
        &self,
        configured: Option<WekaNestedTimestampBasis>,
    ) -> WekaTimestampBasisDecision {
        let (basis, reason) = match configured {
            Some(WekaNestedTimestampBasis::Absolute) => (
                WekaResolvedBasis::Absolute,
                WekaTimestampResolutionReason::Configured,
            ),
            Some(WekaNestedTimestampBasis::Relative) => (
                WekaResolvedBasis::Relative,
                WekaTimestampResolutionReason::Configured,
            ),
            Some(WekaNestedTimestampBasis::Auto) | None => self.infer_basis(),
        };
        let warning = if basis == WekaResolvedBasis::Relative
            && let Some(evidence) = &self.first_absolute_evidence
        {
            if configured == Some(WekaNestedTimestampBasis::Relative) {
                Some(format!(
                    "Configured relative Weka timestamps conflict with absolute-looking anchor evidence at {evidence}; honoring the explicit corpus-wide setting because timestamp values cannot prove their basis."
                ))
            } else {
                Some(format!(
                    "Auto-selected relative Weka timestamps while also finding absolute-looking anchor evidence at {evidence}; honoring the corpus-wide ordering heuristic because timestamp values cannot prove their basis."
                ))
            }
        } else {
            None
        };
        WekaTimestampBasisDecision {
            basis,
            reason,
            warning,
        }
    }

    /// Apply the corpus heuristic selected for auto mode.
    fn infer_basis(&self) -> (WekaResolvedBasis, WekaTimestampResolutionReason) {
        if self.relative_evidence_count > 0 {
            return (
                WekaResolvedBasis::Relative,
                WekaTimestampResolutionReason::AutoHeuristic,
            );
        }
        if self.subagent_count == 0 || self.inner_request_count == 0 {
            return (
                WekaResolvedBasis::Absolute,
                WekaTimestampResolutionReason::NotApplicable,
            );
        }
        if self.all_populated_markers_zero {
            return (
                WekaResolvedBasis::Absolute,
                WekaTimestampResolutionReason::AmbiguousButEquivalent,
            );
        }
        (
            WekaResolvedBasis::Absolute,
            WekaTimestampResolutionReason::AutoHeuristic,
        )
    }
}

/// Canonicalize one subagent's inner timestamps to root-absolute time
/// (upstream `_canonicalize_weka_subagent`), mutating `inner_ts` in place and
/// returning the number of within-epsilon timestamps clamped to their marker.
///
/// Under the absolute basis a child more than [`JOIN_EPSILON_SECONDS`] before
/// its marker is rejected; jitter within the epsilon clamps up to the marker.
/// Under the relative basis each child shifts by the marker and the canonical
/// sum is re-validated.
pub fn canonicalize_subagent_inner_timestamps(
    basis: WekaResolvedBasis,
    location: &str,
    agent_id: &str,
    marker_t: f64,
    inner_ts: &mut [f64],
) -> Result<usize, RecordedTraceError> {
    let mut clamped = 0;
    for (inner_idx, inner_t) in inner_ts.iter_mut().enumerate() {
        let canonical_t = match basis {
            WekaResolvedBasis::Absolute => {
                if *inner_t < marker_t - JOIN_EPSILON_SECONDS {
                    return Err(RecordedTraceError(format!(
                        "{location}, subagent '{agent_id}': inner request[{inner_idx}] timestamp {inner_t:?} precedes its marker timestamp {marker_t:?} under the absolute timestamp basis"
                    )));
                }
                let shifted = inner_t.max(marker_t);
                clamped += usize::from(shifted != *inner_t);
                shifted
            }
            WekaResolvedBasis::Relative => {
                let shifted = marker_t + *inner_t;
                WekaTimestampScan::validate_timestamp(
                    shifted,
                    &format!("{location}, subagent '{agent_id}'"),
                    &format!(
                        "canonical inner request[{inner_idx}].t after adding marker {marker_t:?}"
                    ),
                )?;
                shifted
            }
        };
        *inner_t = canonical_t;
    }
    Ok(clamped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan_one_subagent(
        scan: &mut WekaTimestampScan,
        location: &str,
        agent_id: &str,
        marker_t: f64,
        inner_ts: &[f64],
    ) {
        scan.note_trace();
        scan.scan_subagent(location, agent_id, marker_t, inner_ts)
            .expect("scan");
    }

    #[test]
    fn parses_strict_spellings_only() {
        assert_eq!(
            WekaNestedTimestampBasis::parse("auto").expect("auto"),
            WekaNestedTimestampBasis::Auto
        );
        assert_eq!(
            WekaNestedTimestampBasis::parse("absolute").expect("absolute"),
            WekaNestedTimestampBasis::Absolute
        );
        assert_eq!(
            WekaNestedTimestampBasis::parse("relative").expect("relative"),
            WekaNestedTimestampBasis::Relative
        );
        let error = WekaNestedTimestampBasis::parse("AUTO").expect_err("uppercase rejected");
        assert_eq!(
            error.to_string(),
            "weka_nested_timestamp_basis must be 'auto', 'absolute', or 'relative'; got \"AUTO\""
        );
        assert!(WekaNestedTimestampBasis::parse("").is_err());
        assert_eq!(
            WekaNestedTimestampBasis::default(),
            WekaNestedTimestampBasis::Auto
        );
        assert_eq!(WekaNestedTimestampBasis::Auto.as_str(), "auto");
        assert_eq!(WekaNestedTimestampBasis::Absolute.as_str(), "absolute");
        assert_eq!(WekaNestedTimestampBasis::Relative.as_str(), "relative");
        assert_eq!(WekaResolvedBasis::Absolute.as_str(), "absolute");
        assert_eq!(WekaResolvedBasis::Relative.as_str(), "relative");
    }

    #[test]
    fn rejects_nan_negative_and_overflow_timestamps() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, f64::MAX] {
            let error = WekaTimestampScan::validate_timestamp(value, "Trace 't1'", "request[0].t")
                .expect_err("invalid timestamp rejected");
            assert!(
                error.to_string().contains(
                    "Trace 't1': request[0].t must be finite, non-negative, and representable in milliseconds, got"
                ),
                "unexpected message: {error}"
            );
        }
        // The largest value still finite in milliseconds is accepted.
        WekaTimestampScan::validate_timestamp(f64::MAX / 1000.0, "Trace 't1'", "request[0].t")
            .expect("representable in milliseconds");
        WekaTimestampScan::validate_timestamp(0.0, "Trace 't1'", "request[0].t")
            .expect("zero accepted");
    }

    #[test]
    fn one_early_child_in_a_later_trace_selects_relative_for_all_traces() {
        // Trace 1 looks absolute; trace 2 has one child before its marker.
        // The corpus-wide auto heuristic must select relative and shift BOTH
        // traces' children by their markers.
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 10.0, &[12.0, 15.0]);
        scan_one_subagent(&mut scan, "Trace 't2'", "agent_b", 20.0, &[0.5, 1.5]);
        let decision = scan.resolve(None);
        assert_eq!(decision.basis, WekaResolvedBasis::Relative);
        assert_eq!(
            decision.reason,
            WekaTimestampResolutionReason::AutoHeuristic
        );

        let mut trace1_inner = [12.0, 15.0];
        let mut trace2_inner = [0.5, 1.5];
        let clamped1 = canonicalize_subagent_inner_timestamps(
            decision.basis,
            "Trace 't1'",
            "agent_a",
            10.0,
            &mut trace1_inner,
        )
        .expect("trace 1 canonicalizes");
        let clamped2 = canonicalize_subagent_inner_timestamps(
            decision.basis,
            "Trace 't2'",
            "agent_b",
            20.0,
            &mut trace2_inner,
        )
        .expect("trace 2 canonicalizes");
        assert_eq!(trace1_inner, [22.0, 25.0]);
        assert_eq!(trace2_inner, [20.5, 21.5]);
        assert_eq!(clamped1 + clamped2, 0);

        let resolution = decision.complete(&scan, clamped1 + clamped2);
        assert_eq!(resolution.trace_count, 2);
        assert_eq!(resolution.subagent_count, 2);
        assert_eq!(resolution.inner_request_count, 4);
        assert_eq!(resolution.heuristic_evidence_count, 2);
        assert_eq!(
            resolution.first_relative_evidence.as_deref(),
            Some("Trace 't2', subagent 'agent_b', inner request[0] (marker=20.0, inner=0.5)")
        );
        assert!(resolution.warning.is_none());
        assert_eq!(
            resolution.summary_line(),
            "Weka nested timestamp basis 'relative' (auto heuristic found 2 nested request(s) with inner.t < marker.t - 1e-6 and selected relative for the whole corpus; first relative witness: Trace 't2', subagent 'agent_b', inner request[0] (marker=20.0, inner=0.5); this heuristic is not proof of the producer format and cannot reliably detect mixed producer conventions); validated 2 trace(s), 2 subagent(s), and 4 inner request(s); clamped 0 sub-microsecond pre-marker timestamp(s)."
        );
    }

    #[test]
    fn delayed_children_select_absolute_and_stay_put() {
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 10.0, &[10.5, 11.0]);
        let decision = scan.resolve(None);
        assert_eq!(decision.basis, WekaResolvedBasis::Absolute);
        assert_eq!(
            decision.reason,
            WekaTimestampResolutionReason::AutoHeuristic
        );
        assert!(decision.warning.is_none());

        let mut inner = [10.5, 11.0];
        let clamped = canonicalize_subagent_inner_timestamps(
            decision.basis,
            "Trace 't1'",
            "agent_a",
            10.0,
            &mut inner,
        )
        .expect("absolute canonicalizes");
        assert_eq!(inner, [10.5, 11.0]);
        assert_eq!(clamped, 0);
        assert_eq!(
            decision.complete(&scan, clamped).summary_line(),
            "Weka nested timestamp basis 'absolute' (auto heuristic found no nested request with inner.t < marker.t - 1e-6 and selected absolute for the whole corpus; this heuristic is not proof of the producer format and cannot reliably detect mixed producer conventions); validated 1 trace(s), 1 subagent(s), and 2 inner request(s); clamped 0 sub-microsecond pre-marker timestamp(s)."
        );
    }

    #[test]
    fn explicit_absolute_rejects_a_materially_pre_marker_child() {
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 10.0, &[5.0]);
        let decision = scan.resolve(Some(WekaNestedTimestampBasis::Absolute));
        assert_eq!(decision.basis, WekaResolvedBasis::Absolute);
        assert_eq!(decision.reason, WekaTimestampResolutionReason::Configured);

        let mut inner = [5.0];
        let error = canonicalize_subagent_inner_timestamps(
            decision.basis,
            "Trace 't1'",
            "agent_a",
            10.0,
            &mut inner,
        )
        .expect_err("pre-marker child rejected");
        assert_eq!(
            error.to_string(),
            "Trace 't1', subagent 'agent_a': inner request[0] timestamp 5.0 precedes its marker timestamp 10.0 under the absolute timestamp basis"
        );
    }

    #[test]
    fn sub_microsecond_pre_marker_jitter_clamps_under_absolute() {
        let mut inner = [10.0 - 5e-7, 10.0 - 1e-6, 10.0];
        let clamped = canonicalize_subagent_inner_timestamps(
            WekaResolvedBasis::Absolute,
            "Trace 't1'",
            "agent_a",
            10.0,
            &mut inner,
        )
        .expect("within-epsilon children clamp");
        // inner[0] and inner[1] float below the marker; inner[2] is exact.
        assert_eq!(inner, [10.0, 10.0, 10.0]);
        assert_eq!(clamped, 2);
        // Two microseconds early is material, not jitter.
        let mut early = [10.0 - 2e-6];
        assert!(
            canonicalize_subagent_inner_timestamps(
                WekaResolvedBasis::Absolute,
                "Trace 't1'",
                "agent_a",
                10.0,
                &mut early,
            )
            .is_err()
        );
    }

    #[test]
    fn all_zero_markers_select_absolute_as_ambiguous_but_equivalent() {
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 0.0, &[0.5, 1.0]);
        let decision = scan.resolve(None);
        assert_eq!(decision.basis, WekaResolvedBasis::Absolute);
        assert_eq!(
            decision.reason,
            WekaTimestampResolutionReason::AmbiguousButEquivalent
        );
        let mut inner = [0.5, 1.0];
        let clamped = canonicalize_subagent_inner_timestamps(
            decision.basis,
            "Trace 't1'",
            "agent_a",
            0.0,
            &mut inner,
        )
        .expect("zero-marker corpus canonicalizes");
        assert_eq!(inner, [0.5, 1.0]);
        assert_eq!(clamped, 0);
        assert_eq!(
            decision.complete(&scan, clamped).summary_line(),
            "Weka nested timestamp basis 'absolute' (auto selected absolute because every populated subagent marker is zero, where relative and absolute interpretations are equivalent); validated 1 trace(s), 1 subagent(s), and 2 inner request(s); clamped 0 sub-microsecond pre-marker timestamp(s)."
        );
    }

    #[test]
    fn subagentless_corpus_is_not_applicable() {
        let mut scan = WekaTimestampScan::new();
        scan.note_trace();
        WekaTimestampScan::validate_timestamp(1.0, "Trace 't1'", "request[0].t").expect("leaf ok");
        let decision = scan.resolve(None);
        assert_eq!(decision.basis, WekaResolvedBasis::Absolute);
        assert_eq!(
            decision.reason,
            WekaTimestampResolutionReason::NotApplicable
        );
        assert_eq!(
            decision.complete(&scan, 0).summary_line(),
            "Weka nested timestamp basis 'absolute' (timestamp basis is not applicable because no nested requests exist); validated 1 trace(s), 0 subagent(s), and 0 inner request(s); clamped 0 sub-microsecond pre-marker timestamp(s)."
        );
        // A subagent marker with no inner requests is also not applicable.
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 3.0, &[]);
        assert_eq!(
            scan.resolve(None).reason,
            WekaTimestampResolutionReason::NotApplicable
        );
    }

    #[test]
    fn conflicting_anchor_evidence_produces_basis_warnings() {
        // agent_a anchors absolute-looking (first inner == marker, marker > 0)
        // while agent_b supplies relative evidence.
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 10.0, &[10.0, 12.0]);
        scan_one_subagent(&mut scan, "Trace 't2'", "agent_b", 20.0, &[0.5]);

        let auto = scan.resolve(None);
        assert_eq!(auto.basis, WekaResolvedBasis::Relative);
        assert_eq!(
            auto.warning.as_deref(),
            Some(
                "Auto-selected relative Weka timestamps while also finding absolute-looking anchor evidence at Trace 't1', subagent 'agent_a' (marker=10.0, first_inner=10.0); honoring the corpus-wide ordering heuristic because timestamp values cannot prove their basis."
            )
        );

        let configured = scan.resolve(Some(WekaNestedTimestampBasis::Relative));
        assert_eq!(configured.reason, WekaTimestampResolutionReason::Configured);
        assert_eq!(
            configured.warning.as_deref(),
            Some(
                "Configured relative Weka timestamps conflict with absolute-looking anchor evidence at Trace 't1', subagent 'agent_a' (marker=10.0, first_inner=10.0); honoring the explicit corpus-wide setting because timestamp values cannot prove their basis."
            )
        );

        // No anchor evidence -> no warning even when resolving relative.
        let mut clean = WekaTimestampScan::new();
        scan_one_subagent(&mut clean, "Trace 't2'", "agent_b", 20.0, &[0.5]);
        assert!(clean.resolve(None).warning.is_none());
    }

    #[test]
    fn relative_shift_revalidates_the_canonical_sum() {
        let mut inner = [f64::MAX / 1000.0];
        let error = canonicalize_subagent_inner_timestamps(
            WekaResolvedBasis::Relative,
            "Trace 't1'",
            "agent_a",
            f64::MAX / 1000.0,
            &mut inner,
        )
        .expect_err("overflowing sum rejected");
        assert!(
            error.to_string().contains(
                "Trace 't1', subagent 'agent_a': canonical inner request[0].t after adding marker"
            ),
            "unexpected message: {error}"
        );
    }

    #[test]
    fn configured_basis_summary_names_explicit_selection() {
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 10.0, &[0.5]);
        let decision = scan.resolve(Some(WekaNestedTimestampBasis::Relative));
        assert_eq!(
            decision.complete(&scan, 0).summary_line(),
            "Weka nested timestamp basis 'relative' (basis was explicitly configured); validated 1 trace(s), 1 subagent(s), and 1 inner request(s); clamped 0 sub-microsecond pre-marker timestamp(s)."
        );
    }

    #[test]
    fn auto_relative_canonicalization_is_idempotent() {
        // Repeated native preparation re-reads raw source, but the canonical
        // corpus must also be a fixed point: after the relative shift no child
        // precedes its marker, so a re-scan selects absolute and the absolute
        // pass is a no-op.
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 10.0, &[0.5, 1.0]);
        let decision = scan.resolve(None);
        assert_eq!(decision.basis, WekaResolvedBasis::Relative);

        let mut inner = [0.5, 1.0];
        canonicalize_subagent_inner_timestamps(
            decision.basis,
            "Trace 't1'",
            "agent_a",
            10.0,
            &mut inner,
        )
        .expect("first pass");
        assert_eq!(inner, [10.5, 11.0]);

        let mut rescan = WekaTimestampScan::new();
        scan_one_subagent(&mut rescan, "Trace 't1'", "agent_a", 10.0, &inner);
        let redecision = rescan.resolve(None);
        assert_eq!(redecision.basis, WekaResolvedBasis::Absolute);
        assert_eq!(
            redecision.reason,
            WekaTimestampResolutionReason::AutoHeuristic
        );
        let clamped = canonicalize_subagent_inner_timestamps(
            redecision.basis,
            "Trace 't1'",
            "agent_a",
            10.0,
            &mut inner,
        )
        .expect("second pass is a no-op");
        assert_eq!(inner, [10.5, 11.0]);
        assert_eq!(clamped, 0);
    }

    #[test]
    fn unpopulated_zero_marker_does_not_stay_ambiguous() {
        // A populated marker of exactly zero keeps the ambiguous flag; any
        // populated nonzero marker clears it.
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 0.0, &[]);
        scan_one_subagent(&mut scan, "Trace 't2'", "agent_b", 0.0, &[0.25]);
        assert_eq!(
            scan.resolve(None).reason,
            WekaTimestampResolutionReason::AmbiguousButEquivalent
        );
        let mut scan = WekaTimestampScan::new();
        scan_one_subagent(&mut scan, "Trace 't1'", "agent_a", 0.0, &[]);
        scan_one_subagent(&mut scan, "Trace 't2'", "agent_b", 4.0, &[4.25]);
        assert_eq!(
            scan.resolve(None).reason,
            WekaTimestampResolutionReason::AutoHeuristic
        );
    }
}
