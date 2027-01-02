// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes envelope rejection reports and open-map policy.
//!
//! The value-free diagnostic vocabulary
//! ([`DiagnosticCode`](crate::model::exchange::diagnostics::DiagnosticCode),
//! [`RejectionDiagnostic`]) is owned one tier down, in
//! [`crate::model::exchange::diagnostics`], because Config-v2 and dataset
//! decoding failures live in the inference tier and must reuse it. This module
//! adds only what is envelope-specific: the open-map predicate, the report
//! wrapper and its schema version. Callers import the vocabulary from the
//! owning crate directly.

use crate::model::exchange::diagnostics::RejectionDiagnostic;
use serde::{Deserialize, Serialize};

/// Open tenant-authored maps in the AIPerfJob/AIPerfSweep envelope contract.
/// Other envelope fields are closed schema or opaque JSON that cannot itself
/// fail typed decoding. A sequence index never names an open map field.
pub fn is_kube_envelope_open_map_field(path: &str) -> bool {
    if path.ends_with(']') {
        return false;
    }
    matches!(
        path.rsplit('.').next().unwrap_or(path),
        "labels" | "annotations" | "extra"
    )
}

/// Schema version stamped on every [`RejectionReport`].
pub const REJECTION_SCHEMA_VERSION: &str = "aiperf.kube-config-rejection.v1";

/// Hard cap on the number of diagnostics carried in one [`RejectionReport`].
pub const MAX_DIAGNOSTICS: usize = 16;

/// The closed stdout payload a private materializer child writes on
/// rejection (exit code 2).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RejectionReport {
    /// Always [`REJECTION_SCHEMA_VERSION`].
    pub schema_version: String,
    /// At most [`MAX_DIAGNOSTICS`] entries.
    pub diagnostics: Vec<RejectionDiagnostic>,
    /// True when more findings existed than [`MAX_DIAGNOSTICS`] could carry.
    pub truncated: bool,
}

impl RejectionReport {
    /// Build a report, capping `diagnostics` to [`MAX_DIAGNOSTICS`] and
    /// setting `truncated` when it had to.
    #[must_use]
    pub fn new(mut diagnostics: Vec<RejectionDiagnostic>) -> Self {
        let truncated = diagnostics.len() > MAX_DIAGNOSTICS;
        diagnostics.truncate(MAX_DIAGNOSTICS);
        Self {
            schema_version: REJECTION_SCHEMA_VERSION.to_owned(),
            diagnostics,
            truncated,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::diagnostics::{DiagnosticCode, MAX_PATH_LEN};

    #[test]
    fn rejection_report_caps_and_flags_truncation() {
        let diagnostics: Vec<_> = (0..20)
            .map(|i| RejectionDiagnostic::new(format!("field{i}"), DiagnosticCode::Invalid))
            .collect();
        let report = RejectionReport::new(diagnostics);
        assert_eq!(report.diagnostics.len(), MAX_DIAGNOSTICS);
        assert!(report.truncated);
        assert_eq!(report.schema_version, REJECTION_SCHEMA_VERSION);
    }

    #[test]
    fn envelope_open_map_predicate_preserves_names_and_sequence_index_guard() {
        for path in [
            "labels",
            "metadata.labels",
            "metadata.annotations",
            "spec.childMetadata.extra",
        ] {
            assert!(is_kube_envelope_open_map_field(path), "{path}");
        }
        for path in [
            "",
            "spec.benchmark",
            "metadata.labels[0]",
            "spec.childMetadata.extra[1]",
        ] {
            assert!(!is_kube_envelope_open_map_field(path), "{path}");
        }
    }

    #[test]
    fn rejection_report_under_cap_is_not_truncated() {
        let report =
            RejectionReport::new(vec![RejectionDiagnostic::new("a", DiagnosticCode::Invalid)]);
        assert!(!report.truncated);
    }

    #[test]
    fn overlong_path_is_truncated_without_flagging_the_report_truncated() {
        let diagnostic = RejectionDiagnostic::new("x".repeat(300), DiagnosticCode::Invalid);
        assert_eq!(diagnostic.path.chars().count(), MAX_PATH_LEN);
        let report = RejectionReport::new(vec![diagnostic]);
        assert!(!report.truncated);
    }

    #[test]
    fn a_multibyte_path_truncates_without_panicking() {
        // `char`-count truncation can never split a codepoint (unlike a
        // byte-offset truncation, which must specifically guard against
        // landing mid-codepoint); this just confirms it stays bounded.
        let mut path = "x".repeat(MAX_PATH_LEN - 1);
        path.push('🦀');
        path.push_str(&"x".repeat(50));
        let diagnostic = RejectionDiagnostic::new(path, DiagnosticCode::Invalid);
        assert!(diagnostic.path.chars().count() <= MAX_PATH_LEN);
    }

    #[test]
    fn rejection_report_serializes_the_closed_wire_shape() {
        let report = RejectionReport::new(vec![RejectionDiagnostic::with_static_message(
            "sweep",
            DiagnosticCode::TooLarge,
            "admitted AIPerfSweep exceeds the native validation size limit",
        )]);
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["schemaVersion"], REJECTION_SCHEMA_VERSION);
        assert_eq!(value["truncated"], false);
        assert_eq!(value["diagnostics"][0]["code"], "too_large");
        assert_eq!(value["diagnostics"][0]["path"], "sweep");
        assert_eq!(
            value["diagnostics"][0]["message"],
            "admitted AIPerfSweep exceeds the native validation size limit"
        );
    }
}
