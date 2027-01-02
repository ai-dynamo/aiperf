// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runner-v2 validation, diagnostic, and terminal response DTOs.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::event::RunEventKindV2;

#[cfg(test)]
use super::PROTOCOL_V2;

/// Stage reported by a typed protocol-v2 failure.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FailureStageV2 {
    /// Envelope or wire-version failure.
    Protocol,
    /// Side-effect-free static validation failure.
    Validation,
    /// Dataset, endpoint, evaluator, or transport preparation failure.
    Preparation,
    /// Workload execution failure.
    Execution,
    /// Native report finalization or persistence failure.
    Reporting,
}

/// One stable, typed validation diagnostic.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticV2 {
    /// Stable machine-readable error code.
    pub code: String,
    /// Redacted human-readable explanation.
    pub message: String,
    /// Optional JSON-pointer-like authored field path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Side-effect-free validation completeness state.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ValidationCompletenessV2 {
    /// Every check possible without external IO passed, but listed checks need
    /// execution preparation.
    Static,
    /// Dataset/profile references and every other deferred rule were checked.
    Complete,
}

/// One check intentionally deferred until networkful or filesystem-backed
/// execution preparation.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DeferredCheckV2 {
    /// Stable machine-readable check identifier.
    pub code: String,
    /// JSON-pointer-like authored field path.
    pub path: String,
    /// Why static validation cannot complete this check.
    pub reason: String,
}

/// Exactly-one-line response for a protocol-v2 `validate` operation.
#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RunValidationV2 {
    /// Wire protocol version.
    pub protocol_version: u32,
    /// Stable response discriminator.
    pub event: &'static str,
    /// Decoded run identity when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub benchmark_id: Option<String>,
    /// Whether every static validation rule passed.
    pub success: bool,
    /// Whether preparation-time checks remain.
    pub completeness: ValidationCompletenessV2,
    /// Deferred checks in deterministic order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deferred_checks: Vec<DeferredCheckV2>,
    /// Typed validation diagnostics.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<DiagnosticV2>,
}

/// The closed terminal-event outcome. `success` is true exactly when this is
/// `Succeeded`.
///
/// Derives `Deserialize` so the event reader's observation side decodes the
/// terminal frame strictly instead of re-checking an untyped
/// `serde_json::Value`; a spelling outside the closed vocabulary fails closed.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunOutcomeV2 {
    Succeeded,
    Failed,
    Cancelled,
}

/// `RunTerminalV2::run_metadata` key marking a cancelled run with no profiling
/// records. The value is the string `"true"`.
///
/// Two shapes set it: a cancellation that stopped the run before a report was
/// committed (a cancel during dataset build or request execution, so no
/// summary exists at all), and a committed report whose summary has zero
/// successful and zero errored profiling requests. The public parent's
/// no-results guard reads it so it does not have to infer zero records from a
/// summary that may be absent for other reasons (a lost terminal or a
/// distributed drain failure).
pub const NO_PROFILE_RESULTS_METADATA: &str = "no_profile_results";

/// `RunTerminalV2.run_metadata` key carrying the report's runtime-only UTC
/// origin in nanoseconds. Required for epoch-based results API timestamps.
pub const RUN_ORIGIN_UTC_NS_METADATA: &str = "run_origin_utc_ns";

/// `RunTerminalV2.run_metadata` key carrying the report's runtime-only
/// degradation reason. The reason is not serialized into the native-v2 report.
pub const INCOMPLETE_REASON_METADATA: &str = "incomplete_reason";

/// Insert runtime-only summary facts into a terminal metadata map.
pub fn record_summary_metadata(
    run_origin_utc_ns: Option<i64>,
    incomplete_reason: Option<&str>,
    metadata: &mut BTreeMap<String, String>,
) {
    if let Some(origin) = run_origin_utc_ns {
        metadata.insert(RUN_ORIGIN_UTC_NS_METADATA.to_owned(), origin.to_string());
    }
    if let Some(reason) = incomplete_reason {
        metadata.insert(INCOMPLETE_REASON_METADATA.to_owned(), reason.to_owned());
    }
}

/// Exactly-one-per-request terminal `RunEventV2` variant.
///
/// Derives `Deserialize` (like every other decodable event struct) so the
/// reader's observation tap strictly decodes the admitted frame once;
/// `deny_unknown_fields` keeps that decode fail-closed. The `event`
/// discriminator is the typed [`RunEventKindV2`], exactly as on the other
/// decodable event structs — the wire spelling is unchanged.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunTerminalV2 {
    /// Wire protocol version.
    pub protocol_version: u32,
    /// Stable response discriminator.
    pub event: RunEventKindV2,
    /// Monotonic sequence number of this event within the run's stdout stream.
    pub sequence: u64,
    /// Decoded run identity when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub benchmark_id: Option<String>,
    /// The closed terminal outcome.
    pub outcome: RunOutcomeV2,
    /// Whether execution completed and committed its report.
    pub success: bool,
    /// Authoritative committed native-v2 report, including cancelled partial results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report_path: Option<PathBuf>,
    /// Compact finalized report summary for native multi-run aggregation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_observation: Option<crate::model::report::aggregate_output::RunSummaryObservation>,
    /// Stable failed stage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage: Option<FailureStageV2>,
    /// Typed failure diagnostics.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<DiagnosticV2>,
    /// Non-authoritative diagnostic evidence emitted for failed executions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostic_artifacts: Vec<RunDiagnosticArtifactV2>,
    /// Additive transport/workload run metadata, so a consumer can identify the
    /// run's transport and workload without opening the report.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub run_metadata: BTreeMap<String, String>,
}

/// One non-authoritative diagnostic artifact returned by a failed execution.
///
/// The relative path is resolved below the run's authored artifact target. It
/// must never name `aiperf-v2.json`: failed executions do not expose a report.
///
/// Derives `Deserialize` because the strictly decodable [`RunTerminalV2`]
/// carries a vector of these.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RunDiagnosticArtifactV2 {
    /// Stable lowercase-snake-case artifact kind.
    pub kind: String,
    /// Relative path below the run artifact target.
    pub relative_path: PathBuf,
    /// Tagged cryptographic digest of the exact durable artifact bytes.
    pub content_hash: String,
}

#[cfg(test)]
mod response_serialization_tests {
    use std::collections::BTreeMap;

    use super::{
        PROTOCOL_V2, RunEventKindV2, RunOutcomeV2, RunTerminalV2, RunValidationV2,
        ValidationCompletenessV2,
    };
    use crate::model::report::aggregate_output::RunSummaryObservation;
    use crate::model::report::aggregate_output::SummaryMetricObservation;
    use crate::model::report::aggregate_output::SummaryStat;

    #[test]
    fn terminal_includes_sequence_and_outcome() {
        let response = RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: 3,
            benchmark_id: Some("bm-1".to_string()),
            outcome: RunOutcomeV2::Succeeded,
            success: true,
            report_path: None,
            summary_observation: None,
            stage: None,
            errors: Vec::new(),
            diagnostic_artifacts: Vec::new(),
            run_metadata: BTreeMap::new(),
        };
        let value = serde_json::to_value(response).expect("response serializes");
        assert_eq!(value["sequence"], 3);
        assert_eq!(value["outcome"], "succeeded");
    }

    #[test]
    fn successful_validation_omits_empty_errors() {
        let response = RunValidationV2 {
            protocol_version: PROTOCOL_V2,
            event: "run_validation",
            benchmark_id: None,
            success: true,
            completeness: ValidationCompletenessV2::Static,
            deferred_checks: Vec::new(),
            errors: Vec::new(),
        };

        let value = serde_json::to_value(response).expect("response serializes");

        assert!(value.get("errors").is_none());
    }

    #[test]
    fn terminal_carries_a_typed_compact_summary_observation() {
        let response = RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: 4,
            benchmark_id: Some("bm-2".to_string()),
            outcome: RunOutcomeV2::Succeeded,
            success: true,
            report_path: Some("aiperf-v2.json".into()),
            summary_observation: Some(RunSummaryObservation {
                dataset_provenance: None,

                submission: None,

                metrics: BTreeMap::from([(
                    "request_latency".to_owned(),
                    SummaryMetricObservation {
                        unit: "ms".to_owned(),
                        stats: BTreeMap::from([(SummaryStat::Avg, 12.5)]),
                    },
                )]),
            }),
            stage: None,
            errors: Vec::new(),
            diagnostic_artifacts: Vec::new(),
            run_metadata: BTreeMap::new(),
        };

        let value = serde_json::to_value(response).expect("response serializes");
        assert_eq!(
            value["summary_observation"]["metrics"]["request_latency"]["stats"]["avg"],
            12.5
        );
    }
}
