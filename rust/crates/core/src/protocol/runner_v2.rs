// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct runner-v2 request, control, event, response, and framing wire contract.

pub mod control;
pub mod event;
pub mod framing;
mod request;
mod response;

pub use control::{ControlCommandV2, ControlOutcomeV2, ControlRejectReasonV2, ControlV2};
pub use event::{
    AdaptiveControllerPhaseV2, AdaptiveOutcomeV2, AdaptiveSlaOpV2, AdaptiveSlaV2,
    AdaptiveVerdictV2, AdaptiveWindowV2, CONSOLE_SUMMARY_PART_BYTES, ConsoleDurationV2,
    ConsoleExportV2, ConsoleSummaryV2, ControlResultV2, GpuTelemetryGpuV2, GpuTelemetryMetricV2,
    GpuTelemetryV2, LiveMetricV2, LiveMetricsV2, MAX_CONSOLE_SUMMARY_BYTES,
    MAX_CONSOLE_SUMMARY_PARTS, MetricSum, MetricsSnapshotV2, PhaseCompletionReasonV2, PhaseKindV2,
    PhaseLifecycleStateV2, PhaseProgressStatsV2, PhaseProgressV2, PhaseStateV2, RunEventKindV2,
    RunEventV2, RunStartedV2, SnapshotCoverageV2, SnapshotScopeV2, WorkerHealthV2,
    WorkerStatusEntryV2, WorkerStatusV2, console_summary_parts, console_summary_parts_with_budget,
};
pub use request::{
    PROTOCOL_V2, RunRequestV2, decode_direct_benchmark_run, decode_run_request_v2,
    encode_direct_benchmark_run, validate_run_request_v2,
};
pub use response::{
    DeferredCheckV2, DiagnosticV2, FailureStageV2, INCOMPLETE_REASON_METADATA,
    NO_PROFILE_RESULTS_METADATA, RUN_ORIGIN_UTC_NS_METADATA, RunDiagnosticArtifactV2, RunOutcomeV2,
    RunTerminalV2, RunValidationV2, ValidationCompletenessV2, record_summary_metadata,
};
