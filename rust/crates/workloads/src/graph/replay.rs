// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Public recorded-agent replay policies.

mod artifacts;
mod cache;
mod failures;
mod metrics;
mod provenance;
mod resume;

pub use artifacts::{
    ReplayArtifactPaths, ReplayTraceSupplement, TraceTerminalReason, write_replay_artifacts,
};
pub use cache::{
    CacheIsolationPolicy, ReplayCacheError, ReplayMessageDialect, ReplayRunIdentity,
    apply_first_message_prefix,
};
pub use failures::{
    ReplayTaskFacts, ReplayTaskOutcome, classify_replay_task, recorded_stop_is_verified,
    render_replay_failures,
};
pub use metrics::{
    REPLAY_METRIC_FAMILIES, ReplayCallMetrics, ReplayMetricsError, ReplayMetricsPolicy,
    ReplayTraceMetrics, StockReplayMetricsPolicy, TimingAnomalyReason,
};
pub use provenance::{RedactedReplayProvenance, ReplayProvenance, redact_replay_provenance};
pub use resume::{
    CompletedReplayTask, ReplayCheckpoint, ReplayResumeError, ReplayTaskClassification,
    ReplayTopologyFacts,
};
