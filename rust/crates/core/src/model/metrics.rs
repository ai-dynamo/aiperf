// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure AIPerf metrics vocabulary: metric definitions and the static catalog,
//! capabilities, record-ingest facts, values, windows, distribution kernels,
//! result and summary shapes, steady-state and storage configuration, accuracy
//! analysis, and the native report projection.
//!
//! The accumulation engine that produces these values (`MetricsAccumulator`,
//! the column store, folds, sweep-lines and the observer) lives in
//! `aiperf_results::metrics`.

pub mod accumulator;
pub mod accuracy;
pub mod analysis;
pub mod cache_hint;
pub mod capabilities;
pub mod captured;
pub mod catalog;
pub mod counter;
pub mod definition;
pub mod derived;
pub mod export_order;
pub mod grader_engine;
pub use grader_engine::{GraderEngine, UnknownGraderEngine, default_engine_for};
pub mod ingest;
pub mod itl;
pub use itl::decode_tokens_after_explicit_empty_first_chunk;
pub use itl::decode_tokens_after_first_chunk;
pub mod kernel;
pub mod live;
pub mod media_fetch;
pub mod outcome;
pub mod phase_errors;
pub mod phase_lifecycle;
pub mod report;
pub mod sample;
pub mod server_metrics;
pub mod server_metrics_factory;
pub mod sidecar;
pub mod sla_metric;
pub use sla_metric::canonical_sla_metric_tag;
pub mod steady_state;
pub mod storage;
pub mod value;
pub mod window;

pub use accumulator::{
    Accumulator, AccumulatorSummary, DiagnosticEntry, DiagnosticScope,
    InferenceMetricSeriesSummary, MetricResult, MetricResultData, MetricTimeslice, MetricsConfig,
    MetricsMergeError, SloThreshold,
};
pub(crate) use accuracy::AccuracyAnalysis;
pub use accuracy::{
    AccumulatorType, AccuracyAccumulator, AccuracyRecord, AccuracyRecordError,
    AccuracyResultsAnalyzer, Analyzer, AnalyzerRunError, AnalyzerRunner, AnalyzerType,
    EnergyEfficiencySummary, GradingResult, LIGHTEVAL_CORRECTNESS_THRESHOLD, SummaryContext,
};
pub(crate) use catalog::MetricConsoleGroup;
pub use catalog::{
    AggregationKind, CATALOG, METRIC_DEFINITIONS_VERSION, MetricFlags, MetricSpec, MetricType,
    PlotMetricDirection, RECORDS_SCHEMA_VERSION, RecordMetricColumn, RecordMetricPolicy,
    record_metric_columns, validate_catalog,
};
pub use counter::{CounterDelta, boundary_counter_delta};
pub use ingest::{
    Frame, ModelEndpoint, RecordIngest, TokenCounts, TokenDelta, Trace, TransportRouteMetadata,
    UNATTRIBUTED_WORKER_ID, UsageMetrics, gaps_from_arrivals, record_worker_id,
};
pub use kernel::{
    DistributionStats, PERCENTILES, RatioStats, SweepStats, linear_distribution,
    linear_distribution_from_sorted_iter, nearest_distribution,
};
pub use report::{
    MediaFetchCounters, NativeReport, NativeReportInput, NativeReporter, PhaseProfileResults,
    Reporter, RunOutcome,
};
pub use server_metrics::{
    HistogramValue, MetricFamily, MetricSample, PrometheusMetricType, ServerMetricsRecord,
};
pub use server_metrics_factory::{
    NativeServerMetricsAccumulator, NativeServerMetricsAccumulatorFactory,
    NativeServerMetricsError, NativeServerMetricsPhase, NativeServerMetricsWindow,
};
pub use sidecar::{SidecarMetric, SidecarSeries, SidecarStats, SidecarTimeslice};
pub use steady_state::{
    DEFAULT_STEADY_STATE_FRACTION, SteadyStateConfig, SteadyStateOutcome, SteadyWindow,
    is_valid_steady_state_fraction,
};
pub use storage::{MetricsStorageMode, OrdinalMergeError};
// Alias exposing the definition module as `crate::model::metrics::definitions`.
pub use crate::model::metrics::definition as definitions;
pub use value::MetricValue;
pub use window::{ExportContext, Phase, ProfileMetricDurationCoverage, Timeslice};

/// Resolve a per-phase export directory under `phases/<name>/`.
///
/// Phase names are one path component. Both separators are refused on every
/// platform so the same authored run cannot select different artifact layouts.
pub fn phase_export_dir(
    artifact_dir: &std::path::Path,
    phase_name: &str,
) -> anyhow::Result<std::path::PathBuf> {
    anyhow::ensure!(
        !phase_name.is_empty() && !phase_name.contains('/') && !phase_name.contains('\\'),
        "invalid phase export name {phase_name:?}"
    );
    Ok(artifact_dir.join("phases").join(phase_name))
}

#[cfg(test)]
mod live_tests {
    use super::*;

    #[test]
    fn live_projection_reuses_terminal_record_measurements() {
        let mut record = RecordIngest::minimal(100_000_000, 700_000_000, Phase::Profiling);
        record.first_token_ns = Some(200_000_000);
        record.set_token_arrivals(&[200_000_000, 250_000_000, 350_000_000]);
        record.tokens.input = Some(5);
        record.tokens.output = Some(7);
        let mut observations = Vec::new();

        crate::model::metrics::live::project_record(&record, |observation| {
            observations.push(observation)
        });

        assert_eq!(
            observations,
            [
                crate::model::metrics::live::LiveObservation::duration(0.6),
                crate::model::metrics::live::LiveObservation::time_to_first_chunk(0.1),
                crate::model::metrics::live::LiveObservation::time_per_output_chunk(0.5 / 6.0),
                crate::model::metrics::live::LiveObservation::input_tokens(5.0),
                crate::model::metrics::live::LiveObservation::output_tokens(7.0),
            ]
        );
    }
}

pub mod observer_metadata;

#[cfg(test)]
mod phase_export_tests {
    #[test]
    fn phase_export_names_are_single_portable_components() {
        assert_eq!(
            super::phase_export_dir(std::path::Path::new("artifacts"), "profiling").unwrap(),
            std::path::PathBuf::from("artifacts/phases/profiling")
        );
        for invalid in ["", "warmup/profiling", "warmup\\profiling"] {
            let error = super::phase_export_dir(std::path::Path::new(""), invalid).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("invalid phase export name {invalid:?}")
            );
        }
    }
}
