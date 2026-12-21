// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `NativeReport` projection tests over summaries built by the engine's
//! [`MetricsAccumulator`]. The report vocabulary lives in `aiperf_core::model::metrics`;
//! these tests sit with the accumulator they drive.

use crate::metrics::accumulator::MetricsAccumulator;
use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use aiperf_core::model::metrics::accumulator::{
    AccumulatorSummary, MetricResult, MetricResultData, MetricsConfig,
};
use aiperf_core::model::metrics::ingest::{ModelEndpoint, RecordIngest};
use aiperf_core::model::metrics::kernel::DistributionStats;
use aiperf_core::model::metrics::report::{MediaFetchCounters, NativeReport, RunOutcome};
use aiperf_core::model::metrics::sidecar::{SidecarMetric, SidecarSeries, SidecarStats};
use aiperf_core::model::metrics::storage::MetricsStorageMode;
use aiperf_core::model::metrics::value::MetricValue;
use aiperf_core::model::metrics::window::{ExportContext, Phase};
use aiperf_core::model::report::console_group::MetricConsoleGroup;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::report_output::ReportEndpointProfileIdentity;
use aiperf_core::model::report::report_output::ReportExtensionIdentity;
use aiperf_core::model::report::report_output::ReportGraphOutcomeInfo;
use aiperf_core::model::report::report_output::ReportGraphRunInfo;
use aiperf_core::model::report::report_output::{
    MetricEntry, ReportPairRunFacts, ReportRunMetadata, ReportSummary,
};
use aiperf_core::model::report::units::Unit;
use std::collections::BTreeMap;

#[test]
fn report_emission_order_preserves_the_reference_dependency_order() {
    use aiperf_core::model::metrics::capabilities::Capabilities;
    use aiperf_core::model::report::report_view::ReportView;

    let config = MetricsConfig {
        run_capabilities: Capabilities::STREAMING
            | Capabilities::OUTPUT_TOKENS
            | Capabilities::REASONING
            | Capabilities::TOKENIZES_INPUT
            | Capabilities::AUDIO_INPUT
            | Capabilities::IMAGE_INPUT,
        ..MetricsConfig::default()
    };
    let mut report = NativeReport::new(&MetricsAccumulator::new().summarize(), None);
    report.reference_metric_filters =
        Some(aiperf_core::model::metrics::export_order::reference_metric_filters(&config));
    let expected = [
        "time_to_first_token",
        "request_latency",
        "prefill_throughput_per_user",
        "inter_token_latency",
        "e2e_output_token_throughput",
        "output_token_throughput_per_user",
    ];
    for tag in expected {
        report.metrics.insert(
            tag.to_owned(),
            MetricEntry {
                metric_type: "distribution",
                unit: "ms".to_owned(),
                group: "default",
                higher_is_better: false,
                series: Vec::new(),
            },
        );
    }
    let names = report.ordered_metric_names();
    assert_eq!(
        names.iter().map(|name| name.as_ref()).collect::<Vec<_>>(),
        expected
    );
}

/// Python always emits `start_time`/`end_time`, even when every request
/// errored (`records_manager.py` falls back to the phase credit start and
/// requests end). With no successful record there is no
/// `min_request_timestamp`, so the span must come from every profiling
/// record the run ingested, in every storage mode and across a merge.
#[test]
fn all_error_run_still_reports_the_profiling_record_span() {
    for mode in [
        MetricsStorageMode::Exact,
        MetricsStorageMode::Sketch { compression: 100.0 },
    ] {
        let config = MetricsConfig {
            storage_mode: mode,
            ..MetricsConfig::default()
        };
        let errored = |start: i64, end: i64, phase: Phase| {
            let mut record = RecordIngest::minimal(start, end, phase);
            record.errored = true;
            record
        };
        let mut left = MetricsAccumulator::with_config(config.clone());
        left.process_record(&errored(5, 1, Phase::Warmup));
        left.process_record(&errored(40, 90, Phase::Profiling));
        let mut canceled = RecordIngest::minimal(70, 120, Phase::Profiling);
        canceled.canceled = true;
        left.process_record(&canceled);
        let mut right = MetricsAccumulator::with_config(config.clone());
        right.process_record(&errored(30, 60, Phase::Profiling));
        left.merge(&right).expect("merge");

        let report = NativeReport::from_outcome(
            &left.export_results(&ExportContext::phase(Phase::Profiling)),
            &RunOutcome::default(),
        );
        assert!(
            !report.metrics.contains_key("min_request_timestamp"),
            "{mode:?}"
        );
        assert_eq!(report.summary.start_time, Some(30), "{mode:?}");
        assert_eq!(report.summary.end_time, Some(120), "{mode:?}");
    }
}

/// A successful record dates the run, and its exact span survives sketch
/// clearing and worker-store merging independently of failed requests.
#[test]
fn successful_records_keep_the_metric_derived_run_span() {
    for mode in [
        MetricsStorageMode::Exact,
        MetricsStorageMode::Sketch { compression: 100.0 },
    ] {
        let config = MetricsConfig {
            storage_mode: mode,
            ..MetricsConfig::default()
        };
        let mut accumulator = MetricsAccumulator::with_config(config.clone());
        let mut failed = RecordIngest::minimal(10, 900, Phase::Profiling);
        failed.errored = true;
        accumulator.process_record(&failed);
        let mut other = MetricsAccumulator::with_config(config);
        let mut ok = RecordIngest::minimal(100, 300, Phase::Profiling);
        ok.first_token_ns = Some(150);
        ok.last_content_ns = Some(200);
        other.process_record(&ok);
        accumulator.merge(&other).expect("merge");
        let context = ExportContext::phase(Phase::Profiling);
        assert_eq!(
            accumulator.column_store().record_span_ns(&context),
            Some((10, 900))
        );
        assert_eq!(
            accumulator
                .column_store()
                .successful_record_span_ns(&context),
            Some((100, 200))
        );
        let report = NativeReport::from_outcome(
            &accumulator.export_results(&context),
            &RunOutcome::default(),
        );
        assert_eq!(report.summary.start_time, Some(100), "{mode:?}");
        assert_eq!(report.summary.end_time, Some(200), "{mode:?}");
    }
}

#[test]
fn native_report_retains_the_full_spec_decode_histogram() {
    let mut accumulator = MetricsAccumulator::new();
    let mut record = RecordIngest::minimal(0, 1, Phase::Profiling);
    record.first_token_ns = Some(1);
    record.spec_decode_acceptance = Some(ObservedSpecDecodeAcceptance {
        engine: "vllm".to_string(),
        mean_acceptance_length: 3.25,
        draft_acceptance_rate: 0.5625,
        acceptance_histogram: BTreeMap::from([(0, 1), (1, 1), (2, 2), (3, 3), (4, 1)]),
        num_accepted_draft_tokens: 18,
        num_draft_tokens: 32,
        num_spec_steps: 8,
        num_spec_tokens: Some(4),
        completion_tokens: Some(26),
        per_step_accepted: None,
        per_step_drafted: None,
    });
    accumulator.process_record(&record);

    let report = NativeReport::new(&accumulator.summarize(), None);
    assert_eq!(
        report.pooled_spec_decode_acceptance_histogram,
        Some(BTreeMap::from([(0, 1), (1, 1), (2, 2), (3, 3), (4, 1)]))
    );
    let serialized = serde_json::to_value(&report).unwrap();
    assert_eq!(
        serialized["pooled_spec_decode_acceptance_histogram"]["3"],
        3
    );
}

#[test]
fn media_counters_reach_the_serialized_report_only_when_wired() {
    let outcome = RunOutcome {
        media_counters: Some(MediaFetchCounters {
            total_fetches: 3,
            completed_fetches: 2,
            incomplete_fetches: 1,
            unmatched: 1,
            negative_ttmf: 2,
        }),
        ..RunOutcome::default()
    };
    let report = NativeReport::from_outcome(&MetricsAccumulator::new().summarize(), &outcome);
    let serialized = serde_json::to_value(&report).unwrap();
    assert_eq!(
        serialized["media_counters"],
        serde_json::json!({
            "total_fetches": 3,
            "completed_fetches": 2,
            "incomplete_fetches": 1,
            "unmatched": 1,
            "negative_ttmf": 2,
        })
    );

    let report = NativeReport::from_outcome(
        &MetricsAccumulator::new().summarize(),
        &RunOutcome::default(),
    );
    let serialized = serde_json::to_value(&report).unwrap();
    assert!(serialized.get("media_counters").is_none());
}

#[test]
fn v2_uses_type_specific_series_and_null_for_non_finite_tail() {
    let mut summary = AccumulatorSummary::new();
    summary.insert_finite(MetricTagId::RequestCount, 2.0);
    summary.insert_finite(MetricTagId::RequestThroughput, 4.0);
    let mut percentiles = BTreeMap::new();
    percentiles.insert(50, MetricValue::Finite(10.0));
    percentiles.insert(99, MetricValue::PosInf);
    summary.insert_result(MetricResult {
        tag: "adj_request_latency".to_string(),
        source_tag: Some(MetricTagId::RequestLatency),
        header: "Request Latency (error-adjusted)".to_string(),
        unit: "ms".to_string(),
        console_group: MetricConsoleGroup::Default,
        is_adjusted: true,
        data: MetricResultData::Distribution(DistributionStats {
            tag: "adj_request_latency".to_string(),
            avg: MetricValue::PosInf,
            min: MetricValue::Finite(10.0),
            max: MetricValue::PosInf,
            std: None,
            sum: MetricValue::PosInf,
            count: 2,
            percentiles,
        }),
    });

    let mut report = NativeReport::new(&summary, None);
    report.aiperf_version = "0.0.0".to_owned();
    let serialized = serde_json::to_string_pretty(&report).unwrap();
    assert_eq!(
        serialized,
        include_str!("../../tests/metrics/golden/native_v2.json").trim_end()
    );
    let value = serde_json::to_value(report).unwrap();
    assert_eq!(value["schema_version"], "2.0");
    assert_eq!(value["metrics"]["request_count"]["type"], "counter");
    assert_eq!(
        value["metrics"]["request_count"]["series"][0]["stats"]["total"],
        2.0
    );
    assert_eq!(
        value["metrics"]["request_count"]["series"][0]["stats"]["rate"],
        4.0
    );
    assert_eq!(
        value["metrics"]["adj_request_latency"]["type"],
        "distribution"
    );
    let adjusted = &value["metrics"]["adj_request_latency"]["series"][0]["stats"];
    assert!(adjusted["avg"].is_null());
    assert!(adjusted.get("sum").is_some_and(serde_json::Value::is_null));
    assert!(
        value["metrics"]["adj_request_latency"]["series"][0]["stats"]["percentiles"]["p99"]
            .is_null()
    );
    assert!(value.get("warmup_metrics").is_none());
    assert!(value.get("accuracy").is_none());
    assert!(value.get("accuracy_records").is_none());
    assert!(value.get("evaluation").is_none());
    assert!(value["run"].get("distribution_id").is_none());
    assert!(value["run"].get("graph").is_none());
    assert!(value["run"].get("dynamo").is_none());
}

#[test]
fn websocket_lag_metrics_are_optional_native_distributions() {
    let mut accumulator = MetricsAccumulator::new();
    let mut measured = RecordIngest::minimal(0, 500_000_000, Phase::Profiling);
    measured.metric_overrides = vec![
        (
            MetricTagId::TimeToLastRoundTrip,
            MetricValue::Finite(300_000_000.0),
        ),
        (
            MetricTagId::AverageRoundTripTime,
            MetricValue::Finite(250_000_000.5),
        ),
    ];
    accumulator.process_record(&measured);
    accumulator.process_record(&RecordIngest::minimal(
        600_000_000,
        700_000_000,
        Phase::Profiling,
    ));

    let value = serde_json::to_value(NativeReport::new(&accumulator.summarize(), None)).unwrap();
    let last = &value["metrics"]["time_to_last_round_trip"];
    let average = &value["metrics"]["avg_round_trip_time"];
    assert_eq!(last["unit"], "ms");
    assert_eq!(last["series"][0]["stats"]["count"], 1);
    assert_eq!(last["series"][0]["stats"]["avg"], 300.0);
    assert_eq!(average["series"][0]["stats"]["count"], 1);
    assert_eq!(average["series"][0]["stats"]["avg"], 250.0000005);

    let empty = serde_json::to_value(NativeReport::new(&AccumulatorSummary::new(), None)).unwrap();
    assert!(empty["metrics"].get("time_to_last_round_trip").is_none());
    assert!(empty["metrics"].get("avg_round_trip_time").is_none());
}

#[test]
fn coordinator_finalization_flattens_common_and_pair_facts_into_run() {
    let run_metadata = ReportRunMetadata::new(
        format!("blake3:{}", "a".repeat(64)),
        "http",
        "graph",
        vec![
            ReportExtensionIdentity::new("zeta", Some("2.0.0".into())).unwrap(),
            ReportExtensionIdentity::new("alpha", None).unwrap(),
        ],
        vec![
            ReportEndpointProfileIdentity::new("primary", "messages").unwrap(),
            ReportEndpointProfileIdentity::new("judge", "chat").unwrap(),
        ],
    )
    .unwrap();
    let graph = ReportGraphRunInfo::new("dag_jsonl", 3, 9, 1, 2)
        .unwrap()
        .with_outcome(ReportGraphOutcomeInfo::new(6, 5, 1))
        .unwrap();
    let facts = ReportPairRunFacts::new().with_graph(graph);
    let report = NativeReport::new(&AccumulatorSummary::new(), None)
        .finalize_run(run_metadata, facts)
        .unwrap();

    let value = serde_json::to_value(&report).unwrap();
    let run = &value["run"];
    assert_eq!(run["distribution_id"], format!("blake3:{}", "a".repeat(64)));
    assert_eq!(run["transport"], "http");
    assert_eq!(run["workload"], "graph");
    assert_eq!(run["extensions"][0]["name"], "alpha");
    assert!(run["extensions"][0].get("version").is_none());
    assert_eq!(run["extensions"][1]["version"], "2.0.0");
    assert_eq!(run["endpoint_profiles"][0]["profile_id"], "primary");
    assert_eq!(run["endpoint_profiles"][1]["endpoint_id"], "chat");
    assert_eq!(run["graph"]["input_format"], "dag_jsonl");
    assert_eq!(run["graph"]["outcome"]["completed"], 5);
    assert!(run.get("evaluation_compatibility").is_none());
    assert_eq!(
        report.run.run_metadata().unwrap().distribution_id,
        format!("blake3:{}", "a".repeat(64))
    );
    assert!(report.run.is_finalized());
}

#[test]
fn coordinator_run_metadata_rejects_ambiguous_or_inexact_identity() {
    let endpoint = ReportEndpointProfileIdentity::new("default", "chat").unwrap();
    let invalid_digest = ReportRunMetadata::new(
        "blake3:abc",
        "online_http",
        "scheduled",
        Vec::new(),
        vec![endpoint.clone()],
    )
    .unwrap_err();
    assert!(invalid_digest.to_string().contains("64 lowercase"));

    let duplicate_profile = ReportRunMetadata::new(
        format!("blake3:{}", "b".repeat(64)),
        "online_http",
        "scheduled",
        Vec::new(),
        vec![endpoint.clone(), endpoint],
    )
    .unwrap_err();
    assert!(
        duplicate_profile
            .to_string()
            .contains("duplicate endpoint profile")
    );

    let duplicate_extension = ReportRunMetadata::new(
        format!("blake3:{}", "b".repeat(64)),
        "online_http",
        "scheduled",
        vec![
            ReportExtensionIdentity::new("same", None).unwrap(),
            ReportExtensionIdentity::new("same", Some("2".into())).unwrap(),
        ],
        vec![],
    )
    .unwrap_err();
    assert!(
        duplicate_extension
            .to_string()
            .contains("duplicate linked extension")
    );
}

#[test]
fn graph_pair_facts_reject_inconsistent_counts() {
    assert!(
        ReportGraphRunInfo::new("dag_jsonl", 1, 1, 1, 1)
            .unwrap()
            .with_outcome(ReportGraphOutcomeInfo::new(1, 1, 1))
            .is_err()
    );
}

#[test]
fn report_run_metadata_can_only_be_finalized_once() {
    let run_metadata = || {
        ReportRunMetadata::new(
            format!("blake3:{}", "c".repeat(64)),
            "online_http",
            "scheduled",
            Vec::new(),
            Vec::new(),
        )
        .unwrap()
    };
    let report = NativeReport::new(&AccumulatorSummary::new(), None)
        .finalize_run(run_metadata(), ReportPairRunFacts::new())
        .unwrap();
    let error = report
        .finalize_run(run_metadata(), ReportPairRunFacts::new())
        .unwrap_err();
    assert!(error.to_string().contains("already finalized"));
}

#[test]
fn v2_retains_labeled_endpoint_histogram_sidecars() {
    let mut summary = AccumulatorSummary::new();
    summary.insert_sidecar_metric(
        "vllm:request_latency_seconds",
        SidecarMetric::new(
            Some(Unit::Second),
            vec![SidecarSeries {
                labels: Some(BTreeMap::from([("model".to_string(), "m".to_string())])),
                endpoint_url: Some("http://server/metrics".to_string()),
                stats: SidecarStats::Histogram {
                    count: 2,
                    sum: MetricValue::Finite(0.3),
                    avg: Some(MetricValue::Finite(0.15)),
                    count_rate: Some(MetricValue::Finite(2.0)),
                    sum_rate: Some(MetricValue::Finite(0.3)),
                    percentiles: BTreeMap::from([(99, MetricValue::Finite(0.2))]),
                    buckets: BTreeMap::from([("0.1".to_string(), 1), ("+Inf".to_string(), 2)]),
                },
                timeslices: Vec::new(),
            }],
        ),
    );

    let value = serde_json::to_value(NativeReport::new(&summary, None)).unwrap();
    let metric = &value["metrics"]["vllm:request_latency_seconds"];
    assert_eq!(metric["type"], "histogram");
    assert_eq!(metric["unit"], "sec");
    assert_eq!(metric["series"][0]["endpoint_url"], "http://server/metrics");
    assert_eq!(metric["series"][0]["labels"]["model"], "m");
    assert_eq!(metric["series"][0]["stats"]["percentiles"]["p99"], 0.2);
    assert_eq!(metric["series"][0]["stats"]["buckets"]["+Inf"], 2);
}

#[test]
fn v2_inference_series_are_endpoint_model_sorted_with_owned_timeslices() {
    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
        slice_duration_ns: Some(1_000_000_000),
        ..MetricsConfig::default()
    });
    let mut endpoint_z = RecordIngest::minimal(100_000_000, 200_000_000, Phase::Profiling);
    endpoint_z.last_content_ns = Some(200_000_000);
    endpoint_z.dimensions = ModelEndpoint {
        endpoint_url: Some("https://endpoint-z/v1/chat/completions".to_string()),
        model: Some("model-b".to_string()),
    };
    let mut endpoint_a = RecordIngest::minimal(300_000_000, 500_000_000, Phase::Profiling);
    endpoint_a.last_content_ns = Some(500_000_000);
    endpoint_a.dimensions = ModelEndpoint {
        endpoint_url: Some("https://endpoint-a/v1/chat/completions".to_string()),
        model: Some("model-a".to_string()),
    };
    // Deliberately ingest reverse lexical order: report ordering is a value
    // contract, not an insertion/worker completion accident.
    accumulator.process_record(&endpoint_z);
    accumulator.process_record(&endpoint_a);

    let report = NativeReport::new(&accumulator.summarize(), None);
    let serialized = serde_json::to_string_pretty(&report.metrics["request_count"]).unwrap();
    assert_eq!(
        serialized,
        include_str!("../../tests/metrics/golden/native_v2_inference_series.json").trim_end()
    );
    let value = serde_json::to_value(report).unwrap();
    let latency = &value["metrics"]["request_latency"]["series"];
    assert_eq!(latency.as_array().map(Vec::len), Some(3));
    assert!(latency[0]["labels"].is_null());
    assert_eq!(latency[0]["stats"]["avg"], 150.0);
    assert_eq!(latency[1]["stats"]["avg"], 200.0);
    assert_eq!(latency[2]["stats"]["avg"], 100.0);
    assert_eq!(latency[0]["timeslices"][0]["stats"]["avg"], 150.0);
    assert_eq!(latency[1]["timeslices"][0]["stats"]["avg"], 200.0);
    assert_eq!(latency[2]["timeslices"][0]["stats"]["avg"], 100.0);
}

#[test]
fn report_redacts_url_credentials_at_the_serialization_boundary() {
    // Query and userinfo credentials may drive dispatch, but the
    // committed native-v2 report never persists them — in the run summary
    // endpoint lists, in inference series, or in sidecar series.
    let credentialed =
        "http://user:planted-userinfo@endpoint.test:8000/v1?api_key=planted-query-secret&keep=1";
    let redacted = "http://<redacted>@endpoint.test:8000/v1?api_key=<redacted>&keep=1";

    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
    let mut record = RecordIngest::minimal(100_000_000, 200_000_000, Phase::Profiling);
    record.last_content_ns = Some(200_000_000);
    record.dimensions = ModelEndpoint {
        endpoint_url: Some(credentialed.to_string()),
        model: Some("model-a".to_string()),
    };
    accumulator.process_record(&record);

    let mut outcome = RunOutcome {
        summary: ReportSummary {
            endpoints_configured: vec![credentialed.to_string()],
            endpoints_successful: vec![credentialed.to_string()],
            ..ReportSummary::default()
        },
        ..RunOutcome::default()
    };
    outcome.server_metrics.insert(
        "vllm:uptime".to_string(),
        SidecarMetric::new(
            None,
            vec![SidecarSeries {
                labels: None,
                endpoint_url: Some(credentialed.to_string()),
                stats: SidecarStats::Counter {
                    total: MetricValue::Finite(1.0),
                    rate: None,
                    rate_avg: None,
                    rate_min: None,
                    rate_max: None,
                    rate_std: None,
                },
                timeslices: Vec::new(),
            }],
        ),
    );

    let report = NativeReport::from_outcome(&accumulator.summarize(), &outcome);
    let serialized = serde_json::to_string(&report).unwrap();
    for secret in ["planted-userinfo", "planted-query-secret"] {
        assert!(
            !serialized.contains(secret),
            "{secret} persisted in the native-v2 report"
        );
    }
    let value = serde_json::to_value(&report).unwrap();
    assert_eq!(value["summary"]["endpoints_configured"][0], redacted);
    assert_eq!(value["summary"]["endpoints_successful"][0], redacted);
    // series[0] is the unlabeled aggregate; series[1] is the ingested
    // record's labeled (model-a, endpoint) series.
    assert_eq!(
        value["metrics"]["request_count"]["series"][1]["endpoint_url"],
        redacted
    );
    assert_eq!(
        value["server_metrics"]["vllm:uptime"]["series"][0]["endpoint_url"],
        redacted
    );
}
