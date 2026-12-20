// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selected summary controls; native byte fixtures remain authoritative.

use super::*;
use crate::export::selected_summary::validate_input_config;
use aiperf_core::model::report::export_config::ProfileSummaryPhaseRole;
use aiperf_core::model::report::export_config::ProfileSummaryPhaseTarget;
use aiperf_core::model::report::export_config::ProfileSummaryPolicy;
use aiperf_core::model::report::export_config::ProfileSummaryProjectionContext;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use serde_json::json;
use std::collections::BTreeSet;

fn selected() -> GenaiPerfExportConfig {
    let mut config = cfg(None).genai_perf;
    config.envelope.profile_contract = ProfileArtifactContract::AgentX1_0_12;
    config
}

#[test]
fn selected_error_only_curves_preserve_native_and_observed_values() {
    let mut report = report_with(BTreeMap::from([
        ("error_request_count".to_owned(), counter("requests", 2.0)),
        ("effective_concurrency".to_owned(), scalar("requests", 0.5)),
        ("credit_to_start_latency".to_owned(), scalar("ms", 3.0)),
    ]));
    report.warmup_metrics = Some(report.metrics.clone());
    let original = report.metrics.clone();
    let native: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    let selected: Value =
        serde_json::from_str(&render_json(&report, &selected()).unwrap()).unwrap();
    let expected = json!({
        "unit": "tokens/sec", "avg": 0.0, "p50": 0.0, "p90": 0.0,
        "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0, "std": 0.0,
    });
    for (native, selected) in [
        (&native, &selected),
        (&native["warmup_metrics"], &selected["warmup_metrics"]),
    ] {
        assert!(native.get("effective_decode_throughput").is_none());
        assert_eq!(selected["effective_decode_throughput"], expected);
        assert_eq!(
            selected["effective_concurrency"],
            native["effective_concurrency"]
        );
        let keys: Vec<_> = selected
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let position = |tag| keys.iter().position(|key| *key == tag).unwrap();
        assert!(position("effective_concurrency") < position("effective_decode_throughput"));
        assert!(position("active_total_throughput") < position("credit_to_start_latency"));
    }
    assert_eq!(report.metrics, original);
    report.metrics.insert(
        "effective_decode_throughput".to_owned(),
        scalar("tokens/sec", 7.0),
    );
    let value: Value =
        serde_json::from_str(&render_json(&report, &self::selected()).unwrap()).unwrap();
    assert_eq!(
        value["effective_decode_throughput"],
        json!({"unit": "tokens/sec", "avg": 7.0})
    );
}

#[test]
fn selected_empty_curves_require_typed_error_only_population_per_phase() {
    for errors in [None, Some(0.0), Some(-1.0)] {
        let mut report = report_with(BTreeMap::new());
        if let Some(errors) = errors {
            report.metrics.insert(
                "error_request_count".to_owned(),
                counter("requests", errors),
            );
        }
        let value: Value =
            serde_json::from_str(&render_json(&report, &selected()).unwrap()).unwrap();
        assert!(value.get("effective_decode_throughput").is_none());
    }
    let mut success = counter("requests", 1.0);
    // An unreadable success entry must not be mistaken for absent success.
    success.series.clear();
    let report = report_with(BTreeMap::from([
        ("request_count".to_owned(), success),
        ("error_request_count".to_owned(), counter("requests", 1.0)),
    ]));
    let mut report = report;
    report.warmup_metrics = Some(BTreeMap::from([(
        "error_request_count".to_owned(),
        counter("requests", 1.0),
    )]));
    let value: Value = serde_json::from_str(&render_json(&report, &selected()).unwrap()).unwrap();
    assert!(value.get("effective_decode_throughput").is_none());
    assert_eq!(
        value["warmup_metrics"]["effective_decode_throughput"]["avg"],
        0.0
    );
}

#[test]
fn selected_empty_curves_reject_unusable_errors_and_preserve_unprojectable_curves() {
    for total in [
        ReportValue::NonFinite(f64::NAN),
        ReportValue::Finite(f64::NAN),
        ReportValue::Finite(f64::INFINITY),
        ReportValue::Finite(f64::NEG_INFINITY),
    ] {
        let mut errors = counter("requests", 1.0);
        let ReportStats::Counter(stats) = &mut errors.series[0].stats else {
            panic!("unexpected test case");
        };
        stats.total = total;
        let mut collected = Vec::new();
        add_agentx_empty_curves(
            &BTreeMap::from([("error_request_count".to_owned(), errors)]),
            &mut collected,
        );
        assert!(collected.is_empty());
    }
    let mut errors = counter("requests", 1.0);
    errors.series.push(errors.series[0].clone());
    let mut collected = Vec::new();
    add_agentx_empty_curves(
        &BTreeMap::from([("error_request_count".to_owned(), errors)]),
        &mut collected,
    );
    assert!(collected.is_empty());

    let mut curve = counter("custom-unit", 7.0);
    curve.series.clear();
    let mut collected = Vec::new();
    add_agentx_empty_curves(
        &BTreeMap::from([
            ("error_request_count".to_owned(), counter("requests", 1.0)),
            ("effective_decode_throughput".to_owned(), curve),
        ]),
        &mut collected,
    );
    assert_eq!(collected.len(), 12);
    assert!(
        !collected
            .iter()
            .any(|(tag, _)| tag == "effective_decode_throughput")
    );
}

fn decoded_config(value: Value) -> aiperf_core::model::report::export_config::ProjectedConfigView {
    aiperf_core::model::report::export_config::ProjectedConfigView::new(
        value,
        Vec::new(),
        aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS,
    )
    .unwrap()
}

#[test]
fn selected_exact_records_overlay_preserves_authoring_projection() {
    use aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS;
    use aiperf_core::model::report::export_config::ProjectedConfigView;
    use aiperf_core::model::report::export_config::RecordsBacking;
    use aiperf_core::model::report::export_config::RecordsCoverage;
    use serde_json::value::RawValue;

    const RECORDS: &str =
        r#"[ {"id":18446744073709551616,"text":"\u0041"}, {"id":18446744073709551617,"n":1e2} ]"#;
    let mut original = public_input();
    original["datasets"] = json!([{
        "type": "file", "name": "inline", "format": "weka_trace",
        "records": serde_json::from_str::<Value>(RECORDS).unwrap(),
    }]);
    original["runtime"] = json!({"workers": 1, "worker_groups": 2});
    let mut supplied = context();
    supplied.public_datasets.clear();
    let mut config = selected();
    config.envelope.profile_summary_context = Some(supplied);
    config.envelope.input_config = Some(
        ProjectedConfigView::new(
            original.clone(),
            vec![RecordsBacking::new(
                0,
                0,
                RecordsCoverage::WholeMember,
                RawValue::from_string(RECORDS.to_owned()).unwrap(),
            )],
            PROJECTED_CONFIG_LIMITS,
        )
        .unwrap(),
    );
    let report = streaming_report();
    let text = render_json(&report, &config).unwrap();
    #[derive(serde::Deserialize)]
    struct Document {
        input_config: Input,
    }
    #[derive(serde::Deserialize)]
    struct Input {
        datasets: Vec<Dataset>,
    }
    #[derive(serde::Deserialize)]
    struct Dataset {
        records: Box<RawValue>,
    }
    let emitted: Document = serde_json::from_str(&text).unwrap();
    assert_eq!(emitted.input_config.datasets[0].records.get(), RECORDS);
    let selected_value: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(selected_value["schema_version"], "1.4");
    assert!(selected_value["input_config"].get("transport").is_none());
    assert!(
        selected_value["input_config"]["runtime"]
            .get("worker_groups")
            .is_none()
    );
    assert!(
        selected_value["input_config"]["artifacts"]
            .get("raw_path")
            .is_none()
    );
    assert_eq!(selected_value["input_config"]["artifacts"]["raw"], true);
    assert_eq!(
        selected_value["metadata"]["aiperf_native"]["input_config_residual"]["/runtime/worker_groups"],
        2
    );
    assert_eq!(
        reconstruct_authoring(
            &selected_value["input_config"],
            &selected_value["metadata"]["aiperf_native"],
        ),
        original,
    );
    config.envelope.profile_contract = ProfileArtifactContract::Native;
    let native_text = render_json(&report, &config).unwrap();
    let native: Document = serde_json::from_str(&native_text).unwrap();
    assert_eq!(native.input_config.datasets[0].records.get(), RECORDS);
    let native_value: Value = serde_json::from_str(&native_text).unwrap();
    assert_eq!(native_value["schema_version"], "1.8");
    assert_eq!(native_value["input_config"]["runtime"]["worker_groups"], 2);
    assert_eq!(
        native_value["input_config"]["artifacts"]["raw_path"],
        "custom-raw.jsonl"
    );
}

fn public_input() -> Value {
    json!({
        "models": {"items": [{"name": "synthetic-model"}]},
        "endpoint": {"urls": ["http://127.0.0.1:1"], "type": "chat", "extra": {"a/b~c": null}},
        "datasets": [{"type": "public", "name": "authored-display", "source": {"revision": "synthetic-revision"},
            "synthesis": {"speedup_ratio": 1.0, "idle_gap_cap_seconds": 300.0,
                "t_star_random_seed": 2, "cache_bust_target": "first_turn_suffix"},
            "cache_bust": {"target": "system_prefix"}}],
        "phases": [{"name": "profiling", "kind": "profiling", "type": "concurrency", "concurrency": 1, "requests": 1}],
        "artifacts": {"records_path": "custom-records.jsonl", "raw_path": "custom-raw.jsonl"},
        "metrics": {"slice_duration_seconds": 1.5},
        "system_idle_gap_cap_seconds": 10.0,
        "trajectory_start_min_ratio": 0.25,
        "trajectory_start_max_ratio": 0.75,
        "random_seed": 17, "random_seed_replay_scope": "fixture-only",
        "transport": {"kind": "dry_run", "preserve_null": null}
    })
}

fn context() -> ProfileSummaryProjectionContext {
    ProfileSummaryProjectionContext {
        public_datasets: BTreeMap::from([(0, "semianalysis_cc_traces_weka_062126".to_owned())]),
        phase_targets: vec![ProfileSummaryPhaseTarget {
            index: 0,
            role: ProfileSummaryPhaseRole::Profiling,
            resolved_sessions: Some(4),
            policies: BTreeSet::from([
                ProfileSummaryPolicy::SystemIdleGapCapSeconds,
                ProfileSummaryPolicy::TrajectoryStartMinRatio,
                ProfileSummaryPolicy::TrajectoryStartMaxRatio,
            ]),
        }],
        records_jsonl_enabled: true,
        raw_enabled: true,
    }
}

fn write_source_pointer(root: &mut Value, pointer: &str, value: Value) {
    let (parent, key) = pointer.rsplit_once('/').unwrap();
    let key = key.replace("~1", "/").replace("~0", "~");
    root.pointer_mut(parent)
        .unwrap()
        .as_object_mut()
        .unwrap()
        .insert(key, value);
}

fn remove_derived_pointer(root: &mut Value, pointer: &str) {
    let (parent, key) = pointer.rsplit_once('/').unwrap();
    let key = key.replace("~1", "/").replace("~0", "~");
    assert!(
        root.pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(&key)
            .is_some()
    );
}

fn reconstruct_authoring(input: &Value, native: &Value) -> Value {
    // Test-only inverse of the fixed exporter ledger. No input patch language
    // or production executable-pointer facility is exposed.
    let mut restored = input.clone();
    let mut relocated = Vec::new();
    for (source, targets) in native["input_config_relocations"].as_object().unwrap() {
        let targets = targets.as_array().unwrap();
        let first = targets[0]
            .as_str()
            .unwrap()
            .strip_prefix("/input_config")
            .unwrap();
        let value = input.pointer(first).unwrap();
        for target in targets {
            let target = target
                .as_str()
                .unwrap()
                .strip_prefix("/input_config")
                .unwrap();
            assert_eq!(input.pointer(target), Some(value));
            relocated.push(target.to_owned());
        }
        write_source_pointer(&mut restored, source, value.clone());
    }
    for target in relocated {
        remove_derived_pointer(&mut restored, &target);
    }
    for target in native["input_config_derived"].as_object().unwrap().keys() {
        remove_derived_pointer(&mut restored, target.strip_prefix("/input_config").unwrap());
    }
    for (source, value) in native["input_config_residual"].as_object().unwrap() {
        write_source_pointer(&mut restored, source, value.clone());
    }
    restored
}

#[test]
fn selected_csv_and_parquet_paths_are_redacted_residuals() {
    let mut original = public_input();
    original["artifacts"]["records_csv_path"] = json!("results.csv");
    original["artifacts"]["records_parquet_path"] = json!("sk-parquet-secret");
    let mut config = aiperf_core::model::report::export_config::ExportConfig {
        genai_perf: selected(),
        ..Default::default()
    };
    config.genai_perf.envelope.input_config = Some(decoded_config(original));
    config.genai_perf.envelope.profile_summary_context = Some(context());
    config.redact_secret_values(&aiperf_core::model::exchange::redact::SecretValues::new([
        "sk-parquet-secret".to_owned(),
    ]));
    let value: Value =
        serde_json::from_str(&render_json(&streaming_report(), &config.genai_perf).unwrap())
            .expect("selected CSV and Parquet paths validate");
    let artifacts = &value["input_config"]["artifacts"];
    assert_eq!(artifacts["records"], json!(["jsonl"]));
    assert_eq!(artifacts["raw"], true);
    assert!(artifacts.get("records_csv_path").is_none());
    assert!(artifacts.get("records_parquet_path").is_none());
    let residual = &value["metadata"]["aiperf_native"]["input_config_residual"];
    assert_eq!(residual["/artifacts/records_csv_path"], "results.csv");
    assert_eq!(
        residual["/artifacts/records_parquet_path"],
        "[REDACTED:env-sourced]"
    );
    assert!(!value.to_string().contains("sk-parquet-secret"));
}

#[test]
fn selected_file_dataset_format_still_fails_closed_after_artifact_residuals() {
    let mut original = public_input();
    original["datasets"] = json!([{
        "name": "request-replay", "type": "file", "path": "traces",
        "format": "agent_recording", "sampling": "sequential"
    }]);
    original["artifacts"]["records_csv_path"] = json!("results.csv");
    original["artifacts"]["records_parquet_path"] = json!("results.parquet");
    let mut file_context = context();
    file_context.public_datasets.clear();
    let error = validate_input_config(&original, &file_context)
        .expect_err("agent_recording remains outside the pinned DatasetFormat enum");
    assert!(
        error
            .to_string()
            .contains("input_config shape is unsupported")
    );
}

#[test]
fn selected_full_pass_sessions_all_is_validated_and_rendered() {
    let mut original = public_input();
    let phase = original["phases"][0].as_object_mut().unwrap();
    phase.remove("requests");
    phase.insert("sessions".to_owned(), json!("all"));
    crate::export::selected_summary::validate_input_config(&original, &context()).unwrap();

    let mut config = selected();
    config.envelope.input_config = Some(decoded_config(original.clone()));
    config.envelope.profile_summary_context = Some(context());
    let value: Value =
        serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
    assert_eq!(value["input_config"]["phases"][0]["sessions"], 4);
    let native = &value["metadata"]["aiperf_native"];
    assert_eq!(native["input_config_residual"]["/phases/0/sessions"], "all");
    assert_eq!(
        native["input_config_derived"]["/input_config/phases/0/sessions"],
        "resolved_typed_session_bound"
    );
    assert_eq!(
        reconstruct_authoring(&value["input_config"], native),
        original
    );
    if let Some(path) = std::env::var_os("AIPERF_TEST_SELECTED_FULL_PASS_OUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    }
}

#[test]
fn absent_and_explicit_native_keep_existing_golden_bytes() {
    let report = streaming_report();
    let mut config = cfg(None).genai_perf;
    let absent = render_json(&report, &config).unwrap();
    config.envelope.profile_contract = ProfileArtifactContract::Native;
    assert_eq!(render_json(&report, &config).unwrap(), absent);
    let parsed: Value = serde_json::from_str(&absent).unwrap();
    assert_eq!(parsed["schema_version"], "1.8");
    assert!(parsed.pointer("/metadata/aiperf_native").is_none());
}

#[test]
fn selected_metric_presence_is_phase_local_and_leaves_native_metrics_unchanged() {
    fn metrics(requests: Option<f64>, errors: Option<f64>) -> BTreeMap<String, MetricEntry> {
        let total = requests.unwrap_or_default() + errors.unwrap_or_default();
        let rate = if total > 0.0 {
            100.0 * errors.unwrap_or_default() / total
        } else {
            0.0
        };
        let mut metrics = BTreeMap::from([
            (
                "completed_request_count".to_owned(),
                scalar("requests", total),
            ),
            ("request_error_rate".to_owned(), scalar("%", rate)),
            ("fixture_extension".to_owned(), scalar("ms", 7.0)),
            ("adj_fixture_scalar".to_owned(), scalar("K", 7.0)),
            ("adj_output_token_count".to_owned(), scalar("tokens", 5.0)),
            (
                "adj_fixture_distribution".to_owned(),
                dist(
                    "K",
                    2,
                    Some(fin(1.0)),
                    Some(fin(1.0)),
                    Some(fin(1.0)),
                    Some(ReportValue::NonFinite(f64::INFINITY)),
                    BTreeMap::new(),
                ),
            ),
            (
                "adj_request_latency".to_owned(),
                dist(
                    "ms",
                    3,
                    Some(ReportValue::NonFinite(f64::INFINITY)),
                    Some(fin(1.0)),
                    Some(ReportValue::NonFinite(f64::INFINITY)),
                    Some(ReportValue::NonFinite(f64::INFINITY)),
                    BTreeMap::from([("p99".to_owned(), ReportValue::NonFinite(f64::INFINITY))]),
                ),
            ),
            (
                "request_latency".to_owned(),
                dist(
                    "ms",
                    2,
                    Some(fin(1.0)),
                    Some(fin(1.0)),
                    Some(fin(1.0)),
                    Some(ReportValue::NonFinite(f64::INFINITY)),
                    BTreeMap::new(),
                ),
            ),
        ]);
        metrics.insert(
            "adj_effective_latency".to_owned(),
            metrics["adj_request_latency"].clone(),
        );
        for (tag, value) in [("request_count", requests), ("error_request_count", errors)] {
            if let Some(value) = value {
                metrics.insert(tag.to_owned(), counter("requests", value));
            }
        }
        metrics
    }

    let cases = [
        (None, None),
        (Some(2.0), None),
        (None, Some(1.0)),
        (Some(0.0), Some(0.0)),
        (Some(2.0), Some(0.0)),
        (Some(0.0), Some(1.0)),
        (Some(2.0), Some(1.0)),
    ];
    for (index, &(requests, errors)) in cases.iter().enumerate() {
        let warmup = cases[cases.len() - index - 1];
        let mut report = report_with(metrics(requests, errors));
        report.warmup_metrics = Some(metrics(warmup.0, warmup.1));
        let native_config = cfg(None).genai_perf;
        let native_bytes = render_json(&report, &native_config).unwrap();
        let native: Value = serde_json::from_str(&native_bytes).unwrap();
        let mut config = selected();
        config
            .envelope
            .metadata
            .insert("sibling".to_owned(), json!({"present": false}));
        let value: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
        let csv = render_csv(&report, &config).unwrap();
        let rows: BTreeSet<String> = csv::ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .from_reader(csv.as_bytes())
            .records()
            .map(|row| row.unwrap().get(0).unwrap_or_default().to_owned())
            .collect();
        for (tag, entry) in &report.metrics {
            let projected = project(tag, entry).unwrap();
            let name = format_metric_name(&projected.header, &projected.unit);
            let expected = match tag.as_str() {
                "completed_request_count" => requests.is_some() && errors.is_some(),
                "request_error_rate" => requests
                    .zip(errors)
                    .is_some_and(|(requests, errors)| requests + errors > 0.0),
                "adj_effective_latency" => false,
                "adj_request_latency" => errors.is_some_and(|errors| errors > 0.0),
                _ => true,
            };
            assert_eq!(rows.contains(&name), expected, "CSV {tag}: case {index}");
        }
        for (selected_phase, native_phase, (requests, errors)) in [
            (&value, &native, (requests, errors)),
            (&value["warmup_metrics"], &native["warmup_metrics"], warmup),
        ] {
            let dependencies = requests.is_some() && errors.is_some();
            assert_eq!(
                selected_phase.get("completed_request_count").is_some(),
                dependencies
            );
            assert_eq!(
                selected_phase.get("request_error_rate").is_some(),
                requests
                    .zip(errors)
                    .is_some_and(|(requests, errors)| requests + errors > 0.0),
            );
            for tag in ["adj_request_latency", "adj_effective_latency"] {
                assert_eq!(
                    selected_phase.get(tag).is_some(),
                    tag != "adj_effective_latency" && errors.is_some_and(|errors| errors > 0.0),
                );
                if let Some(adjusted) = selected_phase.get(tag) {
                    assert!(adjusted.get("std").is_none());
                    assert_eq!(adjusted.get("avg"), Some(&Value::Null));
                    assert_eq!(adjusted.get("p99"), Some(&Value::Null));
                }
            }
            for tag in ["completed_request_count", "request_error_rate"] {
                if let Some(metric) = selected_phase.get(tag) {
                    assert_eq!(Some(metric), native_phase.get(tag), "{tag}");
                }
            }
            for tag in [
                "request_count",
                "error_request_count",
                "request_latency",
                "fixture_extension",
                "adj_fixture_scalar",
                "adj_fixture_distribution",
                "adj_output_token_count",
            ] {
                assert_eq!(selected_phase.get(tag), native_phase.get(tag), "{tag}");
            }
            assert!(native_phase["adj_request_latency"].get("std").is_none());
        }
        assert_eq!(value["metadata"]["sibling"], json!({"present": false}));
        assert_eq!(render_json(&report, &native_config).unwrap(), native_bytes);
    }
}

#[test]
fn selected_metric_presence_uses_actual_accumulator_phase_populations() {
    use crate::metrics::MetricsAccumulator;
    use aiperf_core::model::metrics::{ExportContext, Phase, RecordIngest, RunOutcome};

    for (successes, errors) in [(2, 0), (0, 2), (2, 1)] {
        let mut accumulator = MetricsAccumulator::new();
        for (phase, successes, errors) in
            [(Phase::Profiling, successes, errors), (Phase::Warmup, 2, 1)]
        {
            for index in 0..successes + errors {
                let start = i64::from(index) * 1_000_000;
                let mut record = RecordIngest::minimal(start, start + 500_000, phase);
                record.dimensions.model = Some("fixture-model".to_owned());
                record.dimensions.endpoint_url =
                    Some("http://127.0.0.1:1/v1/chat/completions".to_owned());
                record.errored = index >= successes;
                if !record.errored {
                    record.last_content_ns = Some(record.end_ns);
                }
                assert_eq!(
                    aiperf_core::model::metrics::outcome::Outcome::of_record(&record).is_success(),
                    !record.errored,
                );
                accumulator.process_record(&record);
            }
        }
        let profiling = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        let warmup = accumulator.export_results(&ExportContext::phase(Phase::Warmup));
        assert_eq!(
            profiling.finite_value(MetricTagId::RequestCount),
            (successes > 0).then_some(f64::from(successes)),
        );
        assert_eq!(
            profiling.finite_value(MetricTagId::ErrorRequestCount),
            (errors > 0).then_some(f64::from(errors)),
        );
        assert_eq!(warmup.finite_value(MetricTagId::RequestCount), Some(2.0));
        assert_eq!(
            warmup.finite_value(MetricTagId::ErrorRequestCount),
            Some(1.0)
        );
        let outcome = RunOutcome {
            warmup: Some(warmup),
            ..RunOutcome::default()
        };
        let report = NativeReport::from_outcome(&profiling, &outcome);
        for entry in report.metrics.values() {
            assert_eq!(
                entry
                    .series
                    .iter()
                    .filter(|series| series.labels.is_none() && series.endpoint_url.is_none())
                    .count(),
                1,
            );
        }
        let native_bytes = render_json(&report, &cfg(None).genai_perf).unwrap();
        let native_csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
        let selected_csv = render_csv(&report, &selected()).unwrap();
        let row_names = |text: &str| {
            csv::ReaderBuilder::new()
                .has_headers(false)
                .flexible(true)
                .from_reader(text.as_bytes())
                .records()
                .map(|record| record.unwrap().get(0).unwrap_or_default().to_owned())
                .collect::<BTreeSet<_>>()
        };
        let native_rows = row_names(&native_csv);
        let selected_rows = row_names(&selected_csv);
        for (tag, expected) in [
            ("completed_request_count", successes > 0 && errors > 0),
            ("request_error_rate", successes > 0 && errors > 0),
            ("adj_request_latency", successes > 0 && errors > 0),
        ] {
            if let Some(projected) = report
                .metrics
                .get(tag)
                .and_then(|entry| project(tag, entry))
            {
                let name = format_metric_name(&projected.header, &projected.unit);
                assert!(native_rows.contains(&name), "{tag}");
                assert_eq!(
                    selected_rows.contains(&name),
                    expected,
                    "{tag}: successes={successes}, errors={errors}"
                );
            } else {
                assert!(!expected, "missing native {tag}");
            }
        }
        assert_eq!(
            render_csv(&report, &cfg(None).genai_perf).unwrap(),
            native_csv
        );
        let native: Value = serde_json::from_str(&native_bytes).unwrap();
        let value: Value =
            serde_json::from_str(&render_json(&report, &selected()).unwrap()).unwrap();
        assert_eq!(
            native.get("request_count").is_some(),
            successes > 0,
            "successes={successes}, errors={errors}"
        );
        assert_eq!(
            native.get("error_request_count").is_some(),
            errors > 0,
            "successes={successes}, errors={errors}"
        );
        assert_eq!(
            value.get("completed_request_count").is_some(),
            successes > 0 && errors > 0
        );
        assert_eq!(
            value.get("request_error_rate").is_some(),
            successes > 0 && errors > 0
        );
        assert_eq!(
            value["warmup_metrics"]["completed_request_count"]["avg"],
            3.0
        );
        assert!(
            (value["warmup_metrics"]["request_error_rate"]["avg"]
                .as_f64()
                .unwrap()
                - 100.0 / 3.0)
                .abs()
                < 1e-12
        );
        let adjusted = &value["warmup_metrics"]["adj_request_latency"];
        assert!(adjusted.is_object());
        assert!(adjusted.get("std").is_none());
        assert_eq!(adjusted.get("avg"), Some(&Value::Null));
        assert!(
            native["warmup_metrics"]["adj_request_latency"]
                .get("std")
                .is_none()
        );
        assert_eq!(
            render_json(&report, &cfg(None).genai_perf).unwrap(),
            native_bytes
        );
    }
}

/// The fixture was independently executed through AgentX's record processor,
/// records manager and JSON exporter, not generated from Native statistics.
/// These admitted columns isolate aggregation/reporting from transport admission;
/// transport-specific response-end controls belong to the HTTP sink suite.
#[test]
fn selected_effective_latency_matches_e4bb_record_api_without_changing_native() {
    use crate::metrics::MetricsAccumulator;
    use aiperf_core::model::metrics::{ExportContext, Phase, RecordIngest, RunOutcome};

    let fixture: Value = serde_json::from_str(&crate::export::fixture_archive::decode_str(
        include_bytes!("oracle_e4bb_effective_latency_record_api.json.zst"),
    ))
    .unwrap();
    let mut mismatches = Vec::new();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let columns = &case["column_store"]["columns"];
        let mut accumulator = MetricsAccumulator::new();
        for phase in [Phase::Profiling, Phase::Warmup] {
            for index in 0..columns["start_ns"].as_array().unwrap().len() {
                let ns = |column: &str| columns[column][index].as_f64().map(|v| v as i64);
                let start = ns("start_ns").unwrap();
                let end = ns("end_ns").unwrap();
                // A distinct Native terminal makes accidental reuse of its
                // fallback observable on the error/no-response cases.
                let mut record = RecordIngest::minimal(start, end + 9_000_000, phase);
                record.correlation_id = format!("{name}-{phase:?}-{index}");
                record.dimensions.model = Some("deepseek-ai/DeepSeek-V4-Pro-0813".to_owned());
                record.admit_ns = ns("credit_issued_ns");
                record.errored = columns["has_error"][index] == 1;
                record.http.agentx_metadata_end_offset_ns = Some(end - start);
                if !record.errored {
                    record.http.last_response_ns = Some(end - start);
                    record.last_content_ns = Some(end);
                    record.first_token_ns = Some(end);
                    record.first_output_token_ns = Some(end);
                    record.last_token_ns = Some(end);
                    record.tokens.output = Some(1);
                }
                accumulator.process_record(&record);
            }
        }
        let summary = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        let outcome = RunOutcome {
            warmup: Some(accumulator.export_results(&ExportContext::phase(Phase::Warmup))),
            ..RunOutcome::default()
        };
        let report = NativeReport::from_outcome(&summary, &outcome);
        let native_bytes = render_json(&report, &cfg(None).genai_perf).unwrap();
        let native_csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
        let native: Value = serde_json::from_str(&native_bytes).unwrap();
        let selected_value: Value =
            serde_json::from_str(&render_json(&report, &selected()).unwrap()).unwrap();
        let expected = &case["expected_json_metrics"]["effective_latency"];
        for (phase, actual) in [
            ("profiling", &selected_value),
            ("warmup", &selected_value["warmup_metrics"]),
        ] {
            if expected.is_null() {
                if actual.get("effective_latency").is_some() {
                    mismatches.push(format!("{name}/{phase}: unexpected effective_latency"));
                }
            } else {
                for (stat, expected) in expected.as_object().unwrap() {
                    let actual = &actual["effective_latency"][stat];
                    let matches = match (actual.as_f64(), expected.as_f64()) {
                        (Some(actual), Some(expected)) => {
                            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0)
                        }
                        _ => actual == expected,
                    };
                    if !matches {
                        mismatches.push(format!("{name}/{phase}/{stat}: {actual} != {expected}"));
                    }
                }
            }
            if actual.get("adj_effective_latency").is_some() {
                mismatches.push(format!("{name}/{phase}: unexpected adj_effective_latency"));
            }
        }
        if columns["has_error"].as_array().unwrap().contains(&json!(1))
            && name != "error_missing_issuer"
        {
            assert_eq!(
                native["effective_latency"]["avg"],
                json!(64.0 / 3.0),
                "{name}"
            );
            assert!(native.get("adj_effective_latency").is_some(), "{name}");
        }
        let selected_csv = render_csv(&report, &selected()).unwrap();
        let csv_rows: Vec<_> = csv::ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .from_reader(selected_csv.as_bytes())
            .records()
            .map(Result::unwrap)
            .collect();
        let row_name = |tag| {
            report
                .metrics
                .get(tag)
                .and_then(|entry| project(tag, entry))
                .map(|metric| format_metric_name(&metric.header, &metric.unit))
        };
        if let Some(adjusted) = row_name("adj_effective_latency")
            && csv_rows
                .iter()
                .any(|row| row.get(0) == Some(adjusted.as_str()))
        {
            mismatches.push(format!("{name}/csv: unexpected adj_effective_latency"));
        }
        let effective_rows: Vec<_> = csv_rows
            .iter()
            .filter(|row| row.get(0) == Some("Effective Latency (CO-aware) (ms)"))
            .collect();
        match (expected["avg"].as_f64(), effective_rows.as_slice()) {
            (Some(expected), [row]) => {
                let actual = row.get(1).unwrap();
                let expected = format!("{expected:.2}");
                if actual != expected {
                    mismatches.push(format!("{name}/csv/avg: {actual} != {expected}"));
                }
            }
            (Some(_), rows) => mismatches.push(format!(
                "{name}/csv: expected one effective_latency row, got {}",
                rows.len()
            )),
            (None, []) => {}
            (None, _) => mismatches.push(format!("{name}/csv: unexpected effective_latency")),
        }
        assert_eq!(
            render_json(&report, &cfg(None).genai_perf).unwrap(),
            native_bytes
        );
        assert_eq!(
            render_csv(&report, &cfg(None).genai_perf).unwrap(),
            native_csv
        );
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn selected_materialized_synthesis_window_is_conserved_without_phase_inference() {
    for (min, max) in [
        (json!(0), json!(1)),
        (json!(0.25), json!(0.75)),
        (json!(0.5), json!(0.5)),
        (Value::Null, json!(0.75)),
    ] {
        let mut original = public_input();
        original["datasets"][0]["synthesis"]["trajectory_start_min_ratio"] = min.clone();
        original["datasets"][0]["synthesis"]["trajectory_start_max_ratio"] = max.clone();
        crate::export::selected_summary::validate_input_config(&original, &context()).unwrap();
        let mut config = selected();
        config.envelope.input_config = Some(decoded_config(original.clone()));
        config.envelope.profile_summary_context = Some(context());
        let value: Value =
            serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
        let native = &value["metadata"]["aiperf_native"];
        for (key, expected) in [
            ("trajectory_start_min_ratio", min),
            ("trajectory_start_max_ratio", max),
        ] {
            assert!(
                value["input_config"]["datasets"][0]["synthesis"]
                    .get(key)
                    .is_none()
            );
            assert_eq!(
                native["input_config_residual"][format!("/datasets/0/synthesis/{key}")],
                expected
            );
        }
        assert_eq!(
            value["input_config"]["phases"][0]["trajectory_start_min_ratio"],
            0.25
        );
        assert_eq!(
            value["input_config"]["phases"][0]["trajectory_start_max_ratio"],
            0.75
        );
        assert_eq!(
            reconstruct_authoring(&value["input_config"], native),
            original
        );
    }
}

#[test]
fn selected_materialized_synthesis_window_keeps_strict_admission() {
    for invalid in [
        json!(true),
        json!("0.25"),
        json!(-0.1),
        json!(1.1),
        json!([]),
        json!({}),
    ] {
        for key in ["trajectory_start_min_ratio", "trajectory_start_max_ratio"] {
            let mut original = public_input();
            original["datasets"][0]["synthesis"][key] = invalid.clone();
            assert!(
                crate::export::selected_summary::validate_input_config(&original, &context())
                    .is_err(),
                "{key}: {invalid}"
            );
        }
    }
    let mut reversed = public_input();
    reversed["datasets"][0]["synthesis"]["trajectory_start_min_ratio"] = json!(0.9);
    reversed["datasets"][0]["synthesis"]["trajectory_start_max_ratio"] = json!(0.1);
    assert!(crate::export::selected_summary::validate_input_config(&reversed, &context()).is_err());
    for neighbor in ["trajectoryStartMinRatio", "trajectory_start_other_ratio"] {
        let mut original = public_input();
        original["datasets"][0]["synthesis"]["trajectory_start_min_ratio"] = json!(0.25);
        original["datasets"][0]["synthesis"][neighbor] = json!(0.25);
        assert!(
            crate::export::selected_summary::validate_input_config(&original, &context()).is_err()
        );
    }
}

#[test]
fn selected_version_outcome_and_producer_are_truthful_without_authoring() {
    let report = streaming_report();
    let config = selected();
    let value: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(value["schema_version"], "1.4");
    assert_eq!(value["aiperf_version"], "0.0.0-test");
    assert_eq!(
        value["metadata"]["aiperf_native"]["profile_artifact_contract"],
        "agentx-1.0.12"
    );
    assert_eq!(value["metadata"]["aiperf_native"]["is_complete"], true);
    assert!(value.get("is_complete").is_none());
    assert_eq!(
        render_csv(&report, &config).unwrap(),
        render_csv(&report, &cfg(None).genai_perf).unwrap()
    );
}

#[test]
fn selected_projection_preserves_final_authoring_and_explicit_source_lineage() {
    let report = streaming_report();
    let mut config = selected();
    let original = public_input();
    crate::export::selected_summary::validate_input_config(&original, &context()).unwrap();
    config.envelope.input_config = Some(decoded_config(original.clone()));
    config.envelope.profile_summary_context = Some(context());
    config
        .envelope
        .metadata
        .insert("sibling".to_owned(), json!({"ordered": [0, false, null]}));
    let text = render_json(&report, &config).unwrap();
    let value: Value = serde_json::from_str(&text).unwrap();
    let input = &value["input_config"];
    let native = &value["metadata"]["aiperf_native"];
    assert_eq!(input["datasets"][0]["name"], "authored-display");
    assert_eq!(
        input["datasets"][0]["dataset"],
        "semianalysis_cc_traces_weka_062126"
    );
    assert_eq!(
        input["datasets"][0]["cache_bust"],
        original["datasets"][0]["cache_bust"]
    );
    assert_eq!(input["artifacts"]["slice_duration"], 1.5);
    assert_eq!(
        native["input_config_residual"]["/transport"],
        original["transport"]
    );
    assert_eq!(
        native["input_config_residual"]["/artifacts/records_path"],
        "custom-records.jsonl"
    );
    assert_eq!(native["input_config_residual"]["/random_seed"], 17);
    assert_eq!(
        native["input_config_residual"]["/random_seed_replay_scope"],
        "fixture-only"
    );
    assert_eq!(
        native["input_config_residual"]["/datasets/0/synthesis/cache_bust_target"],
        "first_turn_suffix"
    );
    assert_eq!(
        native["input_config_relocations"]["/trajectory_start_min_ratio"],
        json!(["/input_config/phases/0/trajectory_start_min_ratio"])
    );
    assert_eq!(
        value["metadata"]["sibling"],
        json!({"ordered": [0, false, null]})
    );
    assert_eq!(input["endpoint"]["extra"]["a/b~c"], Value::Null);
    assert_eq!(
        config
            .envelope
            .input_config
            .as_ref()
            .map(|config| config.view()),
        Some(&original)
    );
    assert_eq!(reconstruct_authoring(input, native), original);
    assert!(text.find("\"input_config\"").unwrap() < text.find("\"was_cancelled\"").unwrap());
    // Re-render after the coordinator's late public-value update, not a cached
    // pre-run projection or residual.
    config.envelope.input_config.as_mut().unwrap().view_mut()["random_seed_replay_scope"] =
        json!("late-fixture-scope");
    let later: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(
        later["metadata"]["aiperf_native"]["input_config_residual"]["/random_seed_replay_scope"],
        "late-fixture-scope"
    );
}

#[test]
fn selected_context_requires_real_identity_scope_and_no_target_overwrite() {
    let report = streaming_report();
    let mut config = selected();
    config.envelope.input_config = Some(decoded_config(public_input()));
    assert!(render_json(&report, &config).is_err());
    for mode in [
        "catalog",
        "index",
        "role",
        "policy",
        "collision",
        "unknown-shape",
    ] {
        let mut config = config.clone();
        let mut supplied = context();
        match mode {
            "catalog" => {
                supplied
                    .public_datasets
                    .insert(0, "unsupported-fixture-catalog".to_owned());
            }
            "index" => supplied.phase_targets[0].index = 1,
            "role" => supplied.phase_targets[0].role = ProfileSummaryPhaseRole::Warmup,
            "policy" => supplied.phase_targets[0].policies.clear(),
            "collision" => {
                config.envelope.input_config.as_mut().unwrap().view_mut()["phases"][0]["trajectory_start_min_ratio"] =
                    json!(0.5);
            }
            "unknown-shape" => {
                config.envelope.input_config.as_mut().unwrap().view_mut()["unsupported_native_policy"] =
                    json!(true);
            }
            _ => panic!("unexpected test case"),
        }
        config.envelope.profile_summary_context = Some(supplied);
        assert!(render_json(&report, &config).is_err(), "{mode}");
    }
}

#[test]
fn selected_incomplete_and_invalid_channels_preserve_precedence_and_order() {
    let mut report = streaming_report();
    let mut config = selected();
    config.envelope.runtime_submission_invalid_reasons =
        vec!["first".to_owned(), "second".to_owned()];
    let complete: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(complete["metadata"]["aiperf_native"]["is_complete"], true);
    report.summary.was_cancelled = true;
    report.summary.incomplete_reason = Some("fixture-specific-reason".to_owned());
    let cancelled: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(cancelled["was_cancelled"], true);
    assert_eq!(cancelled["metadata"]["aiperf_native"]["is_complete"], false);
    assert_eq!(
        cancelled["metadata"]["aiperf_native"]["incomplete_reason"],
        "fixture-specific-reason"
    );
    assert_eq!(
        cancelled["metadata"]["aiperf_native"]["runtime_submission_invalid_reasons"],
        json!(["first", "second"])
    );
}

#[test]
fn selected_projection_keeps_the_pinned_branch_keys() {
    let mut report = streaming_report();
    report.branch_stats = Some(BranchStats {
        joins_abandoned: 2,
        ..Default::default()
    });
    let mut config = selected();
    let pinned: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(pinned["schema_version"], "1.4");
    assert!(pinned["branch_stats"].get("joins_abandoned").is_none());
    assert_eq!(pinned["branch_stats"]["joins_suppressed"], 0);
    assert_eq!(pinned["metadata"]["aiperf_native"]["joins_abandoned"], 2);
    config.envelope.profile_contract = ProfileArtifactContract::Native;
    let native: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(native["schema_version"], "1.8");
    assert_eq!(native["branch_stats"]["joins_abandoned"], 2);
}

/// The 1.6 `server_metrics_error_summary` is a post-1.4 envelope key: the
/// pinned AgentX projection declares no such root field, so it relocates into
/// `metadata.aiperf_native` beside the other native envelope additions instead
/// of riding a `schema_version: "1.4"` document undeclared.
#[test]
fn selected_projection_relocates_the_server_metrics_error_summary() {
    let mut report = streaming_report();
    let mut config = selected();
    let summary: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert!(summary.get("server_metrics_error_summary").is_none());
    assert!(
        summary["metadata"]["aiperf_native"]
            .get("server_metrics_error_summary")
            .is_none(),
        "an empty collection-failure summary is omitted on both surfaces"
    );

    report.summary.server_metrics_error_summary = vec![ReportError {
        projection_parts: Vec::new(),
        code: None,
        error_type: "ServerMetricsIncompatibleEndpoint".into(),
        message: "http://host/metrics: non-Prometheus content".into(),
        cause: None,
        cause_chain: None,
        count: 1,
    }];
    let selected_value: Value =
        serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(selected_value["schema_version"], "1.4");
    assert!(
        selected_value.get("server_metrics_error_summary").is_none(),
        "the pinned 1.4 root declares no 1.6 envelope key"
    );
    assert_eq!(
        selected_value["metadata"]["aiperf_native"]["server_metrics_error_summary"][0]["error_details"]
            ["type"],
        "ServerMetricsIncompatibleEndpoint"
    );

    config.envelope.profile_contract = ProfileArtifactContract::Native;
    let native_value: Value =
        serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(native_value["schema_version"], "1.8");
    assert_eq!(
        native_value["server_metrics_error_summary"][0]["error_details"]["type"],
        "ServerMetricsIncompatibleEndpoint"
    );
}

/// The 1.7 truncation early-end counters are the same kind of post-1.4 envelope
/// addition as the 1.6 collection-failure summary: the pinned AgentX projection
/// declares neither key, so both relocate into `metadata.aiperf_native` instead
/// of riding a `schema_version: "1.4"` document undeclared.
#[test]
fn selected_projection_relocates_the_truncation_early_end_counters() {
    let mut report = streaming_report();
    let mut config = selected();
    report.summary.conversations_ended_on_truncation = Some(4);
    report.summary.turns_skipped_on_truncation = Some(9);
    let selected_value: Value =
        serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(selected_value["schema_version"], "1.4");
    assert!(
        selected_value
            .get("conversations_ended_on_truncation")
            .is_none(),
        "the pinned 1.4 root declares no 1.7 envelope key"
    );
    assert!(selected_value.get("turns_skipped_on_truncation").is_none());
    assert_eq!(
        selected_value["metadata"]["aiperf_native"]["conversations_ended_on_truncation"],
        4
    );
    assert_eq!(
        selected_value["metadata"]["aiperf_native"]["turns_skipped_on_truncation"],
        9
    );

    config.envelope.profile_contract = ProfileArtifactContract::Native;
    let native_value: Value =
        serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(native_value["schema_version"], "1.8");
    assert_eq!(native_value["conversations_ended_on_truncation"], 4);
    assert_eq!(native_value["turns_skipped_on_truncation"], 9);
}

#[test]
fn selected_custom_presentation_names_remain_metrics_and_integer_kinds_stay_exact() {
    let report = report_with(BTreeMap::from([
        ("accuracy".to_owned(), scalar("requests", 7.0)),
        ("steady_state".to_owned(), scalar("ms", 1.0)),
        (
            "wide_ratio".to_owned(),
            entry(
                "ratio",
                "%",
                ReportStats::Ratio(
                    aiperf_core::model::report::report_output::ReportRatioStats {
                        count: u64::MAX,
                        sum: u64::MAX - 1,
                        avg: fin(0.0),
                        current: fin(0.0),
                    },
                ),
            ),
        ),
    ]));
    let value: Value = serde_json::from_str(&render_json(&report, &selected()).unwrap()).unwrap();
    assert_eq!(value["accuracy"]["unit"], "requests");
    assert_eq!(value["steady_state"]["unit"], "ms");
    assert!(
        value["metadata"]["aiperf_native"]["summary_residual"]
            .as_object()
            .unwrap()
            .is_empty()
    );
    assert_eq!(value["wide_ratio"]["count"].as_u64(), Some(u64::MAX));
    assert_eq!(value["wide_ratio"]["sum"].as_u64(), Some(u64::MAX - 1));
}

#[test]
fn selected_namespace_is_reserved_but_not_a_native_default_restriction() {
    let report = streaming_report();
    let mut config = selected();
    config
        .envelope
        .metadata
        .insert("aiperf_native".to_owned(), json!({"caller": true}));
    assert!(render_json(&report, &config).is_err());
    config.envelope.profile_contract = ProfileArtifactContract::Native;
    assert!(render_json(&report, &config).is_ok());
}

#[test]
fn runtime_only_summary_carriers_are_not_an_authored_selector_surface() {
    for key in ["profile_contract", "profile_summary_context"] {
        let value = Value::Object(serde_json::Map::from_iter([(key.to_owned(), Value::Null)]));
        assert!(serde_json::from_value::<GenaiPerfEnvelope>(value).is_err());
    }
    let envelope: GenaiPerfEnvelope = serde_json::from_value(json!({})).unwrap();
    assert!(envelope.profile_contract.is_native());
    assert!(envelope.profile_summary_context.is_none());
}

#[test]
fn selected_json_disabled_creates_no_provenance_sidecar() {
    let report = streaming_report();
    let mut config = cfg(None);
    config.genai_perf = selected();
    config.genai_perf.json = false;
    let dir = tempfile::tempdir().unwrap();
    GenaiPerfV1Exporter
        .export(&report, dir.path(), &config)
        .unwrap();
    let files: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(
        files,
        vec![std::ffi::OsString::from("profile_export_aiperf.csv")]
    );
}

#[test]
fn selected_artifact_parent_absence_is_reconstructible() {
    let report = streaming_report();
    let mut original = public_input();
    original.as_object_mut().unwrap().remove("artifacts");
    let mut config = selected();
    config.envelope.input_config = Some(decoded_config(original.clone()));
    config.envelope.profile_summary_context = Some(context());
    let output: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    let native = &output["metadata"]["aiperf_native"];
    assert!(
        native["input_config_derived"]
            .get("/input_config/artifacts")
            .is_some()
    );
    assert!(
        native["input_config_derived"]
            .get("/input_config/artifacts/raw")
            .is_none()
    );
    assert_eq!(
        reconstruct_authoring(&output["input_config"], native),
        original
    );
}

#[test]
fn selected_phase_masks_do_not_broadcast_policies_or_guess_execution_indices() {
    let report = streaming_report();
    let mut original = public_input();
    original["phases"].as_array_mut().unwrap().insert(
        0,
        json!({"name": "warmup", "kind": "warmup", "type": "concurrency", "concurrency": 1, "requests": 1}),
    );
    let mut context = context();
    context.phase_targets[0].index = 1;
    context.phase_targets.insert(
        0,
        ProfileSummaryPhaseTarget {
            index: 0,
            role: ProfileSummaryPhaseRole::Warmup,
            resolved_sessions: Some(4),
            policies: BTreeSet::new(),
        },
    );
    let mut config = selected();
    config.envelope.input_config = Some(decoded_config(original.clone()));
    config.envelope.profile_summary_context = Some(context);
    let output: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert!(
        output["input_config"]["phases"][0]
            .get("system_idle_gap_cap_seconds")
            .is_none()
    );
    assert_eq!(
        output["input_config"]["phases"][1]["system_idle_gap_cap_seconds"],
        10.0
    );
    let native = &output["metadata"]["aiperf_native"];
    assert_eq!(
        native["input_config_relocations"]["/system_idle_gap_cap_seconds"],
        json!(["/input_config/phases/1/system_idle_gap_cap_seconds"])
    );
    assert_eq!(
        reconstruct_authoring(&output["input_config"], native),
        original
    );
}

#[test]
fn selected_pooled_histogram_does_not_round_trip_u128_through_json_value() {
    let mut report = streaming_report();
    report.pooled_spec_decode_acceptance_histogram =
        Some(BTreeMap::from([(0, u128::from(u64::MAX) + 1)]));
    let output = render_json(&report, &selected()).unwrap();
    assert!(output.contains("\"0\": 18446744073709551616"));
}

#[test]
fn selected_owned_presentations_are_conserved_and_metric_collisions_fail() {
    let mut report = streaming_report();
    report.accuracy = Some(
        aiperf_core::model::report::accuracy_output::AccuracyAnalysis {
            summary: aiperf_core::model::report::accuracy_output::AccuracySummary {
                overall: aiperf_core::model::report::accuracy_output::AccuracyRollup::default(),
                per_task: BTreeMap::new(),
            },
            accuracy_at_load: None,
            correct_answers_per_kwh: None,
        },
    );
    report.steady_state = Some(
        aiperf_core::model::report::report_output::ReportSteadyState {
            window_start_ns: 0,
            window_end_ns: 1_000_000_000,
            duration_s: 1.0,
            threshold_concurrency: 1,
            peak_concurrency: 1,
            short_window: true,
            warning: Some("synthetic-warning".to_owned()),
            metrics: BTreeMap::new(),
        },
    );
    let native: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    let selected_value: Value =
        serde_json::from_str(&render_json(&report, &selected()).unwrap()).unwrap();
    assert_eq!(
        selected_value["metadata"]["aiperf_native"]["summary_residual"]["/accuracy"],
        native["accuracy"]
    );
    assert_eq!(
        selected_value["metadata"]["aiperf_native"]["summary_residual"]["/steady_state"],
        native["steady_state"]
    );
    assert!(selected_value.get("accuracy").is_none());
    assert!(selected_value.get("steady_state").is_none());
    report
        .metrics
        .insert("accuracy".to_owned(), scalar("requests", 7.0));
    assert!(render_json(&report, &selected()).is_err());
    // The selected guard must not alter the independent Native contract.
    assert!(render_json(&report, &cfg(None).genai_perf).is_ok());
    report.metrics.remove("accuracy");
    report
        .metrics
        .insert("steady_state".to_owned(), scalar("ms", 1.0));
    assert!(render_json(&report, &selected()).is_err());
    assert!(render_json(&report, &cfg(None).genai_perf).is_ok());
}

#[test]
fn selected_metric_names_cannot_replace_shared_envelope_identity() {
    let report = report_with(BTreeMap::from([(
        "aiperf_version".to_owned(),
        scalar("requests", 7.0),
    )]));
    assert!(render_json(&report, &selected()).is_err());
}

#[test]
fn selected_rejects_unproven_nested_model_extras_but_keeps_opaque_content() {
    let mut input = public_input();
    input["artifacts"]["user_files"] = json!([{
        "path": "synthetic.txt", "format": "text",
        "content": {"_opaque": null, "a/b~c": [0, false, null]},
    }]);
    crate::export::selected_summary::validate_input_config(&input, &context()).unwrap();
    input["artifacts"]["user_files"][0]["unproven_nested_fact"] = json!(7);
    assert!(crate::export::selected_summary::validate_input_config(&input, &context()).is_err());
}

#[test]
fn selected_rejects_duplicate_declared_aliases_without_normalizing_user_bags() {
    for alias_value in [false, true] {
        let mut input = public_input();
        input["endpoint"]["use_server_token_count"] = json!(true);
        input["endpoint"]["useServerTokenCount"] = json!(alias_value);
        assert!(
            crate::export::selected_summary::validate_input_config(&input, &context()).is_err()
        );
    }
    let mut input = public_input();
    input["endpoint"]["extra"] = json!({
        "use_server_token_count": true, "useServerTokenCount": false,
        "a/b~c": [0, false, null],
    });
    crate::export::selected_summary::validate_input_config(&input, &context()).unwrap();
    let mut config = selected();
    config.envelope.input_config = Some(decoded_config(input.clone()));
    config.envelope.profile_summary_context = Some(context());
    let output: Value =
        serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
    assert_eq!(
        output["input_config"]["endpoint"]["extra"],
        input["endpoint"]["extra"]
    );
}

fn mixed_phase_input_and_context() -> (Value, ProfileSummaryProjectionContext) {
    let mut input = public_input();
    input["phases"] = json!([
        {"name": "warmup", "type": "concurrency", "concurrency": 1, "requests": 1},
        {"name": "profiling", "type": "concurrency", "concurrency": 1, "requests": 1},
        {"name": "second-profile", "kind": "profiling", "type": "concurrency", "concurrency": 1, "requests": 1},
    ]);
    let mut supplied = context();
    supplied.phase_targets[0].index = 1;
    supplied.phase_targets.insert(
        0,
        ProfileSummaryPhaseTarget {
            index: 0,
            role: ProfileSummaryPhaseRole::Warmup,
            resolved_sessions: Some(4),
            policies: BTreeSet::new(),
        },
    );
    supplied.phase_targets.push(ProfileSummaryPhaseTarget {
        index: 2,
        role: ProfileSummaryPhaseRole::Profiling,
        resolved_sessions: Some(4),
        policies: BTreeSet::new(),
    });
    (input, supplied)
}

#[test]
fn selected_mixed_canonical_phases_derive_only_missing_consumer_facts() {
    let (original, supplied) = mixed_phase_input_and_context();
    crate::export::selected_summary::validate_input_config(&original, &supplied).unwrap();
    let mut config = selected();
    config.envelope.input_config = Some(decoded_config(original.clone()));
    config.envelope.profile_summary_context = Some(supplied);
    let output: Value =
        serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
    let phases = &output["input_config"]["phases"];
    let native = &output["metadata"]["aiperf_native"];
    assert_eq!(phases[0]["kind"], "warmup");
    assert_eq!(phases[0]["exclude_from_results"], true);
    assert_eq!(phases[1]["kind"], "profiling");
    assert!(phases[1].get("exclude_from_results").is_none());
    assert!(phases[2].get("exclude_from_results").is_none());
    for pointer in [
        "/input_config/phases/0/kind",
        "/input_config/phases/0/exclude_from_results",
        "/input_config/phases/1/kind",
    ] {
        assert!(
            native["input_config_derived"].get(pointer).is_some(),
            "{pointer}"
        );
    }
    assert!(
        native["input_config_derived"]
            .get("/input_config/phases/2/kind")
            .is_none()
    );
    assert!(phases[0].get("system_idle_gap_cap_seconds").is_none());
    assert_eq!(phases[1]["system_idle_gap_cap_seconds"], 10.0);
    assert!(phases[2].get("system_idle_gap_cap_seconds").is_none());
    assert_eq!(
        reconstruct_authoring(&output["input_config"], native),
        original
    );
    assert_eq!(
        config
            .envelope
            .input_config
            .as_ref()
            .map(|config| config.view()),
        Some(&original)
    );
}

#[test]
fn selected_explicit_phase_facts_are_preserved_or_rejected_not_overwritten() {
    let (mut original, supplied) = mixed_phase_input_and_context();
    original["phases"][0]["kind"] = json!("warmup");
    original["phases"][0]["exclude_from_results"] = json!(true);
    original["phases"][1]["exclude_from_results"] = json!(false);
    let mut config = selected();
    config.envelope.input_config = Some(decoded_config(original.clone()));
    config.envelope.profile_summary_context = Some(supplied.clone());
    let output: Value =
        serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
    let native = &output["metadata"]["aiperf_native"];
    assert!(
        native["input_config_derived"]
            .get("/input_config/phases/0/kind")
            .is_none()
    );
    assert!(
        native["input_config_derived"]
            .get("/input_config/phases/0/exclude_from_results")
            .is_none()
    );
    assert_eq!(
        reconstruct_authoring(&output["input_config"], native),
        original
    );
    for (index, value) in [(0, false), (1, true)] {
        let mut bad = original.clone();
        bad["phases"][index]["exclude_from_results"] = json!(value);
        assert!(crate::export::selected_summary::validate_input_config(&bad, &supplied).is_err());
        assert_eq!(bad["phases"][index]["exclude_from_results"], value);
    }
    let mut custom_kindless = original.clone();
    custom_kindless["phases"][1]
        .as_object_mut()
        .unwrap()
        .remove("kind");
    custom_kindless["phases"][1]["name"] = json!("unclassified-custom");
    assert!(
        crate::export::selected_summary::validate_input_config(&custom_kindless, &supplied)
            .is_err()
    );
    let mut explicit_null = original;
    explicit_null["phases"][0]["kind"] = Value::Null;
    assert!(
        crate::export::selected_summary::validate_input_config(&explicit_null, &supplied).is_err()
    );
}

#[test]
fn selected_phase_context_requires_exact_all_phase_coverage() {
    let (input, supplied) = mixed_phase_input_and_context();
    for mode in ["missing", "duplicate", "extra", "role", "reserved"] {
        let mut bad = supplied.clone();
        match mode {
            "missing" => {
                bad.phase_targets.pop();
            }
            "duplicate" => {
                bad.phase_targets.push(bad.phase_targets[0].clone());
            }
            "extra" => {
                bad.phase_targets.push(ProfileSummaryPhaseTarget {
                    index: 3,
                    role: ProfileSummaryPhaseRole::Profiling,
                    resolved_sessions: Some(4),
                    policies: BTreeSet::new(),
                });
            }
            "role" => {
                bad.phase_targets[2].role = ProfileSummaryPhaseRole::Warmup;
            }
            "reserved" => {
                bad.phase_targets[0].role = ProfileSummaryPhaseRole::Profiling;
            }
            _ => panic!("unexpected test case"),
        }
        assert!(
            crate::export::selected_summary::validate_input_config(&input, &bad).is_err(),
            "{mode}"
        );
    }
}

#[test]
fn selected_fixed_sketch_policy_residuals_reconstruct_exact_authoring() {
    for metrics in [
        json!({"sketch": true}),
        json!({"sketch": false}),
        json!({"sketch": null}),
        json!({"tdigest_compression": 20}),
        json!({"tdigest_compression": 500}),
        json!({"tdigest_compression": 10000}),
        json!({"tdigest_compression": null}),
        json!({"sketch": true, "tdigest_compression": 750}),
        json!({"sketch": null, "tdigest_compression": null}),
        json!({"sketch": false, "tdigest_compression": 20, "slice_duration_seconds": 1.5}),
    ] {
        let mut original = public_input();
        original["metrics"] = metrics.clone();
        let mut supplied = context();
        supplied.records_jsonl_enabled = false;
        supplied.raw_enabled = false;
        crate::export::selected_summary::validate_input_config(&original, &supplied).unwrap();
        let mut config = selected();
        config.envelope.input_config = Some(decoded_config(original.clone()));
        config.envelope.profile_summary_context = Some(supplied);
        let report = streaming_report();
        let output: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
        let ns = &output["metadata"]["aiperf_native"];
        assert_eq!(output["schema_version"], "1.4");
        assert_eq!(ns["profile_artifact_contract"], "agentx-1.0.12");
        assert_eq!(output["input_config"]["metrics"], json!({}));
        assert_eq!(output["input_config"]["artifacts"]["records"], false);
        assert_eq!(output["input_config"]["artifacts"]["raw"], false);
        for key in ["sketch", "tdigest_compression"] {
            let pointer = format!("/metrics/{key}");
            assert_eq!(ns["input_config_residual"].get(&pointer), metrics.get(key));
            assert!(ns["input_config_relocations"].get(&pointer).is_none());
            assert!(
                ns["input_config_derived"]
                    .get(format!("/input_config{pointer}"))
                    .is_none()
            );
        }
        assert_eq!(reconstruct_authoring(&output["input_config"], ns), original);
        assert_eq!(
            config.envelope.input_config.as_ref().unwrap().view(),
            &original
        );
        config.envelope.profile_contract = ProfileArtifactContract::Native;
        let native: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
        assert_eq!(native["input_config"], original);
        assert_eq!(native["schema_version"], "1.8");
        assert!(native["metadata"].get("aiperf_native").is_none());
    }
}

#[test]
fn selected_sketch_policy_residuals_reject_invalid_types_and_unknown_neighbors() {
    let mut cases = Vec::new();
    for sketch in [json!(0), json!(1), json!("true"), json!([]), json!({})] {
        cases.push(json!({"sketch": sketch}));
    }
    for compression in [
        json!(true),
        json!("500"),
        json!(500.0),
        json!(-20),
        json!(19),
        json!(10001),
        json!(u64::MAX),
        json!([]),
        json!({}),
    ] {
        cases.push(json!({"sketch": true, "tdigest_compression": compression}));
    }
    for key in ["future_policy", "tdigestCompression", "sketch_metrics"] {
        let mut metrics = json!({"sketch": true, "tdigest_compression": 500});
        metrics[key] = json!(true);
        cases.push(metrics);
    }
    for metrics in cases {
        let mut original = public_input();
        original["metrics"] = metrics;
        let before = original.clone();
        assert!(
            crate::export::selected_summary::validate_input_config(&original, &context()).is_err()
        );
        assert_eq!(original, before);
        let mut config = selected();
        config.envelope.input_config = Some(decoded_config(original.clone()));
        config.envelope.profile_summary_context = Some(context());
        let report = streaming_report();
        assert!(render_json(&report, &config).is_err());
        config.envelope.profile_contract = ProfileArtifactContract::Native;
        let native: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
        assert_eq!(native["input_config"], original);
    }
}

#[test]
fn selected_sketch_policy_residuals_preserve_absent_and_empty_metrics_containers() {
    for metrics in [None, Some(json!({}))] {
        let mut original = public_input();
        original.as_object_mut().unwrap().remove("metrics");
        if let Some(metrics) = metrics {
            original["metrics"] = metrics;
        }
        crate::export::selected_summary::validate_input_config(&original, &context()).unwrap();
        let mut config = selected();
        config.envelope.input_config = Some(decoded_config(original.clone()));
        config.envelope.profile_summary_context = Some(context());
        let output: Value =
            serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
        let ns = &output["metadata"]["aiperf_native"];
        assert_eq!(
            output["input_config"].get("metrics"),
            original.get("metrics")
        );
        for key in ["sketch", "tdigest_compression"] {
            assert!(
                ns["input_config_residual"]
                    .get(format!("/metrics/{key}"))
                    .is_none()
            );
        }
        assert_eq!(reconstruct_authoring(&output["input_config"], ns), original);
    }
    for metrics in [
        Value::Null,
        json!([]),
        json!(true),
        json!("sketch"),
        json!(1),
    ] {
        let mut original = public_input();
        original["metrics"] = metrics;
        assert!(
            crate::export::selected_summary::validate_input_config(&original, &context()).is_err()
        );
        let mut config = selected();
        config.envelope.input_config = Some(decoded_config(original));
        config.envelope.profile_summary_context = Some(context());
        assert!(render_json(&streaming_report(), &config).is_err());
    }
}

#[test]
fn selected_fixed_worker_group_residual_keeps_worker_policy_and_exact_placement() {
    for workers in [1, 2] {
        for key in ["worker_groups", "workerGroups"] {
            let mut original = public_input();
            original["runtime"] = json!({"workers": workers});
            original["runtime"][key] = json!(1);
            let mut config = selected();
            config.envelope.input_config = Some(decoded_config(original.clone()));
            config.envelope.profile_summary_context = Some(context());
            let output: Value =
                serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
            let ns = &output["metadata"]["aiperf_native"];
            assert_eq!(output["input_config"]["runtime"]["workers"], workers);
            assert!(output["input_config"]["runtime"].get(key).is_none());
            assert_eq!(ns["input_config_residual"][format!("/runtime/{key}")], 1);
            assert!(
                ns["input_config_relocations"]
                    .get(format!("/runtime/{key}"))
                    .is_none()
            );
            assert!(
                ns["input_config_derived"]
                    .get("/input_config/runtime/workers")
                    .is_none()
            );
            assert_eq!(reconstruct_authoring(&output["input_config"], ns), original);
            assert_eq!(
                config
                    .envelope
                    .input_config
                    .as_ref()
                    .map(|config| config.view()),
                Some(&original)
            );
            config.envelope.profile_contract = ProfileArtifactContract::Native;
            let native: Value =
                serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
            assert_eq!(native["input_config"], original);
            assert_eq!(native["schema_version"], "1.8");
        }
    }
}

#[test]
fn selected_worker_group_residual_does_not_generalize_runtime_pruning() {
    for value in [json!(1), Value::Null] {
        let mut original = public_input();
        original["runtime"] = json!({"worker_groups": value});
        let mut config = selected();
        config.envelope.input_config = Some(decoded_config(original.clone()));
        config.envelope.profile_summary_context = Some(context());
        let output: Value =
            serde_json::from_str(&render_json(&streaming_report(), &config).unwrap()).unwrap();
        assert_eq!(output["input_config"]["runtime"], json!({}));
        assert_eq!(
            reconstruct_authoring(
                &output["input_config"],
                &output["metadata"]["aiperf_native"]
            ),
            original
        );
    }
    let mut original = public_input();
    assert!(original.get("runtime").is_none());
    crate::export::selected_summary::validate_input_config(&original, &context()).unwrap();
    original["runtime"] = Value::Null;
    assert!(crate::export::selected_summary::validate_input_config(&original, &context()).is_err());
    assert!(
        original["runtime"].is_null(),
        "unsupported null model container must not be deleted or replaced"
    );
    for alias_value in [1, 2] {
        let mut input = public_input();
        input["runtime"] = json!({"workers": 2, "worker_groups": 1, "workerGroups": alias_value});
        assert!(
            crate::export::selected_summary::validate_input_config(&input, &context()).is_err()
        );
    }
    let mut input = public_input();
    input["runtime"] = json!({"workers": 2, "worker_groups": 1, "unrelated_future_policy": true});
    assert!(crate::export::selected_summary::validate_input_config(&input, &context()).is_err());
    assert_eq!(input["runtime"]["unrelated_future_policy"], true);
}

#[test]
fn selected_native_export_and_dispatch_residuals_reconstruct_exact_authoring() {
    for dispatch in ["independent", "centralized"] {
        for export in [
            None,
            Some(json!({})),
            Some(json!({"genai_perf": {"json": true, "csv": false}})),
        ] {
            let mut original = public_input();
            original["runtime"] = json!({"workers": 2, "worker_groups": 1, "dispatch": dispatch});
            if let Some(export) = &export {
                original["export"] = export.clone();
            }
            crate::export::selected_summary::validate_input_config(&original, &context()).unwrap();
            let mut config = selected();
            config.envelope.input_config = Some(decoded_config(original.clone()));
            config.envelope.profile_summary_context = Some(context());
            let report = streaming_report();
            let selected_value: Value =
                serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
            let ns = &selected_value["metadata"]["aiperf_native"];
            assert_eq!(ns["input_config_residual"].get("/export"), export.as_ref());
            assert_eq!(ns["input_config_residual"]["/runtime/dispatch"], dispatch);
            assert_eq!(ns["input_config_residual"]["/runtime/worker_groups"], 1);
            assert!(selected_value["input_config"].get("export").is_none());
            assert_eq!(
                selected_value["input_config"]["runtime"],
                json!({"workers": 2})
            );
            assert!(
                selected_value["input_config"]["artifacts"]
                    .get("summary")
                    .is_none()
            );
            assert!(ns["input_config_relocations"].get("/export").is_none());
            assert!(
                ns["input_config_derived"]
                    .get("/input_config/artifacts/summary")
                    .is_none()
            );
            assert_eq!(
                reconstruct_authoring(&selected_value["input_config"], ns),
                original
            );
            assert_eq!(
                config.envelope.input_config.as_ref().unwrap().view(),
                &original
            );
            config.envelope.profile_contract = ProfileArtifactContract::Native;
            let native: Value =
                serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
            assert_eq!(native["input_config"], original);
            assert_eq!(native["schema_version"], "1.8");
            assert!(native["metadata"].get("aiperf_native").is_none());
        }
    }
}

#[test]
fn selected_replay_engine_residual_preserves_exact_native_authoring() {
    for key in ["replay_engine", "replayEngine"] {
        for engine in ["trajectory", "graph"] {
            let mut original = public_input();
            original[key] = json!(engine);
            crate::export::selected_summary::validate_input_config(&original, &context()).unwrap();
            let mut config = selected();
            config.envelope.input_config = Some(decoded_config(original.clone()));
            config.envelope.profile_summary_context = Some(context());
            let report = streaming_report();
            let value: Value =
                serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
            let ns = &value["metadata"]["aiperf_native"];
            assert!(value["input_config"].get(key).is_none());
            assert_eq!(ns["input_config_residual"][format!("/{key}")], engine);
            assert_eq!(reconstruct_authoring(&value["input_config"], ns), original);
            assert_eq!(
                config.envelope.input_config.as_ref().unwrap().view(),
                &original
            );
            config.envelope.profile_contract = ProfileArtifactContract::Native;
            let native: Value =
                serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
            assert_eq!(native["input_config"], original);
            assert!(native["metadata"].get("aiperf_native").is_none());
        }
    }
}

#[test]
fn selected_replay_engine_residual_rejects_invalid_values_aliases_and_neighbors() {
    for key in ["replay_engine", "replayEngine"] {
        for engine in [
            Value::Null,
            json!(false),
            json!(0),
            json!({}),
            json!([]),
            json!("auto"),
            json!("future"),
        ] {
            let mut input = public_input();
            input[key] = engine;
            assert!(
                crate::export::selected_summary::validate_input_config(&input, &context()).is_err()
            );
        }
    }
    let mut input = public_input();
    input["replay_engine"] = json!("trajectory");
    input["replayEngine"] = json!("trajectory");
    assert!(crate::export::selected_summary::validate_input_config(&input, &context()).is_err());
    input.as_object_mut().unwrap().remove("replayEngine");
    input["replay_engines"] = json!("trajectory");
    assert!(crate::export::selected_summary::validate_input_config(&input, &context()).is_err());
}

#[test]
fn selected_native_policy_residuals_do_not_admit_unproven_shapes_or_neighbors() {
    for export in [Value::Null, json!([]), json!(true), json!("json"), json!(1)] {
        let mut original = public_input();
        original["export"] = export;
        assert!(
            crate::export::selected_summary::validate_input_config(&original, &context()).is_err()
        );
        let mut config = selected();
        config.envelope.input_config = Some(decoded_config(original.clone()));
        config.envelope.profile_summary_context = Some(context());
        let report = streaming_report();
        assert!(render_json(&report, &config).is_err());
        config.envelope.profile_contract = ProfileArtifactContract::Native;
        let native: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
        assert_eq!(native["input_config"], original);
    }
    for dispatch in [
        Value::Null,
        json!({}),
        json!([]),
        json!(1),
        json!(true),
        json!("future"),
    ] {
        let mut original = public_input();
        original["runtime"] = json!({"workers": 2, "dispatch": dispatch});
        assert!(
            crate::export::selected_summary::validate_input_config(&original, &context()).is_err()
        );
    }
    for root_key in ["export_policy", "future_policy"] {
        let mut original = public_input();
        original["export"] = json!({"genai_perf": {"json": true}});
        original[root_key] = json!({"json": true});
        assert!(
            crate::export::selected_summary::validate_input_config(&original, &context()).is_err()
        );
    }
    let mut original = public_input();
    original["runtime"] = json!({"workers": 2, "dispatch": "centralized", "future_policy": true});
    assert!(crate::export::selected_summary::validate_input_config(&original, &context()).is_err());
    original["runtime"] = Value::Null;
    assert!(crate::export::selected_summary::validate_input_config(&original, &context()).is_err());
}
