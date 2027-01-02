// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Artifact-level witnesses for records-local exactness: through the actual
//! export_for_run producer and the actual exporter registry renderers, all
//! three enabled JSON artifacts must carry the selected records member's
//! untouched bytes (numeric lexemes, escape spellings, key order, whitespace),
//! while inventory redaction still covers secrets inside records. The exported
//! config remains a redacted DISPLAY projection — no whole-document byte
//! contract is claimed.

use std::collections::BTreeMap;
use std::path::Path;

use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::config::model::run::BenchmarkRun;
use aiperf_core::model::exchange::redact::SecretValues;
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportServerMetricsEndpointInfo;
use aiperf_core::model::report::report_output::ReportServerMetricsMetadata;
use aiperf_core::model::report::report_output::ReportServerMetricsPhaseRange;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportTimeslice;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::run_export::export_for_run;
use aiperf_results::export::genai_perf::GenaiPerfV1Exporter;
use aiperf_results::export::server_metrics::ServerMetricsExporter;
use aiperf_results::export::timeslice::TimesliceExporter;
use aiperf_results::report::model::exporter::Exporter;
use serde_json::json;

const RECORDS_A: &str = r#"[{"hash_ids":[18446744073709551616],"text":"hi"}]"#;
const RECORDS_B: &str = r#"[{"hash_ids":[18446744073709551617],"text":"hi"}]"#;
const PRETTY_RECORDS: &str = r#"[{
  "z": 1e2,
  "hash_ids": [18446744073709551616, 18446744073709551617, -18446744073709551617],
  "\u0061": "literal-A and \u0041 plus \uD83D\uDE00"
}]"#;

const JSON_SUMMARY: &str = "profile_export_aiperf.json";
const JSON_TIMESLICES: &str = "profile_export_aiperf_timeslices.json";
const JSON_SERVER_METRICS: &str = "server_metrics_export.json";
const JSON_ARTIFACTS: [&str; 3] = [JSON_SUMMARY, JSON_TIMESLICES, JSON_SERVER_METRICS];

fn run_with_records(records: &str) -> BenchmarkRun {
    let mut run: BenchmarkRun = serde_json::from_value(json!({
        "benchmark_id": "exact-records-run",
        "artifact_dir": "/tmp/not-created",
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "endpoint": {
                "type": "chat", "urls": ["http://127.0.0.1:8000"], "url_strategy": "round_robin",
                "streaming": true, "per_chunk_usage": false, "polling_interval_seconds": 0.1,
                "proxy_from_env": false,
                "use_legacy_max_tokens": false, "use_server_token_count": false,
                "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference"
            },
            "tokenizer": {"name": "model", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "transport": {"type": "http"},
            "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
            "datasets": [{"type":"file","format":"weka_trace","sampling":"sequential","options":{}}],
            "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                "exclude_from_results": false, "seamless": false, "requests": 1}],
        },
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .expect("typed run");
    let Dataset::File(file) = &mut run.cfg.datasets.as_mut().unwrap()[0] else {
        panic!("file dataset")
    };
    file.records = Some(
        serde_json::value::RawValue::from_string(records.to_owned()).expect("records raw JSON"),
    );
    run
}

fn produced_cfg(run: &BenchmarkRun) -> ExportConfig {
    let mut cfg = export_for_run(run).expect("export config");
    cfg.genai_perf.enabled = true;
    cfg.genai_perf.json = true;
    cfg.timeslice.json = true;
    cfg.server_metrics.json = true;
    cfg
}

fn render_all(dir: &Path, cfg: &ExportConfig) {
    let report = fixture_report();
    GenaiPerfV1Exporter
        .export(&report, dir, cfg)
        .expect("summary export");
    TimesliceExporter
        .export(&report, dir, cfg)
        .expect("timeslice export");
    ServerMetricsExporter
        .export(&report, dir, cfg)
        .expect("server metrics export");
}

/// The records member's exact carried text inside one rendered artifact,
/// captured as RawValue (never compared through a decoded Value).
fn artifact_records_text(artifact: &str) -> String {
    #[derive(serde::Deserialize)]
    struct Doc {
        input_config: Box<serde_json::value::RawValue>,
    }
    #[derive(serde::Deserialize)]
    struct ExportedDataset {
        records: Option<Box<serde_json::value::RawValue>>,
    }
    #[derive(serde::Deserialize)]
    struct ExportedCfg {
        datasets: Vec<ExportedDataset>,
    }
    let doc: Doc = serde_json::from_str(artifact).expect("artifact parses");
    let cfg: ExportedCfg = serde_json::from_str(doc.input_config.get()).expect("config parses");
    cfg.datasets[0]
        .records
        .as_ref()
        .expect("records retained")
        .get()
        .to_owned()
}

fn finite(value: f64) -> ReportValue {
    ReportValue::Finite(value)
}

fn dist_stats() -> ReportStats {
    ReportStats::Distribution(ReportDistributionStats {
        count: Some(4),
        avg: Some(finite(2.0)),
        min: Some(finite(1.0)),
        max: Some(finite(3.0)),
        std: Some(finite(1.0)),
        sum: Some(finite(8.0)),
        percentiles: BTreeMap::from([("p50".to_owned(), finite(2.0))]),
    })
}

fn metric_entry(with_slices: bool) -> MetricEntry {
    MetricEntry {
        metric_type: "distribution",
        unit: "ms".to_owned(),
        group: "default",
        higher_is_better: false,
        series: vec![MetricSeries {
            labels: None,
            endpoint_url: Some("localhost:8081".to_owned()),
            stats: dist_stats(),
            timeslices: if with_slices {
                vec![ReportTimeslice {
                    start_ns: 1_000_000_000,
                    end_ns: 2_000_000_000,
                    complete: true,
                    stats: dist_stats(),
                }]
            } else {
                Vec::new()
            },
        }],
    }
}

/// Minimal report: one timesliced profiling metric and one server-metric
/// family so all three JSON sinks actually render.
fn fixture_report() -> NativeReport {
    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    report.metrics = BTreeMap::from([("request_latency".to_owned(), metric_entry(true))]);
    report.summary.server_metrics = Some(ReportServerMetricsMetadata {
        endpoints_configured: vec!["localhost:8081".to_owned()],
        endpoints_successful: vec!["localhost:8081".to_owned()],
        descriptions: BTreeMap::from([(
            "num_requests_running".to_owned(),
            "Number of running requests.".to_owned(),
        )]),
        metric_types: BTreeMap::from([("num_requests_running".to_owned(), "gauge".to_owned())]),
        endpoint_info: BTreeMap::from([(
            "localhost:8081".to_owned(),
            ReportServerMetricsEndpointInfo {
                total_fetches: 2,
                first_fetch_ns: 1_000_000_000,
                last_fetch_ns: 2_000_000_000,
                avg_fetch_latency_ms: 1.0,
                unique_updates: 2,
                first_update_ns: 1_000_000_000,
                last_update_ns: 2_000_000_000,
                duration_seconds: 1.0,
                avg_update_interval_ms: 500.0,
                median_update_interval_ms: None,
            },
        )]),
        profiling: Some(ReportServerMetricsPhaseRange {
            start_ns: 1_000_000_000,
            end_ns: 2_000_000_000,
        }),
        warmup: None,
    });
    report.server_metrics =
        BTreeMap::from([("num_requests_running".to_owned(), metric_entry(false))]);
    report
}

/// All three enabled JSON artifacts retain the authored records bytes through
/// the actual producer and renderers.
#[test]
fn exported_json_artifacts_retain_exact_records_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = produced_cfg(&run_with_records(PRETTY_RECORDS));
    render_all(dir.path(), &cfg);
    // Aggregate every artifact's observation before asserting, so one early
    // mismatch cannot hide the rest.
    let mut failures = Vec::new();
    for file in JSON_ARTIFACTS {
        let text = std::fs::read_to_string(dir.path().join(file)).expect("artifact written");
        let actual = artifact_records_text(&text);
        if actual != PRETTY_RECORDS {
            failures.push(format!(
                "{file}: carried {actual:?}, authored {PRETTY_RECORDS:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "artifact records exactness failures:\n{}",
        failures.join("\n")
    );
}

/// Adjacent wide record ids stay distinct in every exported artifact, so a
/// carrier that round-trips them through f64 text would collapse them and fail.
#[test]
fn exported_json_artifacts_distinguish_adjacent_wide_record_ids() {
    let dir_a = tempfile::tempdir().unwrap();
    render_all(dir_a.path(), &produced_cfg(&run_with_records(RECORDS_A)));
    let dir_b = tempfile::tempdir().unwrap();
    render_all(dir_b.path(), &produced_cfg(&run_with_records(RECORDS_B)));
    // Aggregate every artifact x arm observation before asserting.
    let mut failures = Vec::new();
    for file in JSON_ARTIFACTS {
        let text_a = std::fs::read_to_string(dir_a.path().join(file)).expect("artifact written");
        let text_b = std::fs::read_to_string(dir_b.path().join(file)).expect("artifact written");
        let actual_a = artifact_records_text(&text_a);
        let actual_b = artifact_records_text(&text_b);
        if actual_a != RECORDS_A {
            failures.push(format!(
                "{file} arm A: carried {actual_a:?}, authored {RECORDS_A:?}"
            ));
        }
        if actual_b != RECORDS_B {
            failures.push(format!(
                "{file} arm B: carried {actual_b:?}, authored {RECORDS_B:?}"
            ));
        }
        if actual_a == actual_b {
            failures.push(format!("{file}: arms A and B indistinguishable"));
        }
    }
    assert!(
        failures.is_empty(),
        "artifact wide-id distinction failures:\n{}",
        failures.join("\n")
    );
}

/// Inventory redaction still covers secrets inside records — as a value under
/// an escape-spelled benign key, as a key, and in a shadowed duplicate
/// occurrence — in every rendered artifact.
#[test]
fn exported_json_artifacts_keep_inventory_redaction_over_records() {
    let records = r#"[{"note":"prefix record-s\u0065cret-4q suffix"},{"record-secret-4q":"v"},{"a":"shadow-canary-7e","a":"benign"}]"#;
    let mut cfg = produced_cfg(&run_with_records(records));
    cfg.redact_secret_values(&SecretValues::new([
        "record-secret-4q".to_owned(),
        "shadow-canary-7e".to_owned(),
    ]));
    let dir = tempfile::tempdir().unwrap();
    render_all(dir.path(), &cfg);
    for file in JSON_ARTIFACTS {
        let text = std::fs::read_to_string(dir.path().join(file)).expect("artifact written");
        assert!(
            !text.contains("record-secret-4q"),
            "{file} leaked decoded secret"
        );
        assert!(
            !text.contains(r"record-s\u0065cret-4q"),
            "{file} leaked escape-spelled secret"
        );
        assert!(
            !text.contains("shadow-canary-7e"),
            "{file} leaked shadowed secret"
        );
        assert!(text.contains(r#""records""#), "{file} dropped records");
    }
}

#[test]
fn exported_json_sinks_refuse_divergent_records_without_lossy_fallback_files() {
    let mut cfg = produced_cfg(&run_with_records(RECORDS_B));
    cfg.genai_perf
        .envelope
        .input_config
        .as_mut()
        .unwrap()
        .view_mut()["datasets"][0]["records"] = serde_json::Value::Null;
    cfg.timeslice.input_config.view_mut()["datasets"][0]["records"] = serde_json::Value::Null;
    cfg.server_metrics.input_config.view_mut()["datasets"][0]["records"] = serde_json::Value::Null;
    let dir = tempfile::tempdir().unwrap();
    let report = fixture_report();
    assert!(
        GenaiPerfV1Exporter
            .export(&report, dir.path(), &cfg)
            .is_err()
    );
    assert!(TimesliceExporter.export(&report, dir.path(), &cfg).is_err());
    assert!(
        ServerMetricsExporter
            .export(&report, dir.path(), &cfg)
            .is_err()
    );
    for file in JSON_ARTIFACTS {
        assert!(!dir.path().join(file).exists(), "{file}");
    }
}

#[test]
fn exported_partial_records_are_exact_after_compaction_and_replay_metadata() {
    let mut run = run_with_records(RECORDS_A);
    let mut second = run.cfg.datasets.as_ref().unwrap()[0].clone();
    let Dataset::File(file) = &mut second else {
        panic!("file dataset")
    };
    file.records = Some(
        serde_json::value::RawValue::from_string(
            r#"[0,{"id":18446744073709551617,"drop":"unselected-canary"}]"#.to_owned(),
        )
        .unwrap(),
    );
    run.cfg.datasets.as_mut().unwrap().push(second);
    run.cfg.input_config_fields = Some(std::collections::BTreeSet::from([
        "datasets.1.records.1.id".to_owned(),
    ]));
    let mut cfg = produced_cfg(&run);
    cfg.genai_perf
        .envelope
        .input_config
        .as_mut()
        .unwrap()
        .view_mut()["random_seed_replay_scope"] = json!("worker-count-dependent");
    cfg.timeslice.input_config.view_mut()["random_seed_replay_scope"] =
        json!("worker-count-dependent");
    cfg.server_metrics.input_config.view_mut()["random_seed_replay_scope"] =
        json!("worker-count-dependent");
    cfg.redact_secret_values(&SecretValues::new(["unrelated-inventory".to_owned()]));
    let dir = tempfile::tempdir().unwrap();
    render_all(dir.path(), &cfg);
    for file in JSON_ARTIFACTS {
        let text = std::fs::read_to_string(dir.path().join(file)).unwrap();
        assert_eq!(
            artifact_records_text(&text),
            r#"[{"id":18446744073709551617}]"#,
            "{file}"
        );
        let decoded: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            decoded["input_config"]["random_seed_replay_scope"],
            "worker-count-dependent"
        );
        assert_eq!(
            decoded["input_config"]["datasets"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert!(!text.contains("unselected-canary"));
    }
    let wrapped = format!(r#"{{"input_config":{}}}"#, cfg.wandb.config_json.unwrap());
    assert_eq!(
        artifact_records_text(&wrapped),
        r#"[{"id":18446744073709551617}]"#
    );
}

#[test]
fn exported_partial_subtree_preserves_shadowed_inventory_redaction_in_every_sink() {
    let kept = r#"{ "note":"partial-\u0070rivate-canary","note":"safe","partial-private-canary":"x","id":18446744073709551617,"n":1e2 }"#;
    let mut run = run_with_records(&format!(
        r#"[0,{{"keep":{kept},"drop":"omitted-without-inventory"}}]"#
    ));
    run.cfg.input_config_fields = Some(std::collections::BTreeSet::from([
        "datasets.0.records.1.keep".to_owned(),
    ]));
    let mut cfg = produced_cfg(&run);
    cfg.redact_secret_values(&SecretValues::new(["partial-private-canary".to_owned()]));
    let expected = format!(r#"[{{"keep":{kept}}}]"#)
        .replace(
            r"partial-\u0070rivate-canary",
            aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE,
        )
        .replace(
            "partial-private-canary",
            aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE,
        );
    let dir = tempfile::tempdir().unwrap();
    render_all(dir.path(), &cfg);
    for file in JSON_ARTIFACTS {
        let text = std::fs::read_to_string(dir.path().join(file)).unwrap();
        assert_eq!(artifact_records_text(&text), expected, "{file}");
        assert!(!text.contains("omitted-without-inventory"));
    }
    let wrapped = format!(r#"{{"input_config":{}}}"#, cfg.wandb.config_json.unwrap());
    assert_eq!(artifact_records_text(&wrapped), expected);
}
