// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native reports carrying the oracle golden scenarios' inputs (same tags,
//! same stat values, same errors, telemetry, server metrics, and accuracy
//! tallies).
//!
//! Console metadata comes from the native metric catalog, exactly as the
//! production plan builds `ConsoleTxtExportConfig.metrics`.

use std::collections::BTreeMap;

use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::metrics::catalog::{CATALOG, MetricFlags};
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
use aiperf_core::model::report::accuracy_output::AccuracyRollup;
use aiperf_core::model::report::accuracy_output::AccuracySummary;
use aiperf_core::model::report::accuracy_output::TaskId;
use aiperf_core::model::report::export_config::ConsoleMetricMeta;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_results::gpu_telemetry::fields::GPU_TELEMETRY_ROW_ORDER;

/// The scenario model (`make_run`).
pub const MODEL: &str = "meta-llama/Llama-3.1-8B-Instruct";

/// `avg, min, max, p99, p90, p50, std`; `None` is an absent stat.
pub type Stats = [Option<f64>; 7];

/// The dumper's `dist(...)`.
pub fn dist(avg: f64, min: f64, max: f64, p99: f64, p90: f64, p50: f64, std: f64) -> Stats {
    [
        Some(avg),
        Some(min),
        Some(max),
        Some(p99),
        Some(p90),
        Some(p50),
        Some(std),
    ]
}

/// An avg-only record (`registered(tag, avg=v)`).
pub fn avg(value: f64) -> Stats {
    [Some(value), None, None, None, None, None, None]
}

/// Every stat absent (`registered(tag, avg=None)`).
pub const NONE: Stats = [None; 7];

/// A fresh report.
pub fn new_report() -> NativeReport {
    NativeReport::new(&AccumulatorSummary::new(), None)
}

/// The production console metadata map built from the metric catalog.
pub fn catalog_meta() -> BTreeMap<String, ConsoleMetricMeta> {
    CATALOG
        .iter()
        .map(|spec| {
            (
                spec.def.id.to_string(),
                ConsoleMetricMeta {
                    header: spec.def.header.to_owned(),
                    group: spec.console_group.as_str().to_owned(),
                    display_order: spec.def.display_order,
                    internal: spec.flags.developer_internal(),
                    experimental: spec.flags.contains(MetricFlags::EXPERIMENTAL),
                    error_only: spec.applies.contains(Capabilities::UNSUCCESSFUL),
                    cache_hint: false,
                    http_trace: spec.applies.contains(Capabilities::HTTP_TRACE),
                },
            )
        })
        .collect()
}

/// A console config titled from the endpoint metadata (`metrics_title`).
pub fn console_cfg(metrics_title: &str) -> ConsoleTxtExportConfig {
    ConsoleTxtExportConfig {
        enabled: true,
        title: format!("NVIDIA AIPerf | {metrics_title}"),
        metrics: catalog_meta(),
        model_names: vec![MODEL.to_string()],
        ..ConsoleTxtExportConfig::default()
    }
}

/// The catalog display unit for a registered tag.
fn catalog_unit(tag: &str) -> String {
    let spec = CATALOG
        .iter()
        .find(|spec| spec.def.id == tag)
        .unwrap_or_else(|| panic!("{tag} is not in the native catalog"));
    spec.display_unit()
        .unwrap_or(spec.unit())
        .as_str()
        .to_string()
}

fn finite(value: Option<f64>) -> Option<ReportValue> {
    value.map(ReportValue::Finite)
}

/// A distribution series with exactly the given stats.
pub fn series(
    stats: Stats,
    labels: Option<BTreeMap<String, String>>,
    endpoint: Option<&str>,
) -> MetricSeries {
    let [avg, min, max, p99, p90, p50, std] = stats;
    let percentiles = [("p99", p99), ("p90", p90), ("p50", p50)]
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_string(), ReportValue::Finite(value?))))
        .collect();
    MetricSeries {
        labels,
        endpoint_url: endpoint.map(str::to_string),
        stats: ReportStats::Distribution(ReportDistributionStats {
            count: Some(1),
            avg: finite(avg),
            min: finite(min),
            max: finite(max),
            std: finite(std),
            sum: None,
            percentiles,
        }),
        timeslices: Vec::new(),
    }
}

fn entry(unit: String, series: Vec<MetricSeries>) -> MetricEntry {
    MetricEntry {
        metric_type: "distribution",
        unit,
        group: "default",
        higher_is_better: false,
        series,
    }
}

/// Insert a registered record (`registered(tag, **stats)`).
pub fn put(report: &mut NativeReport, tag: &str, stats: Stats) {
    report.metrics.insert(
        tag.to_string(),
        entry(catalog_unit(tag), vec![series(stats, None, None)]),
    );
}

/// Insert many registered records.
pub fn put_all(report: &mut NativeReport, records: &[(&str, Stats)]) {
    for (tag, stats) in records {
        put(report, tag, *stats);
    }
}

/// `llm_default_records(streaming)`.
pub fn llm_default_records(streaming: bool) -> Vec<(&'static str, Stats)> {
    let mut records = Vec::new();
    if streaming {
        records.extend([
            (
                "time_to_first_token",
                dist(45.123, 18.04, 312.9, 201.33, 88.5, 40.01, 22.456),
            ),
            (
                "network_adjusted_time_to_first_token",
                dist(44.9, 17.8, 312.6, 201.1, 88.2, 39.8, 22.4),
            ),
            (
                "time_to_second_token",
                dist(12.5, 8.25, 40.75, 33.0, 18.5, 11.0, 4.2),
            ),
            (
                "time_to_first_output_token",
                dist(45.123, 18.04, 312.9, 201.33, 88.5, 40.01, 22.456),
            ),
        ]);
    }
    records.extend([
        (
            "request_latency",
            dist(
                2_345.678, 812.25, 14_021.5, 9_876.54, 4_321.0, 2_100.5, 1_234.567,
            ),
        ),
        (
            "network_adjusted_request_latency",
            dist(2_345.1, 811.9, 14_021.1, 9_876.1, 4_320.6, 2_100.1, 1_234.5),
        ),
        ("network_rtt", avg(0.42)),
    ]);
    if streaming {
        records.extend([
            (
                "inter_token_latency",
                dist(7.891, 5.123, 19.75, 15.5, 10.25, 7.5, 1.987),
            ),
            (
                "output_token_throughput_per_user",
                dist(126.73, 50.63, 195.2, 190.11, 160.4, 133.33, 25.1),
            ),
            (
                "decode_duration",
                dist(2_300.5, 790.0, 13_900.0, 9_800.0, 4_300.0, 2_050.0, 1_200.0),
            ),
        ]);
    }
    records.extend([
        (
            "e2e_output_token_throughput",
            dist(108.5, 18.25, 160.0, 155.0, 140.0, 110.0, 21.0),
        ),
        (
            "output_sequence_length",
            dist(256.0, 12.0, 512.0, 511.0, 400.0, 256.0, 99.123),
        ),
        (
            "input_sequence_length",
            dist(550.0, 550.0, 550.0, 550.0, 550.0, 550.0, 0.0),
        ),
        ("output_token_throughput", avg(123_456.789)),
        ("input_token_throughput", avg(265_221.4)),
        ("request_throughput", avg(3.4119)),
        ("goodput", avg(2.875)),
        ("request_count", avg(1_000.0)),
        ("completed_request_count", avg(1_024.0)),
        ("request_error_rate", avg(2.343_75)),
    ]);
    records
}

/// `usage_records(with_cache)`.
pub fn usage_records(with_cache: bool) -> Vec<(&'static str, Stats)> {
    let mut records = vec![
        (
            "usage_prompt_tokens",
            dist(551.0, 551.0, 551.0, 551.0, 551.0, 551.0, 0.0),
        ),
        (
            "usage_completion_tokens",
            dist(256.0, 12.0, 512.0, 511.0, 400.0, 256.0, 99.123),
        ),
        (
            "usage_total_tokens",
            dist(807.0, 563.0, 1_063.0, 1_062.0, 951.0, 807.0, 99.123),
        ),
        ("total_usage_prompt_tokens", avg(551_000.0)),
        ("total_usage_completion_tokens", avg(256_000.0)),
        ("total_usage_total_tokens", avg(807_000.0)),
    ];
    if with_cache {
        records.extend([
            (
                "usage_prompt_cache_read_tokens",
                dist(384.0, 0.0, 512.0, 512.0, 512.0, 448.0, 120.5),
            ),
            ("total_usage_prompt_cache_read_tokens", avg(384_000.0)),
            ("overall_usage_prompt_cache_read_pct", avg(69.691_47)),
        ]);
    }
    records
}

/// `hidden_records()`: rows every main table filters out.
pub fn hidden_records() -> Vec<(&'static str, Stats)> {
    vec![
        ("benchmark_duration", avg(293.0939)),
        ("error_request_count", avg(24.0)),
        ("min_request_timestamp", avg(1.7e18)),
        (
            "credit_drop_latency",
            dist(0.31, 0.05, 2.5, 1.9, 0.75, 0.25, 0.2),
        ),
        (
            "stream_setup_latency",
            dist(3.1, 1.2, 9.5, 8.8, 5.0, 2.9, 1.1),
        ),
        ("total_osl", avg(256_000.0)),
    ]
}

/// `effective_and_active_records()`, inserted into `report`.
///
/// The sweep-line and active rows reproduce the dumper's arithmetic exactly
/// (`v * k`, Python float semantics). `effective_latency` is NumPy
/// percentiles of `linspace(812.25, 4021.5, 1000) ** 1.01`; its values here are
/// the golden's rendered cells, which round-trip through `:,.2f`.
pub fn put_effective_and_active(report: &mut NativeReport, cfg: &mut ConsoleTxtExportConfig) {
    put(
        report,
        "effective_latency",
        dist(
            2_614.72, 868.53, 4_369.50, 4_334.29, 4_017.46, 2_612.68, 1_012.02,
        ),
    );
    // The oracle registry does not order the sweep-line rows; they keep the
    // dumper's insertion order (effective_latency first). Mirror that order
    // through the latency row's display order.
    if let Some(meta) = cfg.metrics.get_mut("effective_latency") {
        meta.display_order = Some(1);
    }
    const SWEEP_TAGS: [&str; 9] = [
        "effective_concurrency",
        "effective_decode_throughput",
        "effective_prefill_throughput",
        "effective_decode_concurrency",
        "effective_prefill_concurrency",
        "effective_total_throughput",
        "effective_decode_throughput_per_user",
        "effective_prefill_throughput_per_user",
        "tokens_in_flight",
    ];
    let base = [7.84, 1.0, 8.0, 8.0, 8.0, 8.0, 0.61];
    for (i, tag) in SWEEP_TAGS.iter().enumerate() {
        let k = 1.0 + 137.31 * i as f64;
        let (avg_v, mut min_v, max_v, p50, p90, p99, std) = (
            base[0] * k,
            base[1] * k,
            base[2] * k,
            base[5] * k,
            base[4] * k,
            base[3] * k,
            base[6] * k,
        );
        if i == 3 {
            min_v = 0.0;
        }
        put(report, tag, dist(avg_v, min_v, max_v, p99, p90, p50, std));
    }
    for (i, tag) in [
        "active_decode_throughput",
        "active_prefill_throughput",
        "active_decode_throughput_per_user",
        "active_prefill_throughput_per_user",
        "active_total_throughput",
    ]
    .iter()
    .enumerate()
    {
        let k = 1.0 + i as f64 * 911.7;
        put(
            report,
            tag,
            dist(
                101.37 * k,
                0.0,
                391.08 * k,
                377.9 * k,
                170.25 * k,
                99.5 * k,
                41.234 * k,
            ),
        );
    }
}

/// `error_summary_items()`.
pub fn error_summary_items() -> Vec<ReportError> {
    let max_completion = serde_json::json!({
        "object": "error",
        "message": "[{'type': 'extra_forbidden', 'loc': ('body', 'max_completion_tokens'), 'msg': 'Extra inputs are not permitted', 'input': 256}]",
        "type": "BadRequestError",
        "param": null,
        "code": 400
    });
    // Python's `json.dumps` separators (`", "`, `": "`).
    let max_completion = format!(
        "{{\"object\": \"error\", \"message\": {}, \"type\": \"BadRequestError\", \"param\": null, \"code\": 400}}",
        serde_json::to_string(&max_completion["message"]).expect("json string")
    );
    let error = |code: Option<u16>, error_type: &str, message: &str, count: usize| ReportError {
        projection_parts: Vec::new(),
        code,
        error_type: error_type.to_string(),
        message: message.to_string(),
        cause: None,
        cause_chain: None,
        count,
    };
    vec![
        error(Some(400), "BadRequestError", &max_completion, 1_000),
        error(
            Some(429),
            "Too Many Requests",
            "Rate limit exceeded: 120 requests per minute",
            12_345,
        ),
        error(
            None,
            "ClientConnectorError",
            "Cannot connect to host localhost:8000 ssl:default [Connect call failed ('127.0.0.1', 8000)]",
            7,
        ),
        error(Some(503), "", "Service Unavailable", 1),
        error(None, "", "Request timed out after 600.0 seconds", 2),
    ]
}

/// `spec_records`.
pub fn spec_records() -> Vec<(&'static str, Stats)> {
    vec![
        (
            "spec_decode_acceptance_length",
            dist(3.25, 1.0, 6.0, 5.9, 4.8, 3.2, 0.9),
        ),
        ("spec_decode_token_weighted_acceptance_length", avg(3.4)),
        (
            "spec_decode_draft_acceptance_rate",
            dist(56.25, 0.0, 100.0, 100.0, 85.0, 57.0, 18.0),
        ),
        ("spec_decode_overall_draft_acceptance_rate", avg(55.5)),
        (
            "spec_decode_accepted_per_verified",
            dist(2.25, 0.0, 5.0, 5.0, 3.8, 2.2, 0.9),
        ),
        (
            "spec_decode_steps",
            dist(80.0, 2.0, 170.0, 169.0, 120.0, 78.0, 30.0),
        ),
        ("spec_decode_accepted_draft_tokens", avg(180.0)),
    ]
}

/// `power_records`.
pub fn power_records() -> Vec<(&'static str, Stats)> {
    vec![
        ("nvidia_energy_delay_product", avg(12_345.678)),
        ("nvidia_performance_per_watt", avg(0.0123)),
        ("nvidia_output_tps_per_watt", avg(1.5678)),
        ("nvidia_goodput_per_watt", avg(0.0101)),
        ("nvidia_average_gpu_power", avg(612.5)),
        ("nvidia_total_gpu_energy", avg(179_523.25)),
        ("nvidia_total_gpu_power", avg(1_225.0)),
        ("nvidia_energy_per_total_token", avg(222.4)),
        ("nvidia_energy_per_output_token", avg(701.25)),
        ("nvidia_energy_per_request", avg(179.52)),
        ("nvidia_output_tokens_per_joule", avg(1.426)),
        ("nvidia_energy_per_user", avg(22_440.4)),
        ("amd_average_gpu_power", avg(701.0)),
        ("amd_total_gpu_energy", avg(205_000.0)),
        ("amd_output_tokens_per_joule", NONE),
    ]
}

/// `http_records`.
pub fn http_records() -> Vec<(&'static str, Stats)> {
    [
        ("http_req_blocked", 0.12),
        ("http_req_dns_lookup", 0.05),
        ("http_req_connecting", 0.31),
        ("http_req_sending", 0.02),
        ("http_req_waiting", 41.5),
        ("http_req_receiving", 2_301.0),
        ("http_req_connection_reused", 0.98),
        ("http_req_data_sent", 2.25),
        ("http_req_chunks_sent", 1.0),
        ("http_req_data_received", 37.5),
        ("http_req_chunks_received", 257.0),
        ("http_req_connection_overhead", 0.48),
        ("http_req_duration", 2_342.5),
        ("http_req_total", 2_343.0),
    ]
    .into_iter()
    .map(|(tag, v)| (tag, dist(v, v / 2.0, v * 3.0, v * 2.9, v * 2.0, v, v / 4.0)))
    .collect()
}

/// One telemetry source: `(redacted endpoint, reachable, [(gpu, name, platform)])`.
pub type TelemetrySource<'a> = (&'a str, bool, &'a [(i64, &'a str, &'a str)]);

/// `telemetry_data(endpoints)`: per-GPU series in the native report shape
/// plus the controller's reachability status.
pub fn put_telemetry(report: &mut NativeReport, sources: &[TelemetrySource<'_>]) {
    for (endpoint, reachable, gpus) in sources {
        if !reachable {
            continue;
        }
        for (gpu_index, gpu_name, platform) in gpus.iter() {
            for (n, key) in GPU_TELEMETRY_ROW_ORDER.iter().enumerate() {
                if !key.starts_with(platform) {
                    continue;
                }
                let k = 1.0 + n as f64 * 0.37 + *gpu_index as f64 * 0.11;
                let stats = if key.ends_with("energy_consumption") {
                    dist(
                        1.23 * k,
                        0.98 * k,
                        1.5 * k,
                        1.49 * k,
                        1.45 * k,
                        1.22 * k,
                        0.12 * k,
                    )
                } else if key.ends_with("power_violation") {
                    dist(
                        2_500_000.0 * k,
                        0.0,
                        9_000_000.0 * k,
                        8_900_000.0,
                        5_000_000.0,
                        2_000_000.0,
                        1_500_000.0,
                    )
                } else if key.ends_with("xid_errors")
                    || key.ends_with("ecc_uncorrectable")
                    || key.ends_with("throttle_status")
                {
                    dist(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                } else if key.ends_with("decoder_utilization") {
                    NONE
                } else {
                    dist(
                        61.234 * k,
                        12.5 * k,
                        99.0 * k,
                        98.5 * k,
                        91.25 * k,
                        63.0 * k,
                        14.875 * k,
                    )
                };
                let labels = BTreeMap::from([
                    ("gpu".to_string(), gpu_index.to_string()),
                    (
                        "gpu_uuid".to_string(),
                        format!("GPU-{gpu_index:08}-0000-0000-0000-000000000000"),
                    ),
                    ("model_name".to_string(), (*gpu_name).to_string()),
                    ("platform".to_string(), (*platform).to_string()),
                ]);
                report
                    .metrics
                    .entry((*key).to_string())
                    .or_insert_with(|| entry("unit".to_string(), Vec::new()))
                    .series
                    .push(series(stats, Some(labels), Some(endpoint)));
            }
        }
    }
    report.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: true,
        endpoints_configured: sources.iter().map(|(e, _, _)| (*e).to_string()).collect(),
        endpoints_reachable: sources
            .iter()
            .filter(|(_, ok, _)| *ok)
            .map(|(e, _, _)| (*e).to_string())
            .collect(),
        ..ReportGpuTelemetryStatus::default()
    });
}

/// The dumper's `multi_ep`: two NVIDIA GPUs on node-a, node-b unreachable,
/// one AMD GPU on node-c. Ordinary redacted URLs match the oracle displays.
pub const MULTI_EP: [TelemetrySource<'static>; 3] = [
    (
        "http://node-a:9400/metrics",
        true,
        &[
            (0, "NVIDIA H100 80GB HBM3", "nvidia"),
            (1, "NVIDIA H100 80GB HBM3", "nvidia"),
        ],
    ),
    ("http://node-b:9400/metrics", false, &[]),
    (
        "https://node-c.example.com:9401/api/metrics",
        true,
        &[(0, "AMD Instinct MI300X", "amd")],
    ),
];

/// Ordinary sources need no endpoint patches.
pub const MULTI_EP_PATCHES: [(&str, &str); 0] = [];

/// `sglang_server_metrics()`.
pub fn put_sglang_server_metrics(report: &mut NativeReport) {
    let labels = |pairs: &[(&str, &str)]| -> Option<BTreeMap<String, String>> {
        Some(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
        )
    };
    let gauge = |avg: f64, min: f64, max: f64, p50: f64, p90: f64| -> Stats {
        [
            Some(avg),
            Some(min),
            Some(max),
            None,
            Some(p90),
            Some(p50),
            None,
        ]
    };
    let rate = gauge(0.7123, 0.5, 0.9, 0.71, 0.85);
    let length = gauge(3.4567, 2.0, 5.0, 3.5, 4.25);
    let sglang0 = "http://sglang-0:30000/metrics";
    let sglang1 = "http://sglang-1:30000/metrics";
    report.server_metrics.insert(
        "sglang:spec_accept_rate".to_string(),
        entry(
            "ratio".to_string(),
            vec![
                series(
                    rate,
                    labels(&[
                        ("model_name", MODEL),
                        ("tp_rank", "0"),
                        ("pp_rank", "0"),
                        ("engine", "a[b]"),
                    ]),
                    Some(sglang0),
                ),
                series(
                    rate,
                    labels(&[
                        ("model_name", MODEL),
                        ("tp_rank", "1"),
                        ("pp_rank", "0"),
                        ("engine", "a[b]"),
                    ]),
                    Some(sglang0),
                ),
                series(
                    gauge(0.65, 0.4, 0.88, 0.66, 0.8),
                    labels(&[("model_name", MODEL), ("engine", "c")]),
                    Some(sglang1),
                ),
            ],
        ),
    );
    report.server_metrics.insert(
        "sglang:spec_accept_length".to_string(),
        entry(
            "tokens".to_string(),
            vec![
                series(
                    length,
                    labels(&[("model_name", MODEL), ("tp_rank", "0"), ("engine", "a[b]")]),
                    Some(sglang0),
                ),
                series(
                    gauge(12_345.678, 1.0, 99_999.5, 3.0, 4.0),
                    labels(&[("model_name", MODEL), ("engine", "c")]),
                    Some(sglang1),
                ),
            ],
        ),
    );
}

fn rollup(total: usize, passed: usize, unparsed: usize) -> AccuracyRollup {
    AccuracyRollup {
        n: total,
        correct_count: passed,
        unparsed_count: unparsed,
        accuracy: (total > 0).then(|| passed as f64 / total as f64),
        unparsed_rate: (total > 0).then(|| unparsed as f64 / total as f64),
        mean_confidence: None,
        ci: None,
    }
}

/// An accuracy analysis over `(task, total, passed, unparsed)` rows.
pub fn accuracy(tasks: &[(&str, usize, usize, usize)]) -> AccuracyAnalysis {
    let total: usize = tasks.iter().map(|t| t.1).sum();
    let passed: usize = tasks.iter().map(|t| t.2).sum();
    let unparsed: usize = tasks.iter().map(|t| t.3).sum();
    AccuracyAnalysis {
        summary: AccuracySummary {
            overall: rollup(total, passed, unparsed),
            per_task: tasks
                .iter()
                .map(|(name, total, passed, unparsed)| {
                    (TaskId::new(*name), rollup(*total, *passed, *unparsed))
                })
                .collect(),
        },
        accuracy_at_load: None,
        correct_answers_per_kwh: None,
    }
}

/// `accuracy_records(all_unparsed)`'s per-task tallies.
pub fn accuracy_tasks(all_unparsed: bool) -> Vec<(&'static str, usize, usize, usize)> {
    [
        ("abstract_algebra", 100, 47, 3),
        ("high_school_european_history", 165, 128, 0),
        (
            "professional_law_with_a_really_long_task_name_for_wrapping",
            1534,
            801,
            12,
        ),
        ("college_computer_science", 100, 0, 0),
    ]
    .into_iter()
    .map(|(name, total, passed, unparsed)| {
        if all_unparsed {
            (name, total, 0, total)
        } else {
            (name, total, passed, unparsed)
        }
    })
    .collect()
}
