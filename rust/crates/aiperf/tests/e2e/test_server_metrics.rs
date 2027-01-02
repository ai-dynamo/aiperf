// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::field_reassign_with_default)]

use crate::common;
use common::*;

use arrow::array::{Array, Float64Array, Int64Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

struct PhaseCounterServer {
    url: String,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<std::thread::JoinHandle<()>>,
}

impl PhaseCounterServer {
    fn start() -> Self {
        Self::start_with_delayed_scrape(u64::MAX, std::time::Duration::ZERO)
    }

    fn start_with_delayed_scrape(delayed_call: u64, delay: std::time::Duration) -> Self {
        Self::start_with_policy(delayed_call, delay, None)
    }

    fn idle_after_warmup(empty: bool) -> Self {
        // With a long collection interval the warmup GETs are activation,
        // START, immediate cadence, END and final. Every profiling GET is idle.
        Self::start_with_policy(u64::MAX, std::time::Duration::ZERO, Some((5, empty)))
    }

    fn start_with_policy(
        delayed_call: u64,
        delay: std::time::Duration,
        idle_after: Option<(u64, bool)>,
    ) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}/metrics", listener.local_addr().unwrap());
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let (ready, started) = std::sync::mpsc::channel();
        let task = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let counter = Arc::new(AtomicU64::new(0));
                let app = axum::Router::new().route(
                    "/metrics",
                    axum::routing::get(move || {
                        let value = counter.fetch_add(1, Ordering::SeqCst) + 1;
                        async move {
                            if value == delayed_call {
                                tokio::time::sleep(delay).await;
                            }
                            if let Some((last_warmup, empty)) = idle_after
                                && value > last_warmup
                            {
                                return (if empty { axum::http::StatusCode::OK } else { axum::http::StatusCode::SERVICE_UNAVAILABLE }, String::new());
                            }
                            (axum::http::StatusCode::OK, format!(
                                "# TYPE server_phase_probe_total counter\nserver_phase_probe_total {value}\n\
                                 # TYPE server_phase_probe_seconds histogram\n\
                                 server_phase_probe_seconds_bucket{{le=\"1.0\"}} {value}\n\
                                 server_phase_probe_seconds_bucket{{le=\"+Inf\"}} {value}\n\
                                 server_phase_probe_seconds_sum {value}\n\
                                 server_phase_probe_seconds_count {value}\n"
                            ))
                        }
                    }),
                ).route("/v1/chat/completions", axum::routing::post(|| async {
                    // Use this same origin for inference so automatic endpoint
                    // scraping deduplicates with the explicit metrics URL. A
                    // separate harness mock would add an unintended healthy
                    // metrics source and make the all-idle control vacuous.
                    axum::Json(serde_json::json!({
                        "id": "chatcmpl-endpoint-info", "object": "chat.completion",
                        "created": 0, "model": "mock-model",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}
                    }))
                }));
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                ready.send(()).unwrap();
                axum::serve(listener, app)
                    .with_graceful_shutdown(async { let _ = stopped.await; })
                    .await
                    .unwrap();
            });
        });
        started.recv().unwrap();
        Self {
            url,
            stop: Some(stop),
            task: Some(task),
        }
    }
}

impl Drop for PhaseCounterServer {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(task) = self.task.take() {
            task.join().unwrap();
        }
    }
}

fn server_metrics_json(r: &RunResult) -> Value {
    r.artifacts.server_metrics_json()
}

fn assert_server_metrics_files_announced(r: &RunResult) {
    // Console layout may wrap long absolute paths; retain the actual filename
    // assertion independently of whitespace introduced by that rendering.
    let output = r.output();
    let compact = output
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect::<String>();
    for file in ["server_metrics_export.json", "server_metrics_export.csv"] {
        assert!(
            compact.contains(file),
            "missing {file} announcement: {output}"
        );
    }
}

fn assert_server_metrics_valid(r: &RunResult) {
    let j = server_metrics_json(r);
    assert!(!j.is_null(), "server metrics JSON export should exist");
    let successful = j["summary"]["endpoints_successful"].as_array();
    assert!(
        successful.is_some_and(|a| !a.is_empty()),
        "should have at least one successful endpoint"
    );
    assert!(
        j["metrics"].as_object().is_some_and(|m| !m.is_empty()),
        "should have at least one metric"
    );
}

fn has_server_metric(r: &RunResult, name: &str) -> bool {
    server_metrics_json(r)["metrics"].get(name).is_some()
}

fn get_server_metric(r: &RunResult, name: &str) -> Value {
    server_metrics_json(r)["metrics"]
        .get(name)
        .cloned()
        .unwrap_or(Value::Null)
}

fn endpoints_successful(r: &RunResult) -> Vec<String> {
    server_metrics_json(r)["summary"]["endpoints_successful"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn has_file(r: &RunResult, glob: &str) -> bool {
    r.artifacts.find_file(glob).is_some()
}

#[tokio::test]
async fn test_server_metrics_all_idle_exports_oracle_histogram_json_and_csv() {
    for empty in [false, true] {
        let metrics = PhaseCounterServer::idle_after_warmup(empty);
        let h = AIPerfHarness::new().await;
        let r = h.run_env_in(
            &format!(
                "--model mock-model --tokenizer builtin --url {} --endpoint-type chat \
             --warmup-request-count 3 --request-count 3 --concurrency 1 --workers-max 1 \
             --isl 8 --osl 1 --no-gpu-telemetry --server-metrics {} \
             --server-metrics-formats json csv jsonl",
                metrics.url.trim_end_matches("/metrics"),
                metrics.url
            ),
            if empty { "idle_empty" } else { "idle_failed" },
            &[
                ("AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD", "0.01"),
                ("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "300"),
            ],
        );
        assert!(r.success(), "empty={empty}, profile failed: {}", r.stderr);
        assert_server_metrics_files_announced(&r);
        assert_eq!(r.artifacts.request_count(), 3.0);
        let records = r.artifacts.server_metrics_jsonl();
        let warmup = records
            .iter()
            .filter(|row| row["endpoint_url"] == metrics.url && row["benchmark_phase"] == "warmup")
            .collect::<Vec<_>>();
        assert_eq!(
            warmup.len(),
            5,
            "all five warmup scrapes must succeed: {records:?}"
        );
        assert!(
            records.iter().all(|row| row["benchmark_phase"] == "warmup"),
            "failed/empty profiling fetches must not be admitted: {records:?}"
        );
        let summary = server_metrics_json(&r);
        assert_eq!(
            endpoints_successful(&r).as_slice(),
            std::slice::from_ref(&metrics.url)
        );
        assert_eq!(
            summary["summary"]["endpoint_info"]
                .as_object()
                .unwrap()
                .keys()
                .collect::<Vec<_>>(),
            [&metrics.url]
        );
        assert_eq!(
            summary["summary"]["endpoint_info"][&metrics.url]["total_fetches"],
            5
        );
        assert_eq!(summary["metrics"].as_object().unwrap().len(), 1);
        let histogram = &summary["metrics"]["server_phase_probe_seconds"]["series"][0];
        assert_eq!(histogram["stats"], serde_json::json!({"count": 0}));
        assert_eq!(
            histogram["buckets"],
            serde_json::json!({"1.0": 0, "+Inf": 0})
        );
        assert_eq!(histogram["endpoint_url"], metrics.url);
        let csv = std::fs::read_to_string(
            r.artifacts
                .find_file("**/*server_metrics_export.csv")
                .expect("fallback CSV must be written"),
        )
        .unwrap();
        let row = csv
            .lines()
            .find(|line| line.contains(",histogram,server_phase_probe_seconds,"))
            .expect("empty histogram row, not header-only CSV");
        assert_eq!(row.split(',').nth(4), Some("0"));
        assert!(!csv.contains(",counter,server_phase_probe,"));
    }
}

#[tokio::test]
async fn test_server_metrics_mixed_idle_endpoint_does_not_augment_profiling_json_or_csv() {
    for empty in [false, true] {
        let idle = PhaseCounterServer::idle_after_warmup(empty);
        let healthy = PhaseCounterServer::start();
        let h = AIPerfHarness::new().await;
        let r = h.run_env_in(
            &format!(
                "--model mock-model --tokenizer builtin --url {} --endpoint-type chat \
             --warmup-request-count 3 --request-count 3 --concurrency 1 --workers-max 1 \
             --isl 8 --osl 1 --no-gpu-telemetry --server-metrics {} {} \
             --server-metrics-formats json csv jsonl",
                idle.url.trim_end_matches("/metrics"),
                idle.url,
                healthy.url
            ),
            if empty { "mixed_empty" } else { "mixed_failed" },
            &[
                ("AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD", "0.01"),
                ("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "300"),
            ],
        );
        assert!(r.success(), "empty={empty}, profile failed: {}", r.stderr);
        assert_server_metrics_files_announced(&r);
        assert_eq!(r.artifacts.request_count(), 3.0);
        let records = r.artifacts.server_metrics_jsonl();
        assert_eq!(
            records
                .iter()
                .filter(|row| row["endpoint_url"] == idle.url && row["benchmark_phase"] == "warmup")
                .count(),
            5
        );
        assert!(!records.iter().any(|row| row["endpoint_url"] == idle.url && row["benchmark_phase"] == "profiling"));
        assert!(
            records
                .iter()
                .any(|row| row["endpoint_url"] == healthy.url
                    && row["benchmark_phase"] == "profiling")
        );
        let summary = server_metrics_json(&r);
        assert_eq!(
            summary["summary"]["endpoint_info"]
                .as_object()
                .unwrap()
                .keys()
                .collect::<Vec<_>>(),
            [&healthy.url]
        );
        let successful = endpoints_successful(&r);
        assert_eq!(successful.len(), 2);
        assert!(successful.contains(&idle.url) && successful.contains(&healthy.url));
        for metric in summary["metrics"].as_object().unwrap().values() {
            assert!(
                metric["series"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|series| series["endpoint_url"] == healthy.url)
            );
        }
        assert!(
            summary["warmup_metrics"]
                .as_object()
                .unwrap()
                .values()
                .any(|metric| metric["series"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|series| series["endpoint_url"] == idle.url))
        );
        let csv = std::fs::read_to_string(
            r.artifacts
                .find_file("**/*server_metrics_export.csv")
                .expect("profiling CSV"),
        )
        .unwrap();
        assert!(csv.contains(",histogram,server_phase_probe_seconds,"));
        let healthy_display = healthy
            .url
            .trim_start_matches("http://")
            .trim_end_matches("/metrics");
        let idle_display = idle
            .url
            .trim_start_matches("http://")
            .trim_end_matches("/metrics");
        assert!(csv.contains(healthy_display));
        assert!(!csv.contains(idle_display));
    }
}

#[tokio::test]
async fn localhost_ipv4_listener_serves_inference_and_derived_metrics() {
    let h = AIPerfHarness::new().await;
    // The harness binds only IPv4. Ordered IPv6-first fallback is additionally
    // pinned by injected resolver tests independent of the host's DNS order.
    let url = format!("http://localhost:{}", h.mock.port);
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {url} --endpoint-type chat \
         --request-count 3 --concurrency 1 --workers-max 1 --isl 8 --osl 1 \
         --server-metrics-formats json jsonl --no-gpu-telemetry --export-level raw --ui none"
    ));
    assert!(
        result.success(),
        "localhost inference failed: {}",
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 3);
    assert!(
        records
            .iter()
            .all(|record| extract_timing(record).status == Some(200))
    );
    assert_server_metrics_valid(&result);
    assert!(endpoints_successful(&result).contains(&format!("{url}/metrics")));
    let rows = result.artifacts.server_metrics_jsonl();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .all(|row| row["endpoint_url"] == format!("{url}/metrics"))
    );
}

#[tokio::test]
async fn test_server_metrics_phase_counter_uses_python_predecessor_reference() {
    let metrics = PhaseCounterServer::start();
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {} \
         --endpoint-type chat --streaming --warmup-request-count 3 \
         --request-count 3 --concurrency 1 --workers-max 1 \
         --server-metrics-formats json csv jsonl parquet --server-metrics {}",
        h.mock.url, metrics.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);

    let records = r.artifacts.server_metrics_jsonl();
    let samples = |phase: &str| {
        records
            .iter()
            .filter(|row| row["endpoint_url"] == metrics.url && row["benchmark_phase"] == phase)
            .map(|row| {
                let value = row["metrics"]["server_phase_probe"][0]["value"]
                    .as_f64()
                    .expect("raw counter value");
                assert_eq!(
                    row["metrics"]["server_phase_probe_seconds"][0]["count"].as_f64(),
                    Some(value),
                    "raw histogram and counter must advance together"
                );
                value
            })
            .collect::<Vec<_>>()
    };
    let warmup = samples("warmup");
    let profiling = samples("profiling");
    assert!(
        warmup.len() >= 2 && profiling.len() >= 2,
        "phase samples: warmup={warmup:?}, profiling={profiling:?}"
    );
    let previous = *warmup.last().unwrap();
    let start = profiling[0];
    let end = *profiling.last().unwrap();
    assert_eq!(
        start - previous,
        1.0,
        "each scrape advances the counter once"
    );
    let summary = server_metrics_json(&r);
    let total = summary["metrics"]["server_phase_probe"]["series"][0]["stats"]["total"]
        .as_f64()
        .expect("profiling counter total");
    assert_eq!(
        total,
        end - previous,
        "profiling must use the last pre-phase sample: warmup={warmup:?}, profiling={profiling:?}"
    );
    assert_ne!(
        total,
        end - start,
        "the start snapshot is not the reference"
    );
    let csv_path = r
        .artifacts
        .find_file("**/*server_metrics_export.csv")
        .expect("server metrics CSV");
    let csv = std::fs::read_to_string(csv_path).expect("read server metrics CSV");
    let counter_row = csv
        .lines()
        .find(|line| line.contains(",counter,server_phase_probe,"))
        .expect("counter row in CSV");
    let csv_total: f64 = counter_row
        .split(',')
        .nth(4)
        .expect("counter total column")
        .parse()
        .expect("numeric counter total");
    assert_eq!(
        csv_total, total,
        "CSV and JSON must use the same predecessor reference"
    );
    let histogram = &summary["metrics"]["server_phase_probe_seconds"]["series"][0];
    let hist_count = histogram["stats"]["count"]
        .as_f64()
        .expect("histogram count");
    let hist_sum = histogram["stats"]["sum"].as_f64().expect("histogram sum");
    let hist_bucket = histogram["buckets"]["+Inf"]
        .as_u64()
        .expect("histogram +Inf bucket");
    assert_eq!(hist_count, end - previous);
    assert_eq!(hist_sum, end - previous);
    assert_eq!(hist_bucket as f64, end - previous);
    let hist_csv_row = csv
        .lines()
        .find(|line| line.contains(",histogram,server_phase_probe_seconds,"))
        .expect("histogram row in CSV");
    let hist_csv_fields = hist_csv_row.split(',').collect::<Vec<_>>();
    assert_eq!(hist_csv_fields[4].parse::<f64>().unwrap(), hist_count);
    assert_eq!(hist_csv_fields[6].parse::<f64>().unwrap(), hist_sum);

    let parquet_path = r
        .artifacts
        .find_file("**/*server_metrics_export.parquet")
        .expect("server metrics Parquet");
    let parquet = std::fs::File::open(parquet_path).expect("open server metrics Parquet");
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(parquet)
        .expect("Parquet reader")
        .build()
        .expect("Parquet batches");
    let mut final_counter = None::<(i64, f64)>;
    let mut final_histogram = None::<(i64, f64, f64, f64)>;
    for batch in &mut reader {
        let batch = batch.expect("read Parquet batch");
        let names = batch
            .column_by_name("metric_name")
            .expect("metric_name")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("string metric_name");
        let times = batch
            .column_by_name("timestamp_ns")
            .expect("timestamp_ns")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("integer timestamp_ns");
        let values = batch
            .column_by_name("value")
            .expect("value")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("float value");
        let sums = batch
            .column_by_name("sum")
            .expect("sum")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("float sum");
        let counts = batch
            .column_by_name("count")
            .expect("count")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("float count");
        let bucket_names = batch
            .column_by_name("bucket_le")
            .expect("bucket_le")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("string bucket_le");
        let bucket_counts = batch
            .column_by_name("bucket_count")
            .expect("bucket_count")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("float bucket_count");
        for i in 0..batch.num_rows() {
            let time = times.value(i);
            if names.value(i) == "server_phase_probe"
                && !values.is_null(i)
                && final_counter.is_none_or(|(previous_time, _)| time > previous_time)
            {
                final_counter = Some((time, values.value(i)));
            }
            if names.value(i) == "server_phase_probe_seconds"
                && !bucket_names.is_null(i)
                && bucket_names.value(i) == "+Inf"
                && final_histogram.is_none_or(|(previous_time, ..)| time > previous_time)
            {
                final_histogram =
                    Some((time, sums.value(i), counts.value(i), bucket_counts.value(i)));
            }
        }
    }
    assert_eq!(final_counter.expect("final Parquet counter").1, total);
    let (_, parquet_sum, parquet_count, parquet_bucket) =
        final_histogram.expect("final Parquet histogram +Inf");
    assert_eq!(parquet_sum, hist_sum);
    assert_eq!(parquet_count, hist_count);
    assert_eq!(parquet_bucket, hist_bucket as f64);
    let warmup_total =
        summary["warmup_metrics"]["server_phase_probe"]["series"][0]["stats"]["total"]
            .as_f64()
            .expect("warmup counter total");
    assert_eq!(warmup_total, previous - warmup[0]);
}

#[tokio::test]
async fn test_server_metrics_centralized_phases_take_their_own_boundary_scrapes() {
    // Delay only warmup-complete (the fifth GET: activation, START, immediate
    // cadence, END, final). A long collection interval excludes later cadence.
    // The real CLI/mock journey proves delayed warmup attribution and ordering.
    let metrics =
        PhaseCounterServer::start_with_delayed_scrape(5, std::time::Duration::from_millis(300));
    let h = AIPerfHarness::new().await;
    let r = h.run_env_in(
        &format!(
            "--model mock-model --tokenizer builtin --url {} \
             --endpoint-type chat --streaming --warmup-request-count 3 \
             --request-count 3 --concurrency 2 --workers-max 2 --dispatch centralized \
             --server-metrics-formats json jsonl --server-metrics {}",
            h.mock.url, metrics.url
        ),
        "centralized_boundary_delay",
        &[
            ("AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD", "0.2"),
            ("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "300"),
        ],
    );
    assert!(r.success(), "profile failed: {}", r.stderr);

    let records = r.artifacts.server_metrics_jsonl();
    let phase_rows = |phase: &str| {
        records
            .iter()
            .filter(|row| row["endpoint_url"] == metrics.url && row["benchmark_phase"] == phase)
            .count()
    };
    // Activation + START + immediate cadence + END + warmup-complete capture;
    // START + immediate cadence + END + final capture for profiling.
    assert!(phase_rows("warmup") >= 4, "warmup rows: {records:?}");
    assert!(phase_rows("profiling") >= 3, "profiling rows: {records:?}");

    let counter_row = |phase: &str, value: u64| {
        records
            .iter()
            .find(|row| {
                row["endpoint_url"] == metrics.url
                    && row["benchmark_phase"] == phase
                    && row["metrics"]["server_phase_probe"][0]["value"].as_f64()
                        == Some(value as f64)
            })
            .unwrap_or_else(|| panic!("missing {phase} scrape counter {value}: {records:?}"))
    };
    let warmup_start = counter_row("warmup", 2);
    let warmup_end = counter_row("warmup", 4);
    let warmup_final = counter_row("warmup", 5);
    let profiling_end = counter_row("profiling", 8);
    let profiling_final = counter_row("profiling", 9);
    let timestamp = |row: &Value| row["timestamp_ns"].as_i64().expect("scrape timestamp");
    assert!(
        timestamp(warmup_end) - timestamp(warmup_start) >= 150_000_000,
        "warmup END waits for the configured flush: {records:?}"
    );
    assert!(
        timestamp(profiling_final) - timestamp(profiling_end) >= 150_000_000,
        "final profiling scrape waits for the configured flush: {records:?}"
    );

    // timestamp_ns is first-byte time; endpoint latency starts at request_sent.
    // Adding it to first-byte time would double-count the deliberate delay.
    let warmup_response_end = warmup_final["request_sent_ns"]
        .as_i64()
        .expect("warmup-final request start")
        + warmup_final["endpoint_latency_ns"]
            .as_i64()
            .expect("warmup-final response latency");
    assert!(
        warmup_final["endpoint_latency_ns"].as_i64().unwrap() >= 250_000_000,
        "the warmup-final response was actually delayed: {warmup_final}"
    );
    let first_profiling_record = r
        .artifacts
        .jsonl()
        .into_iter()
        .filter(|record| record["metadata"]["phase_name"] == "profiling")
        .min_by_key(|record| record["metadata"]["request_start_ns"].as_i64())
        .expect("first profiling request record");
    let first_profiling_request = first_profiling_record["metadata"]["request_start_ns"]
        .as_i64()
        .expect("first profiling request start");
    let barrier_rows = records
        .iter()
        .filter(|row| row["endpoint_url"] == metrics.url)
        .collect::<Vec<_>>();
    assert!(
        first_profiling_request >= warmup_response_end,
        "profiling request started before warmup-final response: request={first_profiling_request} warmup_end={warmup_response_end}; rows={barrier_rows:?}; request_record={first_profiling_record:?}"
    );
    let histogram = &warmup_final["metrics"]["server_phase_probe_seconds"][0];
    assert_eq!(histogram["count"].as_f64(), Some(5.0));
    assert_eq!(histogram["sum"].as_f64(), Some(5.0));
    assert_eq!(histogram["buckets"]["+Inf"].as_f64(), Some(5.0));

    let summary = server_metrics_json(&r);
    assert!(
        summary["warmup_metrics"]["server_phase_probe"]["series"][0]["stats"]["total"]
            .as_f64()
            .is_some(),
        "warmup server-metrics summary must be exported: {summary}"
    );
    let ranges = &summary["summary"]["phase_time_ranges"];
    assert!(
        ranges["warmup"]["end_ns"].as_i64() <= ranges["profiling"]["start_ns"].as_i64(),
        "warmup ends before profiling starts: {ranges}"
    );
}

#[tokio::test]
async fn test_server_metrics_auto_collected() {
    let mut cfg = aiperf_mock_server::config::MockServerConfig::default();
    cfg.fast = true;
    cfg.workers = 1;
    cfg.no_tokenizer = true;
    let h = AIPerfHarness::new_with(cfg).await;

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 50 \
         --concurrency 2 \
         --workers-max 2 \
         --ui simple",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, 50);

    assert_server_metrics_valid(&r);

    assert!(has_server_metric(&r, "aiperf_mock_requests"));
    assert!(has_server_metric(&r, "aiperf_mock_request_latency_seconds"));
    assert!(has_server_metric(
        &r,
        "aiperf_mock_time_to_first_token_seconds"
    ));
    assert!(has_server_metric(&r, "aiperf_mock_tokens_streamed"));

    let expected_endpoint = format!("http://127.0.0.1:{}/metrics", h.mock.port);
    let successful = endpoints_successful(&r);
    assert!(
        successful.contains(&expected_endpoint),
        "Expected {expected_endpoint} in successful endpoints: {successful:?}"
    );
}

#[tokio::test]
async fn test_server_metrics_multiple_endpoints_vllm_sglang() {
    let h = AIPerfHarness::new().await;
    let urls = h.mock.server_metrics_urls();
    let vllm_url = &urls["vllm"];
    let sglang_url = &urls["sglang"];

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 50 \
         --concurrency 2 \
         --workers-max 2 \
         --server-metrics {vllm_url} {sglang_url}",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, 50);
    assert_server_metrics_valid(&r);

    assert!(endpoints_successful(&r).len() >= 2);

    assert!(has_server_metric(&r, "vllm:e2e_request_latency_seconds"));
    assert!(has_server_metric(&r, "vllm:time_to_first_token_seconds"));

    assert!(has_server_metric(&r, "sglang:e2e_request_latency_seconds"));
    assert!(has_server_metric(&r, "sglang:time_to_first_token_seconds"));
}

#[tokio::test]
async fn sglang_speculative_console() {
    let h = AIPerfHarness::new().await;
    let sglang_url = &h.mock.server_metrics_urls()["sglang"];

    let r = h.run(&format!(
        "--model mock-model \
         --tokenizer builtin \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 4 \
         --concurrency 1 \
         --workers-max 1 \
         --server-metrics {sglang_url}",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);

    let console_path = r
        .artifacts
        .find_file("**/profile_export_console.txt")
        .expect("console export exists");
    let console = std::fs::read_to_string(console_path).expect("read console export");
    assert!(
        console.contains("NVIDIA AIPerf | Server Metrics: Speculative Decoding"),
        "speculative console table missing:\n{console}"
    );
    let row_cells = |metric: &str| {
        console
            .lines()
            .find(|line| line.contains(metric))
            .expect("speculative metric row exists")
            .split('│')
            .map(str::trim)
            .filter(|cell| !cell.is_empty())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        row_cells("Accept Rate (%)"),
        ["Accept Rate (%)", "75.0", "75.0", "75.0", "75.0", "75.0"]
    );
    assert_eq!(
        row_cells("Accept Length"),
        ["Accept Length", "2.50", "2.50", "2.50", "2.50", "2.50"]
    );

    let server_metrics = server_metrics_json(&r);
    let rate_series = server_metrics["metrics"]["sglang:spec_accept_rate"]["series"]
        .as_array()
        .and_then(|series| series.first())
        .expect("speculative rate series exists");
    assert_eq!(rate_series["stats"]["avg"].as_f64(), Some(0.75));
    assert_eq!(
        rate_series["labels"]["model_name"].as_str(),
        Some("mock-model")
    );
    assert_eq!(rate_series["labels"]["pp_rank"].as_str(), Some("0"));
    assert_eq!(rate_series["labels"]["tp_rank"].as_str(), Some("0"));
}

#[tokio::test]
async fn test_server_metrics_all_endpoints() {
    let mut cfg = aiperf_mock_server::config::MockServerConfig::default();
    cfg.fast = true;
    cfg.workers = 1;
    cfg.no_tokenizer = true;
    let h = AIPerfHarness::new_with(cfg).await;

    let m = h.mock.server_metrics_urls();
    let all_urls = [
        &m["vllm"],
        &m["sglang"],
        &m["trtllm"],
        &m["dynamo_frontend"],
        &m["dynamo_prefill"],
        &m["dynamo_decode"],
    ]
    .iter()
    .map(|s| s.as_str())
    .collect::<Vec<_>>()
    .join(" ");

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 100 \
         --concurrency 4 \
         --workers-max 2 \
         --server-metrics {all_urls}",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, 100);
    assert_server_metrics_valid(&r);

    let successful = endpoints_successful(&r);
    assert!(
        successful.len() >= 6,
        "Expected at least 6 successful endpoints, got {}: {successful:?}",
        successful.len()
    );

    assert!(has_server_metric(&r, "vllm:e2e_request_latency_seconds"));
    assert!(has_server_metric(&r, "vllm:time_to_first_token_seconds"));
    assert!(has_server_metric(&r, "vllm:inter_token_latency_seconds"));
    assert!(has_server_metric(&r, "vllm:kv_cache_usage_perc"));

    assert!(has_server_metric(&r, "sglang:e2e_request_latency_seconds"));
    assert!(has_server_metric(&r, "sglang:time_to_first_token_seconds"));
    assert!(has_server_metric(&r, "sglang:gen_throughput"));

    assert!(has_server_metric(&r, "trtllm:e2e_request_latency_seconds"));
    assert!(has_server_metric(&r, "trtllm:time_to_first_token_seconds"));
    assert!(has_server_metric(
        &r,
        "trtllm:time_per_output_token_seconds"
    ));

    assert!(has_server_metric(
        &r,
        "dynamo_frontend_time_to_first_token_seconds"
    ));
    assert!(has_server_metric(
        &r,
        "dynamo_frontend_inter_token_latency_seconds"
    ));

    assert!(has_server_metric(
        &r,
        "dynamo_component_request_duration_seconds"
    ));
    assert!(has_server_metric(&r, "dynamo_component_requests"));
}

#[tokio::test]
async fn test_server_metrics_export_files() {
    let h = AIPerfHarness::new().await;
    let m = h.mock.server_metrics_urls();
    let urls = format!("{} {}", m["vllm"], m["sglang"]);

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 50 \
         --concurrency 2 \
         --workers-max 2 \
         --server-metrics-formats json csv jsonl parquet \
         --server-metrics {urls}",
        h.mock.url
    ));

    assert!(has_file(&r, "**/*server_metrics_export.json"));
    assert!(has_file(&r, "**/*server_metrics_export.jsonl"));
    assert!(has_file(&r, "**/*server_metrics_export.csv"));
    assert!(has_file(&r, "**/*server_metrics_export.parquet"));

    let j = server_metrics_json(&r);
    assert!(!j.is_null());
    assert!(!j["summary"].is_null());
    assert!(endpoints_successful(&r).len() >= 2);
    assert!(j["metrics"].as_object().is_some_and(|mm| !mm.is_empty()));

    let records = r.artifacts.server_metrics_jsonl();
    assert!(!records.is_empty());

    for record in &records {
        assert!(record["endpoint_url"].is_string());
        assert!(record["timestamp_ns"].as_i64().unwrap_or(0) > 0);
        assert!(record["endpoint_latency_ns"].as_i64().unwrap_or(-1) >= 0);
        assert!(
            record["metrics"]
                .as_object()
                .is_some_and(|mm| !mm.is_empty())
        );
    }

    let csv_path = r
        .artifacts
        .find_file("**/*server_metrics_export.csv")
        .expect("csv export exists");
    let csv = std::fs::read_to_string(csv_path).unwrap();
    let csv_lines: Vec<&str> = csv.trim().split('\n').collect();
    assert!(csv_lines.len() > 1);
}

#[tokio::test]
async fn authored_summary_false_survives_in_server_metrics_input_config() {
    let h = AIPerfHarness::new().await;
    let metrics = PhaseCounterServer::start();
    let tmp = tempfile::tempdir().unwrap();
    for (summary, enabled) in [("false", false), ("[json]", true)] {
        let config = tmp.path().join(if enabled {
            "enabled.yaml"
        } else {
            "disabled.yaml"
        });
        std::fs::write(&config, format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer:\n    name: builtin\n  endpoint:\n    url: {url}/v1/chat/completions\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: 8\n    prompts:\n      isl: 8\n      osl: 1\n  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 1\n  server_metrics:\n    enabled: true\n    urls: [{metrics}]\n    formats: [json]\n  artifacts:\n    summary: {summary}\n",
            url = h.mock.url, metrics = metrics.url,
        )).unwrap();
        let result = h.run(&format!(
            "--config {} --tokenizer builtin --workers-max 1 --no-gpu-telemetry --ui none",
            config.display()
        ));
        assert!(result.success(), "{}", result.stderr);
        assert_server_metrics_valid(&result);
        let expected = serde_json::json!({"genai_perf": {"json": enabled}});
        assert_eq!(
            server_metrics_json(&result)["input_config"]["export"],
            expected
        );
        let summary_path = result.artifacts.find_file("**/*profile_export_aiperf.json");
        assert_eq!(summary_path.is_some(), enabled);
        if let Some(path) = summary_path {
            let report: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            assert_eq!(report["input_config"]["export"], expected);
        }
    }
}

#[tokio::test]
async fn test_config_file_cli_server_metrics_formats_generates_jsonl() {
    let h = AIPerfHarness::new().await;
    let m = h.mock.server_metrics_urls();
    let vllm_url = &m["vllm"];

    let tmp = tempfile::TempDir::new().unwrap();
    let cfg_file = tmp.path().join("server_metrics_config_v2.yaml");
    let yaml = format!(
        "schemaVersion: \"2.0\"\n\
         \n\
         benchmark:\n\
        \x20 model: nvidia/llama-3.1-nemotron-70b-instruct\n\
        \x20 endpoint:\n\
        \x20   url: {url}/v1/chat/completions\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: 20\n\
        \x20   prompts:\n\
        \x20     isl: 128\n\
        \x20     osl: 64\n\
        \x20 phases:\n\
        \x20   type: concurrency\n\
        \x20   requests: 20\n\
        \x20   concurrency: 2\n\
        \x20 server_metrics:\n\
        \x20   enabled: true\n\
        \x20   urls:\n\
        \x20     - {vllm}\n\
        \x20   formats:\n\
        \x20     - json\n\
        \x20     - csv\n",
        url = h.mock.url,
        vllm = vllm_url
    );
    std::fs::write(&cfg_file, yaml).unwrap();

    let r = h.run(&format!(
        "--config {} --server-metrics-formats json csv jsonl",
        cfg_file.display()
    ));

    assert!(!server_metrics_json(&r).is_null());
    assert!(has_file(&r, "**/*server_metrics_export.csv"));
    let records = r.artifacts.server_metrics_jsonl();
    assert!(!records.is_empty());

    let jsonl_file = r
        .artifacts
        .find_file("**/server_metrics_export.jsonl")
        .expect("jsonl export exists");
    let jsonl_content = std::fs::read_to_string(jsonl_file).unwrap();
    let jsonl_lines: Vec<&str> = jsonl_content.lines().filter(|l| !l.is_empty()).collect();
    assert!(jsonl_lines.len() >= records.len());
}

#[tokio::test]
async fn test_server_metrics_jsonl_records() {
    let h = AIPerfHarness::new().await;
    let m = h.mock.server_metrics_urls();
    let vllm_url = &m["vllm"];

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 50 \
         --concurrency 2 \
         --workers-max 2 \
         --server-metrics-formats jsonl \
         --server-metrics {vllm_url}",
        h.mock.url
    ));

    let records = r.artifacts.server_metrics_jsonl();
    assert!(!records.is_empty());

    let mut endpoints_seen = std::collections::HashSet::new();
    let mut timestamps: Vec<i64> = Vec::new();

    for record in &records {
        if let Some(u) = record["endpoint_url"].as_str() {
            endpoints_seen.insert(u.to_string());
        }
        timestamps.push(record["timestamp_ns"].as_i64().unwrap_or(0));

        assert!(
            record["metrics"]
                .as_object()
                .is_some_and(|mm| !mm.is_empty())
        );

        if let Some(samples) = record["metrics"].get("vllm:kv_cache_usage_perc") {
            let arr = samples.as_array().expect("samples is array");
            assert!(!arr.is_empty());
            assert!(!arr[0]["value"].is_null());
        }
    }

    assert!(!timestamps.is_empty(), "Should have timestamp records");
    assert!(
        timestamps.iter().min().copied().unwrap_or(0) > 0,
        "Timestamps should be positive"
    );

    assert!(!endpoints_seen.is_empty());
}

#[tokio::test]
async fn test_server_metrics_histogram_data() {
    let mut cfg = aiperf_mock_server::config::MockServerConfig::default();
    cfg.fast = true;
    cfg.workers = 1;
    cfg.no_tokenizer = true;
    let h = AIPerfHarness::new_with(cfg).await;
    let m = h.mock.server_metrics_urls();
    let vllm_url = &m["vllm"];

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 50 \
         --concurrency 2 \
         --workers-max 2 \
         --server-metrics {vllm_url} --server-metrics-formats json csv jsonl",
        h.mock.url
    ));
    assert_server_metrics_valid(&r);

    let ttft_metric = get_server_metric(&r, "vllm:time_to_first_token_seconds");
    assert!(!ttft_metric.is_null());
    assert_eq!(ttft_metric["type"].as_str(), Some("histogram"));
    let series = ttft_metric["series"].as_array().expect("series array");
    assert!(!series.is_empty());

    let first_series = &series[0];
    assert!(!first_series["stats"].is_null());
    let count = first_series["stats"]["count"].as_f64();
    assert!(count.is_some());
    assert!(count.unwrap() > 0.0);

    let histogram_samples: Vec<_> = r
        .artifacts
        .server_metrics_jsonl()
        .into_iter()
        .filter_map(|record| {
            record["metrics"]
                .get("vllm:time_to_first_token_seconds")
                .cloned()
        })
        .collect();
    assert!(
        !histogram_samples.is_empty(),
        "JSONL must contain at least one TTFT histogram sample"
    );
    for samples in histogram_samples {
        let arr = samples.as_array().expect("samples array");
        assert!(!arr.is_empty());
        assert!(arr[0]["buckets"].is_object());
    }
}

#[tokio::test]
async fn test_server_metrics_non_streaming() {
    let h = AIPerfHarness::new().await;
    let m = h.mock.server_metrics_urls();
    let vllm_url = &m["vllm"];

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --request-count 50 \
         --concurrency 2 \
         --workers-max 2 \
         --server-metrics {vllm_url}",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, 50);
    assert_server_metrics_valid(&r);

    assert!(has_server_metric(&r, "vllm:e2e_request_latency_seconds"));
}

#[tokio::test]
async fn test_server_metrics_custom_prefix() {
    let h = AIPerfHarness::new().await;
    let m = h.mock.server_metrics_urls();
    let vllm_url = &m["vllm"];

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 25 \
         --concurrency 1 \
         --workers-max 1 \
         --server-metrics {vllm_url} \
         --profile-export-prefix custom_test",
        h.mock.url
    ));

    if let Some(json_file) = r.artifacts.find_file("**/custom_test_server_metrics.json") {
        let content = std::fs::read_to_string(json_file).unwrap();
        assert!(!content.is_empty());
    }

    if let Some(jsonl_file) = r.artifacts.find_file("**/custom_test_server_metrics.jsonl") {
        let content = std::fs::read_to_string(jsonl_file).unwrap();
        let lines: Vec<&str> = content.trim().split('\n').collect();
        assert!(!lines.is_empty());
        let first: Value = serde_json::from_str(lines[0]).expect("valid jsonl record");
        assert!(first["timestamp_ns"].as_i64().unwrap_or(0) > 0);
    }
}

#[tokio::test]
async fn test_server_metrics_disabled() {
    let h = AIPerfHarness::new().await;

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --endpoint-type chat \
         --streaming \
         --request-count 25 \
         --concurrency 1 \
         --workers-max 1 \
         --no-server-metrics",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, 25);

    assert!(
        !has_file(&r, "**/*server_metrics*.json"),
        "JSON export should not exist"
    );
    assert!(
        !has_file(&r, "**/*server_metrics*.jsonl"),
        "JSONL export should not exist"
    );
    assert!(
        !has_file(&r, "**/*server_metrics*.csv"),
        "CSV export should not exist"
    );
}

#[tokio::test]
async fn test_server_metrics_parquet_export() {
    let mut cfg = aiperf_mock_server::config::MockServerConfig::default();
    cfg.fast = true;
    cfg.workers = 1;
    cfg.no_tokenizer = true;
    let h = AIPerfHarness::new_with(cfg).await;
    let m = h.mock.server_metrics_urls();
    let urls = format!("{} {}", m["vllm"], m["sglang"]);

    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct \
         --url {} \
         --tokenizer builtin \
         --endpoint-type chat \
         --streaming \
         --request-count 50 \
         --concurrency 2 \
         --workers-max 2 \
         --server-metrics {urls} \
         --server-metrics-formats parquet \
         --ui simple",
        h.mock.url
    ));

    assert!(r.success(), "profile failed: {}", r.stderr);
    assert!(
        has_file(&r, "**/*server_metrics_export.parquet"),
        "Parquet file should exist"
    );
}

/// A reachable `/metrics` endpoint that answers 200 with non-Prometheus
/// content, which is the oracle's baseline-capture failure: a status that
/// passes the probe, then a body it cannot parse as exposition.
struct NonPrometheusServer {
    url: String,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<std::thread::JoinHandle<()>>,
}

impl NonPrometheusServer {
    fn start() -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}/metrics", listener.local_addr().unwrap());
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let (ready, started) = std::sync::mpsc::channel();
        let task = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let app = axum::Router::new().route(
                    "/metrics",
                    axum::routing::get(|| async {
                        (
                            [(axum::http::header::CONTENT_TYPE, "application/json")],
                            "{}",
                        )
                    }),
                );
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                ready.send(()).unwrap();
                axum::serve(listener, app)
                    .with_graceful_shutdown(async {
                        let _ = stopped.await;
                    })
                    .await
                    .unwrap();
            });
        });
        started.recv().unwrap();
        Self {
            url,
            stop: Some(stop),
            task: Some(task),
        }
    }
}

impl Drop for NonPrometheusServer {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(task) = self.task.take() {
            task.join().unwrap();
        }
    }
}

/// Summary schema 1.6 `server_metrics_error_summary`: a broken Prometheus
/// scrape is a telemetry failure, kept out of `error_summary`, which belongs to
/// inference requests. The run's inference results stay complete.
#[tokio::test]
async fn non_prometheus_endpoint_is_reported_as_a_telemetry_failure() {
    let broken = NonPrometheusServer::start();
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {} \
         --endpoint-type chat --request-count 2 --concurrency 1 --workers-max 1 \
         --server-metrics {} --ui none",
        h.mock.url, broken.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);

    let summary = r.artifacts.json();
    assert_eq!(summary["schema_version"], "1.7");
    assert_eq!(
        summary["is_complete"], true,
        "a telemetry failure does not invalidate inference results"
    );
    assert_eq!(
        summary["error_summary"],
        serde_json::json!([]),
        "a telemetry failure is not an inference failure"
    );
    let errors = summary["server_metrics_error_summary"]
        .as_array()
        .expect("the broken scrape must be reported");
    assert_eq!(errors.len(), 1, "{summary}");
    assert_eq!(
        errors[0]["error_details"]["type"],
        "ServerMetricsIncompatibleEndpoint"
    );
    assert_eq!(errors[0]["count"], 1);
    assert!(
        errors[0]["error_details"]["message"]
            .as_str()
            .is_some_and(|message| message.contains(&broken.url)),
        "the failing endpoint is named: {summary}"
    );

    // Inference completed normally: the failure is telemetry-only, so the
    // request count and completeness are untouched.
    assert_eq!(r.artifacts.request_count(), 2.0);
    assert_eq!(summary["was_cancelled"], false);
}
