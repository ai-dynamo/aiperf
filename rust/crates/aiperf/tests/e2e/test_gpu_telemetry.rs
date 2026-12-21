// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;

use aiperf_mock_server::config::DcgmHostnameLabel;
use serde_json::Value;

const UNPREFIXED_NVIDIA_FIELDS: &[&str] = &[
    "gpu_power_usage",
    "energy_consumption",
    "gpu_utilization",
    "mem_utilization",
    "gpu_memory_used",
    "gpu_temperature",
    "decoder_utilization",
    "encoder_utilization",
    "jpg_utilization",
    "sm_utilization",
    "xid_errors",
    "power_violation",
];

fn has_gpu_telemetry(json: &Value) -> bool {
    json.get("telemetry_data")
        .and_then(|t| t.get("endpoints"))
        .and_then(|e| e.as_object())
        .map(|m| !m.is_empty())
        .unwrap_or(false)
}

#[tokio::test]
async fn test_zero_collectors_export_measured_empty_telemetry_lifecycle() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    for groups in [1, 2] {
        let r = h.run(&format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --warmup-request-count 2 --request-count 4 --concurrency 2 --workers-max {groups} --worker-groups {groups} \
             --tokenizer builtin --ui none --no-server-metrics --no-auto-plot \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 2",
            h.mock.url
        ));
        assert!(r.success(), "groups={groups}: {}", r.stderr);
        assert!(r.artifacts.native_json()["summary"]["gpu_telemetry"].is_object());
        assert_eq!(
            r.artifacts.native_json()["summary"]["gpu_telemetry"]["failures"],
            serde_json::json!([])
        );
        let summary = r.artifacts.json();
        let telemetry = &summary["telemetry_data"];
        assert_eq!(telemetry["endpoints"], serde_json::json!({}), "{summary}");
        assert_eq!(telemetry["error_summary"], serde_json::json!([]));
        assert_eq!(
            telemetry["summary"]["endpoints_configured"],
            serde_json::json!([])
        );
        assert_eq!(
            telemetry["summary"]["endpoints_successful"],
            serde_json::json!([])
        );
        assert!(
            r.artifacts
                .find_file("**/phases/*/gpu_telemetry.json")
                .is_none(),
            "zero-series phases must not emit GPU artifacts"
        );
        if let Some(manifest) = r.artifacts.find_file("**/phase_manifest.json") {
            let content = std::fs::read_to_string(manifest).unwrap();
            assert!(!content.contains("gpu_telemetry.json"));
        }
        let date = |value: &Value| {
            chrono::NaiveDateTime::parse_from_str(
                value.as_str().expect("measured telemetry walltime"),
                "%Y-%m-%dT%H:%M:%S%.f",
            )
            .unwrap()
        };
        let start = date(&telemetry["summary"]["start_time"]);
        let end = date(&telemetry["summary"]["end_time"]);
        assert!(start <= end);
        assert!(start <= date(&summary["start_time"]));
        assert!(end >= date(&summary["end_time"]));
    }
}

#[tokio::test]
async fn test_centralized_warmup_and_profiling_gpu_phase_artifacts() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(17),
        dcgm_seed: Some(23),
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --gpu-telemetry {} --warmup-request-count 4 --request-count 8 --concurrency 2 \
         --workers-max 2 --random-seed 7 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0 --ui none",
        h.mock.url,
        h.mock.dcgm_urls().join(" ")
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    for (index, name) in [(0, "warmup"), (1, "profiling")] {
        let path = r
            .artifacts
            .find_file(&format!("**/phases/{name}/gpu_telemetry.json"))
            .expect("phase GPU telemetry artifact");
        let content = std::fs::read_to_string(path).unwrap();
        let payload: Value = serde_json::from_str(&content).unwrap();
        assert_eq!(payload["schema_version"], 1);
        assert_eq!(payload["phase"]["phase_index"], index);
        assert_eq!(payload["phase"]["phase_kind"], name);
        assert!(has_gpu_telemetry(
            &serde_json::json!({"telemetry_data": payload["data"]})
        ));
        assert_eq!(payload["warnings"], serde_json::json!([]));
        assert!(content.starts_with("{\n  \"data\": {"));
        assert!(content.ends_with('\n'));
    }
    let manifest = r.artifacts.find_file("**/phase_manifest.json").unwrap();
    let manifest = std::fs::read_to_string(manifest).unwrap();
    assert!(manifest.contains("phases/warmup/gpu_telemetry.json"));
    assert!(manifest.contains("phases/profiling/gpu_telemetry.json"));
}

#[tokio::test]
async fn test_native_gpu_platform_propagates_through_raw_profile_artifacts() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 8,
        random_seed: Some(17),
        dcgm_seed: Some(23),
        ..MockServerConfig::default()
    })
    .await;
    let mut dcgm_urls = h.mock.dcgm_urls();
    dcgm_urls[0] = dcgm_urls[0].replace("/dcgm1/metrics", "/token=path-secret/../dcgm1/metrics");
    dcgm_urls[1] = dcgm_urls[1].replacen("http://", "http://user:password@", 1);
    dcgm_urls[1].push_str("?token=query-secret&tenant=blue");
    let safe_source = dcgm_urls[1]
        .replacen("http://user:password@", "http://<redacted>@", 1)
        .replace("token=query-secret", "token=<redacted>");
    let dcgm = dcgm_urls
        .iter()
        .map(|url| format!("'{url}'"))
        .collect::<Vec<_>>()
        .join(" ");
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --gpu-telemetry {dcgm} --request-count 8 --concurrency 2 \
         --workers-max 1 --random-seed 7 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert_eq!(r.artifacts.raw_records().len(), 8);

    let telemetry_path = r
        .artifacts
        .find_file("**/*gpu_telemetry*.jsonl")
        .expect("native telemetry JSONL");
    let telemetry_text = std::fs::read_to_string(telemetry_path).expect("read telemetry JSONL");
    let telemetry_rows = telemetry_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<Value>(line).expect("valid telemetry JSONL row"))
        .collect::<Vec<_>>();
    assert!(!telemetry_rows.is_empty(), "expected telemetry JSONL rows");
    assert!(!telemetry_text.contains("path-secret"));
    assert!(!telemetry_text.contains("password"));
    assert!(!telemetry_text.contains("query-secret"));
    assert!(
        telemetry_rows
            .iter()
            .any(|row| row["telemetry_source_url"] == safe_source)
    );
    assert!(telemetry_rows.iter().any(|row| {
        row["telemetry_source_url"]
            .as_str()
            .is_some_and(|source| source.contains("#gpu-source-2"))
    }));
    for row in &telemetry_rows {
        assert_eq!(row["platform"], "nvidia");
        let metrics = row["telemetry_data"]
            .as_object()
            .expect("telemetry_data object");
        assert!(metrics.contains_key("nvidia_power_usage"));
        for field in UNPREFIXED_NVIDIA_FIELDS {
            assert!(
                !metrics.contains_key(*field),
                "telemetry JSONL emitted unprefixed NVIDIA field {field}"
            );
        }
    }

    let status = r.artifacts.native_json()["summary"]["gpu_telemetry"].clone();
    assert_eq!(status["enabled"], true);
    let reachable = status["endpoints_reachable"].as_array().unwrap();
    let source_prefix = format!("{}#gpu-source-", h.mock.url);
    assert!(
        reachable.iter().any(|url| url
            .as_str()
            .is_some_and(|url| url.starts_with(&source_prefix))),
        "the ambiguous path must retain its fallback identity: {reachable:?}"
    );
    assert!(
        reachable.iter().any(|url| url == &safe_source),
        "the ordinary source must use the oracle's redacted URL: {reachable:?}"
    );
    assert!(reachable.len() <= status["endpoints_configured"].as_array().unwrap().len());
    assert!(!status.to_string().contains("path-secret"));
    assert!(!status.to_string().contains("password"));
    assert!(!status.to_string().contains("query-secret"));

    let summary = r.artifacts.json();
    let endpoints = summary
        .pointer("/telemetry_data/endpoints")
        .and_then(Value::as_object)
        .expect("telemetry summary endpoints");
    assert!(
        !endpoints.is_empty(),
        "expected telemetry summary endpoints"
    );
    let safe_summary_key = format!(
        "<redacted>@{}/dcgm2",
        h.mock.url.trim_start_matches("http://")
    );
    assert!(
        endpoints.contains_key(&safe_summary_key),
        "summary must use the redacted oracle identity: {endpoints:?}"
    );
    let telemetry_summary = summary["telemetry_data"].to_string();
    assert!(!telemetry_summary.contains("path-secret"));
    assert!(!telemetry_summary.contains("password"));
    assert!(!telemetry_summary.contains("query-secret"));
    assert!(!r.stderr.contains("path-secret"));
    assert!(!r.stderr.contains("password"));
    assert!(!r.stderr.contains("query-secret"));
    for endpoint in endpoints.values() {
        for gpu in endpoint["gpus"].as_object().expect("summary gpus").values() {
            assert_eq!(gpu["platform"], "nvidia");
            let metrics = gpu["metrics"].as_object().expect("summary metrics");
            assert!(metrics.contains_key("nvidia_power_usage"));
            for field in UNPREFIXED_NVIDIA_FIELDS {
                assert!(
                    !metrics.contains_key(*field),
                    "telemetry summary emitted unprefixed NVIDIA field {field}"
                );
            }
        }
    }
}

#[tokio::test]
async fn final_gpu_energy_grace_retains_post_phase_scrapes_in_raw_artifact() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        dcgm_seed: Some(23),
        ..MockServerConfig::default()
    })
    .await;
    let dcgm = h.mock.dcgm_urls()[0].clone();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --gpu-telemetry {dcgm} --request-count 4 --concurrency 1 \
             --workers-max 1 --tokenizer builtin --ui none \
             --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 8 --output-tokens-stddev 0",
            h.mock.url
        ),
        &[("AIPERF_GPU_FINAL_SCRAPE_GRACE_NS", "666000000")],
    );
    assert!(r.success(), "profile failed: {}", r.stderr);
    let end_ns = r.artifacts.native_json()["summary"]["end_time"]
        .as_i64()
        .expect("profiling end timestamp");
    let telemetry = r.artifacts.find_file("**/*gpu_telemetry*.jsonl").unwrap();
    let rows = std::fs::read_to_string(telemetry).unwrap();
    // No flush waits: the final boundary is post-phase but immediate; grace
    // filters existing samples, never promises another cadence scrape hundreds
    // of milliseconds later.
    assert!(
        rows.lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .any(|row| {
                row["timestamp_ns"].as_i64().is_some_and(|ns| ns >= end_ns)
                    && row["telemetry_data"]["nvidia_energy_consumption"].is_number()
            }),
        "expected the immediate final boundary energy scrape in the raw artifact"
    );
    assert!(
        r.artifacts.json()["total_gpu_energy"]["avg"]
            .as_f64()
            .unwrap()
            > 0.0
    );
}

#[tokio::test]
async fn unreachable_gpu_source_has_redacted_status_in_native_report() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --gpu-telemetry 'http://user:password@127.0.0.1:9/token=path-secret/metrics?token=secret' \
         --request-count 2 --concurrency 1 --workers-max 1 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0 --ui none",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    let status = r.artifacts.native_json()["summary"]["gpu_telemetry"].clone();
    let status_json = status.to_string();
    assert_eq!(status["enabled"], false);
    let configured = status["endpoints_configured"].as_array().unwrap();
    assert!(
        configured
            .iter()
            .any(|url| url.as_str().unwrap().contains("127.0.0.1:9"))
    );
    assert!(status["endpoints_reachable"].as_array().unwrap().is_empty());
    assert_eq!(status["reason"], "no telemetry sources reachable");
    let failures = status["failures"].as_array().unwrap();
    assert!(failures.iter().any(|failure| {
        failure["endpoint"]
            .as_str()
            .unwrap()
            .contains("127.0.0.1:9")
            && failure["stage"] == "configure"
            && failure["reason"] == "transport_failed"
    }));
    assert!(!status_json.contains("password"));
    assert!(!status_json.contains("secret"));
    assert!(!status_json.contains("path-secret"));
    assert!(!r.stderr.contains("password"));
    assert!(!r.stderr.contains("secret"));
    assert!(!r.stderr.contains("path-secret"));
}

#[tokio::test]
async fn unreachable_ordinary_credential_source_has_redacted_diagnostic_detail() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --gpu-telemetry 'http://user:password@127.0.0.1:9/metrics?token=query-secret' \
         --request-count 2 --concurrency 1 --workers-max 1 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0 --ui none",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    let status = r.artifacts.native_json()["summary"]["gpu_telemetry"].clone();
    let status_json = status.to_string();
    assert_eq!(status["enabled"], false);
    let expected_source = "http://<redacted>@127.0.0.1:9/metrics?token=<redacted>";
    let configured = status["endpoints_configured"].as_array().unwrap();
    assert_eq!(
        configured.len(),
        1,
        "unreachable defaults stay out of configured status"
    );
    assert!(
        configured.iter().any(|url| url == expected_source),
        "authored source must use the redacted oracle spelling: {configured:?}"
    );
    let failures = status["failures"].as_array().unwrap();
    let configure = failures
        .iter()
        .find(|failure| failure["stage"] == "configure")
        .expect("configure failure");
    assert_eq!(configure["endpoint"], expected_source);
    let reason = configure["reason"].as_str().unwrap();
    assert_ne!(
        reason, "transport_failed",
        "safe detail must survive: {reason}"
    );
    assert!(!reason.is_empty());
    assert!(!status_json.contains("password"));
    assert!(!status_json.contains("query-secret"));
    let output = r.output();
    assert!(!output.contains("password"));
    assert!(!output.contains("query-secret"));
    assert!(
        r.stdout.contains("<redacted>@127.0.0.1:9/metrics"),
        "redacted warning must use the ordinary source identity: {output}"
    );
}

#[tokio::test]
async fn test_gpu_telemetry() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let dcgm = h.mock.dcgm_urls().join(" ");
    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct --url {} \
         --endpoint-type chat --gpu-telemetry {dcgm} --streaming \
         --request-count 100 --concurrency 2 --workers-max 2 --ui dashboard",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 100);

    let json = r.artifacts.json();
    assert!(
        has_gpu_telemetry(&json),
        "GPU telemetry should be collected"
    );

    let endpoints = json["telemetry_data"]["endpoints"]
        .as_object()
        .expect("telemetry_data.endpoints must be an object");
    assert!(!endpoints.is_empty());

    let counter_metrics = [
        "nvidia_energy_consumption",
        "nvidia_xid_errors",
        "nvidia_power_violation",
    ];

    for (_dcgm_url, endpoint) in endpoints {
        let gpus = endpoint["gpus"]
            .as_object()
            .expect("endpoint.gpus must be an object");
        assert!(!gpus.is_empty());

        for gpu_data in gpus.values() {
            let metrics = gpu_data["metrics"]
                .as_object()
                .expect("gpu.metrics must be an object");
            assert!(!metrics.is_empty());

            for (metric_name, metric_value) in metrics {
                assert!(!metric_value.is_null());
                assert!(!metric_value["avg"].is_null());
                assert!(!metric_value["unit"].is_null());
                // Counter summaries omit min/max.
                if !counter_metrics.contains(&metric_name.as_str()) {
                    assert!(!metric_value["min"].is_null());
                    assert!(!metric_value["max"].is_null());
                }
            }
        }
    }
}

#[tokio::test]
async fn test_gpu_telemetry_export() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let dcgm = h.mock.dcgm_urls().join(" ");
    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct --url {} \
         --endpoint-type chat --gpu-telemetry {dcgm} --streaming \
         --request-count 50 --concurrency 2 --workers-max 2",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 50);
    assert!(has_gpu_telemetry(&r.artifacts.json()));

    let export = r
        .artifacts
        .find_file("**/gpu_telemetry_export.jsonl")
        .expect("GPU telemetry export file should exist");
    let content = std::fs::read_to_string(&export).expect("read export file");
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        !lines.is_empty(),
        "Export file should contain telemetry records"
    );

    let mut gpu_uuids = std::collections::HashSet::new();

    for line in &lines {
        let record: Value = serde_json::from_str(line).expect("valid telemetry record JSON");

        assert!(record["timestamp_ns"].as_i64().expect("timestamp_ns") > 0);
        assert!(
            record["telemetry_source_url"]
                .as_str()
                .is_some_and(|source| !source.is_empty())
        );
        assert!(record.get("dcgm_url").is_none());
        assert!(record["gpu_index"].as_i64().expect("gpu_index") >= 0);
        assert!(!record["gpu_uuid"].is_null());
        assert!(!record["gpu_model_name"].is_null());
        assert!(!record["telemetry_data"].is_null());

        gpu_uuids.insert(record["gpu_uuid"].as_str().unwrap_or_default().to_string());
    }

    // Asynchronous scrapes need not be timestamp-ordered.
    assert!(
        gpu_uuids.len() >= 2,
        "Should have records from at least two GPUs"
    );
}

#[tokio::test]
async fn test_gpu_telemetry_export_with_custom_prefix() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let dcgm = h.mock.dcgm_urls().join(" ");
    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct --url {} \
         --endpoint-type chat --gpu-telemetry {dcgm} --streaming \
         --request-count 25 --concurrency 1 --workers-max 1 \
         --profile-export-prefix custom_test",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);

    let export = r
        .artifacts
        .find_file("**/custom_test_gpu_telemetry.jsonl")
        .expect("custom GPU telemetry export should exist");
    let content = std::fs::read_to_string(&export).expect("read export file");
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        !lines.is_empty(),
        "Export file should contain telemetry records"
    );

    let first: Value = serde_json::from_str(lines[0]).expect("valid first record JSON");
    assert!(first["timestamp_ns"].as_i64().expect("timestamp_ns") > 0);
    assert!(
        first["telemetry_source_url"]
            .as_str()
            .is_some_and(|source| !source.is_empty())
    );
    assert!(first.get("dcgm_url").is_none());
}

// With the mock emitting the current lowercase shape, the hostname must
// survive the whole path — Prometheus wire, DCGM decoder, accumulator, raw
// JSONL rows, and the summary's per-GPU objects.
#[tokio::test]
async fn test_gpu_telemetry_lowercase_hostname_label_end_to_end() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 8,
        dcgm_seed: Some(23),
        dcgm_hostname_label: DcgmHostnameLabel::Lowercase,
        ..MockServerConfig::default()
    })
    .await;
    let dcgm = h.mock.dcgm_urls().join(" ");
    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct --url {} \
         --endpoint-type chat --gpu-telemetry {dcgm} --streaming \
         --request-count 25 --concurrency 2 --workers-max 2 --ui none",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert!(has_gpu_telemetry(&r.artifacts.json()));

    let export = r
        .artifacts
        .find_file("**/gpu_telemetry_export.jsonl")
        .expect("GPU telemetry export file should exist");
    let content = std::fs::read_to_string(&export).expect("read export file");
    let rows: Vec<Value> = content
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid telemetry record JSON"))
        .collect();
    assert!(!rows.is_empty(), "export should contain telemetry records");
    for row in &rows {
        assert_eq!(
            row["hostname"].as_str(),
            Some("localhost"),
            "raw telemetry row lost the lowercase-labeled hostname: {row}"
        );
    }

    let summary = r.artifacts.json();
    let endpoints = summary
        .pointer("/telemetry_data/endpoints")
        .and_then(Value::as_object)
        .expect("telemetry summary endpoints");
    assert!(!endpoints.is_empty());
    for endpoint in endpoints.values() {
        for gpu in endpoint["gpus"].as_object().expect("summary gpus").values() {
            assert_eq!(
                gpu["hostname"].as_str(),
                Some("localhost"),
                "summary GPU object lost the lowercase-labeled hostname: {gpu}"
            );
        }
    }
}

#[tokio::test]
async fn test_gpu_telemetry_disabled() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct --url {} \
         --endpoint-type chat --streaming \
         --request-count 25 --concurrency 1 --workers-max 1 --no-gpu-telemetry",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 25);

    assert!(
        !has_gpu_telemetry(&r.artifacts.json()),
        "GPU telemetry should not be collected"
    );

    assert!(
        r.artifacts.find_file("**/*gpu_telemetry*.jsonl").is_none(),
        "Unexpected GPU telemetry files present"
    );
}

/// Admission witness: a `--worker-groups 2` run with a reachable GPU
/// telemetry source must not die at partition admission. The
/// reachable status shape (`enabled=true, reason=None`) must not skip `reason` on
/// the positional partition codec, which would make the controller decode the
/// endpoints vector into the reason slot and reject the partition, failing the
/// whole run with `AdmissionRejected`. The merged-report assertions pin the
/// controller's fold of both worker groups' statuses, not only
/// admission: a mis-merge that drops the status must not stay green.
#[tokio::test]
async fn worker_groups_run_with_reachable_gpu_telemetry_is_admitted() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 4,
        dcgm_seed: Some(23),
        ..MockServerConfig::default()
    })
    .await;
    let mut dcgm_sources = h.mock.dcgm_urls();
    let credentialed = dcgm_sources[1].replacen("http://", "http://ops:one@", 1);
    let redacted = credentialed.replacen("http://ops:one@", "http://<redacted>@", 1);
    dcgm_sources[1] = credentialed;
    dcgm_sources.push(dcgm_sources[1].replace("ops:one", "ops:two"));
    let dcgm = dcgm_sources
        .iter()
        .map(|url| format!("'{url}'"))
        .collect::<Vec<_>>()
        .join(" ");
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --gpu-telemetry {dcgm} --worker-groups 2 --request-count 4 --concurrency 2 \
         --tokenizer builtin --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "distributed run with reachable GPU telemetry must be admitted: exit={}: {}",
        r.exit_code,
        r.output()
    );
    assert!(
        !r.stderr.contains("AdmissionRejected"),
        "partition admission rejected: {}",
        r.stderr
    );

    // The controller's merged status preserves both credential-only collectors
    // on their shared worker plus the distinct source on the other worker.
    let status = r.artifacts.native_json()["summary"]["gpu_telemetry"].clone();
    assert_eq!(status["enabled"], true, "{status}");
    assert!(
        status.get("reason").is_none(),
        "healthy merged status carries no reason key: {status}"
    );
    let reachable = status["endpoints_reachable"].as_array().unwrap();
    let sources: Vec<&str> = reachable
        .iter()
        .map(|url| url.as_str().expect("source identity is a string"))
        .collect();
    let plain = h.mock.dcgm_urls();
    let expected = vec![plain[0].as_str(), redacted.as_str(), redacted.as_str()];
    assert_eq!(
        sources, expected,
        "credential-only collectors remain distinct in status but group by redacted URL"
    );
    assert!(!status.to_string().contains("ops:one"));
    assert!(!status.to_string().contains("ops:two"));
    assert!(!r.stderr.contains("ops:one"));
    assert!(!r.stderr.contains("ops:two"));

    // The oracle-shaped summary reports the scraped endpoint (keyed by
    // host:port, per the single-process baseline shape).
    let summary = r.artifacts.json();
    let endpoints = summary
        .pointer("/telemetry_data/endpoints")
        .and_then(Value::as_object)
        .expect("telemetry summary endpoints");
    let mock_host = h.mock.url.trim_start_matches("http://");
    assert!(
        endpoints.keys().any(|key| key.contains(mock_host)),
        "telemetry_data must report the scraped mock endpoint {mock_host}: {endpoints:?}"
    );
}

/// GPU telemetry JSONL rows are stamped with wall-clock epoch nanoseconds, the
/// oracle's `time.time_ns()` and the clock server-metrics rows use. A row that
/// carries the run's monotonic clock reading cannot be joined to any other
/// artifact or timestamped by an external system.
#[tokio::test]
async fn test_gpu_telemetry_jsonl_timestamps_are_utc_epoch_nanoseconds() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let epoch_ns = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after the epoch")
            .as_nanos() as i64
    };
    let h = AIPerfHarness::new().await;
    let dcgm = h.mock.dcgm_urls().join(" ");
    let before_ns = epoch_ns();
    let r = h.run(&format!(
        "--model nvidia/llama-3.1-nemotron-70b-instruct --url {} \
         --endpoint-type chat --gpu-telemetry {dcgm} --streaming \
         --request-count 20 --concurrency 2 --workers-max 2",
        h.mock.url
    ));
    let after_ns = epoch_ns();
    assert!(r.success(), "run failed: {}", r.stderr);

    let export = r
        .artifacts
        .find_file("**/gpu_telemetry_export.jsonl")
        .expect("GPU telemetry export file should exist");
    let content = std::fs::read_to_string(&export).expect("read export file");
    let timestamps: Vec<i64> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let record: Value = serde_json::from_str(line).expect("valid telemetry record JSON");
            record["timestamp_ns"].as_i64().expect("timestamp_ns")
        })
        .collect();
    assert!(!timestamps.is_empty(), "export must contain telemetry rows");

    // One minute of slack absorbs scrape-versus-process-start skew; a monotonic
    // run-clock reading is decades away from the wall clock.
    let slack_ns = 60_000_000_000;
    for timestamp_ns in &timestamps {
        assert!(
            (before_ns - slack_ns..=after_ns + slack_ns).contains(timestamp_ns),
            "GPU telemetry timestamp_ns {timestamp_ns} is not a UTC epoch reading within the \
             run window [{before_ns}, {after_ns}]"
        );
    }
}
