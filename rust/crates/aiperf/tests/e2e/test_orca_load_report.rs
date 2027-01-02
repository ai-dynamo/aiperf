// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-profile coverage for ORCA endpoint-load-metrics response headers.

use crate::common;
use common::*;

use serde_json::json;

const REQUESTS: usize = 2;
const TEXT_HEADER: &str =
    "TEXT cpu_utilization=0.25, rps_fractional=12.5, named_metrics.kv_cache=0.5";
const JSON_HEADER: &str =
    r#"JSON {"cpuUtilization":0.25,"rpsFractional":12.5,"namedMetrics":{"kv_cache":0.5}}"#;

async fn harness(orca_load_header: Option<&str>) -> AIPerfHarness {
    let config = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        orca_load_header: orca_load_header.map(str::to_string),
        ..Default::default()
    };
    AIPerfHarness::new_with(config).await
}

fn run_case(h: &AIPerfHarness) -> RunResult {
    h.run(&format!(
        "--model test-model --url {} --endpoint-type chat --streaming \
         --request-count {REQUESTS} --concurrency 1 \
         --workers-max 1 --export-level raw --ui simple --tokenizer builtin",
        h.mock.url
    ))
}

#[tokio::test]
async fn text_dialect_load_report_flows_through_every_record() {
    let h = harness(Some(TEXT_HEADER)).await;
    let result = run_case(&h);
    assert!(
        result.success(),
        "aiperf profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), REQUESTS);
    for record in &records {
        let report = &record["load_report"];
        assert_eq!(report["raw"], TEXT_HEADER);
        assert_eq!(report["cpu_utilization"], 0.25);
        assert_eq!(report["rps_fractional"], 12.5);
        assert_eq!(report["named_metrics"], json!({"kv_cache": 0.5}));
    }
}

#[tokio::test]
async fn json_dialect_load_report_decodes_proto3_camel_case() {
    let h = harness(Some(JSON_HEADER)).await;
    let result = run_case(&h);
    assert!(
        result.success(),
        "aiperf profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), REQUESTS);
    for record in &records {
        let report = &record["load_report"];
        assert_eq!(report["raw"], JSON_HEADER);
        assert_eq!(report["cpu_utilization"], 0.25);
        assert_eq!(report["rps_fractional"], 12.5);
        assert_eq!(report["named_metrics"], json!({"kv_cache": 0.5}));
    }
}

#[tokio::test]
async fn default_mock_omits_load_report_on_every_record() {
    let h = harness(None).await;
    let result = run_case(&h);
    assert!(
        result.success(),
        "aiperf profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), REQUESTS);
    for record in &records {
        assert!(
            record.get("load_report").is_none() || record["load_report"].is_null(),
            "unexpected load_report: {:?}",
            record.get("load_report")
        );
    }
}
