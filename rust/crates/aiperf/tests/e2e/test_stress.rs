// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

const UI: &str = "simple";

#[tokio::test]
async fn test_high_concurrency_multimodal() {
    let h = AIPerfHarness::new().await;
    let dcgm = h.mock.dcgm_urls().join(" ");
    let r = h.run_timeout(
        &format!(
            "--model mistralai/Mixtral-8x7B-Instruct-v0.1 --url {} \
             --gpu-telemetry {dcgm} --endpoint-type chat --streaming \
             --warmup-request-count 100 --request-count 1000 --concurrency 1000 \
             --request-rate 1000 --image-width-mean 64 --image-height-mean 64 \
             --workers-max 5 --record-processors 5 --ui {UI}",
            h.mock.url
        ),
        600,
    );
    // Busy hosts may cancel a few in-flight requests during shutdown; a loaded
    // CI runner (AIPERF_E2E_DEADLINE_SCALE > 1) cancels proportionally more.
    let count = r.artifacts.request_count();
    let minimum = 1000.0 - 5.0 * f64::from(deadline_scale());
    assert!(
        count >= minimum,
        "Expected >={minimum} requests, got {count}"
    );
    assert_streaming_arrival_metrics_present(&r.artifacts);
}

#[tokio::test]
async fn test_high_worker_count_streaming() {
    if cfg!(target_os = "windows") {
        return;
    }

    let h = AIPerfHarness::new().await;
    let dcgm = h.mock.dcgm_urls().join(" ");
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --gpu-telemetry {dcgm} \
             --endpoint-type chat --concurrency 2000 --request-count 4000 \
             --osl 50 --workers-max 100 --streaming --export-level raw --ui {UI}",
            h.mock.url
        ),
        600,
    );
    assert!(
        r.success(),
        "high worker profile subprocess failed (exit {}):\nstderr:\n{}",
        r.exit_code,
        r.stderr
    );
    // A loaded CI runner fails a few requests. The shortfall is errored
    // requests, not lost records: every captured record is written to the raw
    // lane, and the missing successes carry `error` (`request_count.avg`
    // counts successes only).
    let count = r.artifacts.request_count();
    let minimum = 4000.0 - 20.0 * f64::from(deadline_scale());
    assert!(
        count >= minimum,
        "Expected >={minimum} successful requests, got {count}"
    );
    let raw_records = r.artifacts.raw_records();
    // Every issued request must leave a record: a shortfall here is a
    // lost-record defect, not load noise, so this check stays exact.
    assert_eq!(raw_records.len(), 4000);
    // Bound the failures instead of demanding zero: fd exhaustion (the
    // condition this guard exists for) fails requests by the hundreds, not
    // in single-digit percentages.
    let errors = raw_records
        .iter()
        .filter(|record| record.pointer("/error").is_some())
        .count();
    let error_budget = (20.0 * f64::from(deadline_scale())) as usize;
    assert!(
        errors <= error_budget,
        "high worker count must not exhaust the process file-descriptor limit: \
         {errors} of {} requests errored (budget {error_budget})",
        raw_records.len()
    );
    assert_streaming_arrival_metrics_present(&r.artifacts);
}
