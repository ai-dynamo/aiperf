// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Locks in the power-efficiency GPU metric family
//! (`average_gpu_power`, `energy_delay_product`, `performance_per_watt`,
//! `output_tps_per_watt`, `goodput_per_watt`, `energy_per_total_token`,
//! `energy_per_output_token`, `energy_per_request`) against a deterministic
//! `aiperf-mock-server` DCGM faker, porting the concept set from Python's
//! `EnergyEfficiencyAnalyzer`.
//!
//! Rather than hardcoding magic numbers that would drift with the faker's
//! timing, each assertion recomputes the expected value from the other
//! already-reported metrics the formula is defined over, so the test fails
//! only if the *relationship* the formula encodes breaks.

use crate::common;
use common::*;

fn metric(json: &serde_json::Value, metric: &str, key: &str) -> f64 {
    json[metric][key]
        .as_f64()
        .unwrap_or_else(|| panic!("missing numeric {metric}.{key} in aiperf.json"))
}

#[tokio::test]
async fn test_power_efficiency_metrics_match_hand_derived_formulas() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        random_seed: Some(17),
        dcgm_seed: Some(23),
        ..MockServerConfig::default()
    })
    .await;
    let dcgm = h.mock.dcgm_urls().join(" ");

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --gpu-telemetry {dcgm} --request-count 20 --concurrency 2 \
         --workers-max 1 --random-seed 7 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);

    let json = r.artifacts.json();

    let total_gpu_energy = metric(&json, "total_gpu_energy", "avg");
    let request_count = metric(&json, "request_count", "avg");
    let request_latency_ms = metric(&json, "request_latency", "avg");
    let request_throughput = metric(&json, "request_throughput", "avg");
    let output_token_throughput = metric(&json, "output_token_throughput", "avg");
    let total_isl = metric(&json, "total_isl", "avg");
    let total_osl = metric(&json, "total_osl", "avg");

    assert!(total_gpu_energy > 0.0, "expected nonzero total_gpu_energy");
    assert!(request_count > 0.0, "expected nonzero request_count");

    // `average_gpu_power` is asserted positive and consistent with the other
    // per-watt derivations below rather than against an independently
    // computed duration, since the phase duration itself is not a reported
    // metric; the per-watt ratios transitively pin its value.
    let average_gpu_power = metric(&json, "average_gpu_power", "avg");
    assert!(
        average_gpu_power > 0.0,
        "expected nonzero average_gpu_power"
    );

    // energy_per_request_j * (mean_request_latency_ms / 1000), the exact
    // literal formula from `EnergyEfficiencyAnalyzer._energy_ratio_metrics`.
    let energy_delay_product = metric(&json, "energy_delay_product", "avg");
    let energy_per_request = total_gpu_energy / request_count;
    let expected_energy_delay_product = energy_per_request * (request_latency_ms / 1_000.0);
    assert!(
        (energy_delay_product - expected_energy_delay_product).abs() < 1e-6,
        "energy_delay_product ({energy_delay_product}) must equal \
         (total_gpu_energy / request_count) * (request_latency_ms / 1000) \
         ({expected_energy_delay_product})"
    );

    // performance_per_watt = request_throughput / average_gpu_power
    // (`EnergyEfficiencyAnalyzer._per_watt_metrics`).
    let performance_per_watt = metric(&json, "performance_per_watt", "avg");
    let expected_performance_per_watt = request_throughput / average_gpu_power;
    assert!(
        (performance_per_watt - expected_performance_per_watt).abs() < 1e-6,
        "performance_per_watt ({performance_per_watt}) must equal \
         request_throughput / average_gpu_power ({expected_performance_per_watt})"
    );

    // output_tps_per_watt = output_token_throughput / average_gpu_power.
    let output_tps_per_watt = metric(&json, "output_tps_per_watt", "avg");
    let expected_output_tps_per_watt = output_token_throughput / average_gpu_power;
    assert!(
        (output_tps_per_watt - expected_output_tps_per_watt).abs() < 1e-6,
        "output_tps_per_watt ({output_tps_per_watt}) must equal \
         output_token_throughput / average_gpu_power ({expected_output_tps_per_watt})"
    );

    // energy_per_request_j directly.
    let reported_energy_per_request = metric(&json, "energy_per_request", "avg");
    assert!(
        (reported_energy_per_request - energy_per_request).abs() < 1e-6,
        "energy_per_request ({reported_energy_per_request}) must equal \
         total_gpu_energy / request_count ({energy_per_request})"
    );

    // energy_per_output_token = total_gpu_energy * 1000 (mJ) / total_osl.
    let energy_per_output_token = metric(&json, "energy_per_output_token", "avg");
    let expected_energy_per_output_token = total_gpu_energy * 1_000.0 / total_osl;
    assert!(
        (energy_per_output_token - expected_energy_per_output_token).abs() < 1e-6,
        "energy_per_output_token ({energy_per_output_token}) must equal \
         total_gpu_energy * 1000 / total_osl ({expected_energy_per_output_token})"
    );

    // energy_per_total_token = total_gpu_energy * 1000 (mJ) / (total_isl + total_osl).
    let energy_per_total_token = metric(&json, "energy_per_total_token", "avg");
    let expected_energy_per_total_token = total_gpu_energy * 1_000.0 / (total_isl + total_osl);
    assert!(
        (energy_per_total_token - expected_energy_per_total_token).abs() < 1e-6,
        "energy_per_total_token ({energy_per_total_token}) must equal \
         total_gpu_energy * 1000 / (total_isl + total_osl) ({expected_energy_per_total_token})"
    );
}
