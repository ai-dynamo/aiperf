// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production-codec round trips for the GPU telemetry status on the
//! positional MessagePack partition wire.
//!
//! The positional wire makes a skipped field fatal: a skipped value shifts every
//! later field into the wrong slot. The original five fields therefore retain
//! their positions, including an explicitly encoded `reason=None`, and the
//! implicit-default metadata is appended with defaults so shorter arrays can end
//! after `failures` or `reason`. The struct note at
//! `aiperf_core::model::report::report_output`'s `ReportGpuTelemetryStatus`
//! carries the discipline. These tests drive the production codec with both
//! shapes on both partition types and decode shorter positional payloads.

use aiperf_core::model::metrics::storage::MetricsStorageMode;
use aiperf_core::model::report::report_output::ReportGpuTelemetryFailure;
use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;
use aiperf_engine::distributed::shard::{ColumnStorePartition, RecordsShardPartition};
use aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState;
use aiperf_results::metrics::store::ColumnStore;

fn wire(status: ReportGpuTelemetryStatus) -> GpuTelemetryWireState {
    let mut wire = GpuTelemetryWireState::default();
    wire.set_status(status);
    wire
}

/// The success shape `aiperf_engine::capture::gpu_telemetry` produces when any
/// source is reachable: enabled=true, reason=None.
fn reachable_status() -> ReportGpuTelemetryStatus {
    ReportGpuTelemetryStatus {
        enabled: true,
        reason: None,
        endpoints_configured: vec!["http://127.0.0.1:9400/metrics".to_string()],
        endpoints_reachable: vec!["http://127.0.0.1:9400/metrics".to_string()],
        failures: Vec::new(),
        implicit_dcgm_endpoints: vec!["http://127.0.0.1:9400/metrics".to_string()],
        implicit_dcgm_unreachable: Vec::new(),
    }
}

/// The failure shape: enabled=false, reason=Some(..) — nothing skips.
fn unreachable_status() -> ReportGpuTelemetryStatus {
    ReportGpuTelemetryStatus {
        enabled: false,
        reason: Some("no telemetry sources reachable".to_string()),
        endpoints_configured: vec!["http://127.0.0.1:9400/metrics".to_string()],
        endpoints_reachable: Vec::new(),
        failures: vec![ReportGpuTelemetryFailure::once(
            "http://127.0.0.1:9400/metrics",
            "baseline",
            "transport_failed",
        )],
        implicit_dcgm_endpoints: Vec::new(),
        implicit_dcgm_unreachable: Vec::new(),
    }
}

#[test]
fn unreachable_gpu_status_round_trips_records_partition() {
    let wire = wire(unreachable_status());
    let partition = RecordsShardPartition::new(0, Vec::new()).with_gpu_telemetry(wire.clone());
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = RecordsShardPartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(decoded.gpu_telemetry(), &wire);
}

#[test]
fn reachable_gpu_status_round_trips_records_partition() {
    let wire = wire(reachable_status());
    let partition = RecordsShardPartition::new(0, Vec::new()).with_gpu_telemetry(wire.clone());
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = RecordsShardPartition::from_bytes(&bytes)
        .expect("a reachable GPU source's status must survive the partition codec");
    assert_eq!(decoded.gpu_telemetry(), &wire);
}

#[test]
fn reachable_gpu_status_round_trips_column_store_partition() {
    let wire = wire(reachable_status());
    let partition = ColumnStorePartition::from_store(
        0,
        ColumnStore::with_storage_mode(MetricsStorageMode::Exact),
    )
    .with_gpu_telemetry(wire.clone());
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = ColumnStorePartition::from_bytes(&bytes)
        .expect("a reachable GPU source's status must survive the partition codec");
    assert_eq!(decoded.gpu_telemetry(), &wire);
}

#[test]
fn reachable_gpu_status_positional_round_trip() {
    let status = reachable_status();
    let bytes = rmp_serde::to_vec(&status).expect("positional encode");
    let decoded: ReportGpuTelemetryStatus =
        rmp_serde::from_slice(&bytes).expect("positional decode");
    assert_eq!(decoded, status);

    let json = serde_json::to_value(&status).expect("JSON encode");
    assert!(json.get("reason").is_none());
    assert!(json.get("implicit_dcgm_unreachable").is_none());
    assert_eq!(
        json["implicit_dcgm_endpoints"].as_array().map(Vec::len),
        Some(1)
    );
}

#[test]
fn unreachable_gpu_status_positional_round_trip() {
    let status = unreachable_status();
    let bytes = rmp_serde::to_vec(&status).expect("positional encode");
    let decoded: ReportGpuTelemetryStatus =
        rmp_serde::from_slice(&bytes).expect("positional decode");
    assert_eq!(decoded, status);

    let json = serde_json::to_value(&status).expect("JSON encode");
    assert!(json.get("implicit_dcgm_endpoints").is_none());
    assert!(json.get("implicit_dcgm_unreachable").is_none());
    assert_eq!(json["reason"], "no telemetry sources reachable");
}

#[test]
fn gpu_failure_without_trailing_count_decodes_from_positional_messagepack() {
    #[derive(serde::Serialize)]
    struct ShortFailure {
        endpoint: String,
        stage: String,
        reason: String,
    }

    #[derive(serde::Serialize)]
    struct ShortStatus {
        enabled: bool,
        endpoints_configured: Vec<String>,
        endpoints_reachable: Vec<String>,
        failures: Vec<ShortFailure>,
        reason: Option<String>,
    }

    let short = ShortStatus {
        enabled: false,
        endpoints_configured: vec!["http://127.0.0.1:9400/metrics".to_string()],
        endpoints_reachable: Vec::new(),
        failures: vec![ShortFailure {
            endpoint: "http://127.0.0.1:9400/metrics".to_string(),
            stage: "baseline".to_string(),
            reason: "transport_failed".to_string(),
        }],
        reason: Some("no telemetry sources reachable".to_string()),
    };
    let bytes = rmp_serde::to_vec(&short).expect("short positional encode");
    let decoded: ReportGpuTelemetryStatus = rmp_serde::from_slice(&bytes)
        .expect("a short failure without its trailing count must decode");

    assert_eq!(decoded.failures.len(), 1);
    assert_eq!(decoded.failures[0].count, 1);
    assert_eq!(decoded.failures[0].endpoint, short.failures[0].endpoint);
    assert_eq!(decoded.failures[0].stage, short.failures[0].stage);
    assert_eq!(decoded.failures[0].reason, short.failures[0].reason);
}

#[test]
fn gpu_success_without_reason_decodes_from_positional_messagepack() {
    #[derive(serde::Serialize)]
    struct ShortStatus {
        enabled: bool,
        endpoints_configured: Vec<String>,
        endpoints_reachable: Vec<String>,
        failures: Vec<ReportGpuTelemetryFailure>,
    }

    let endpoint = "http://127.0.0.1:9400/metrics".to_string();
    let short = ShortStatus {
        enabled: true,
        endpoints_configured: vec![endpoint.clone()],
        endpoints_reachable: vec![endpoint],
        failures: Vec::new(),
    };
    let bytes = rmp_serde::to_vec(&short).expect("short positional encode");
    let decoded: ReportGpuTelemetryStatus = rmp_serde::from_slice(&bytes)
        .expect("a short success without reason or implicit metadata must decode");

    assert!(decoded.enabled);
    assert_eq!(decoded.reason, None);
    assert!(decoded.implicit_dcgm_endpoints.is_empty());
    assert!(decoded.implicit_dcgm_unreachable.is_empty());
}

/// A failure that repeated within one phase, as the collector retains it for
/// the oracle-shaped `error_summary` (occurrence count) and per-phase
/// `warnings` (phase attribution). Built from JSON so the control names the
/// wire fields without depending on the struct growing them.
fn repeated_phase_failure() -> ReportGpuTelemetryFailure {
    serde_json::from_value(serde_json::json!({
        "endpoint": "http://127.0.0.1:9400/metrics",
        "stage": "cadence",
        "reason": "transport_failed",
        "count": 5,
        "phase_index": 1,
    }))
    .expect("failure with count and phase")
}

#[test]
fn repeated_failure_count_and_phase_survive_the_partition_codec() {
    let status = ReportGpuTelemetryStatus {
        enabled: true,
        reason: None,
        endpoints_configured: vec!["http://127.0.0.1:9400/metrics".to_string()],
        endpoints_reachable: vec!["http://127.0.0.1:9400/metrics".to_string()],
        failures: vec![repeated_phase_failure()],
        implicit_dcgm_endpoints: vec!["http://127.0.0.1:9400/metrics".to_string()],
        implicit_dcgm_unreachable: vec!["http://127.0.0.1:9401/metrics".to_string()],
    };
    let expected = wire(status);
    let partition = RecordsShardPartition::new(0, Vec::new()).with_gpu_telemetry(expected.clone());
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = RecordsShardPartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(decoded.gpu_telemetry(), &expected);
    let failures = serde_json::to_value(
        &decoded
            .gpu_telemetry()
            .status()
            .expect("status survives the codec")
            .failures,
    )
    .expect("failures serialize");
    assert_eq!(
        failures[0]["count"], 5,
        "the occurrence count must cross the worker-group wire: {failures}"
    );
    assert_eq!(
        failures[0]["phase_index"], 1,
        "the phase attribution must cross the worker-group wire: {failures}"
    );

    let partition = ColumnStorePartition::from_store(
        0,
        ColumnStore::with_storage_mode(MetricsStorageMode::Exact),
    )
    .with_gpu_telemetry(expected.clone());
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = ColumnStorePartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(decoded.gpu_telemetry(), &expected);
}
