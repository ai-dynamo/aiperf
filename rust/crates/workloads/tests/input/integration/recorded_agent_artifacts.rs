// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract tests for controller-owned recorded-agent replay artifacts.

use std::fs;

use aiperf_workloads::graph::replay::{
    ReplayArtifactPaths, ReplayTraceSupplement, TraceTerminalReason, write_replay_artifacts,
};
use aiperf_workloads::graph::supplement::{TraceCallMeasurement, TraceToolMeasurement};

#[test]
fn tool_time_schema_excludes_failed_trace_and_reports_mixed_backend() {
    let output = tempfile::tempdir().expect("temporary output directory");
    let tool_time_path = output.path().join("tool-time.json");
    let trace_summary_path = output.path().join("trace-summary.json");

    write_replay_artifacts(
        &ReplayArtifactPaths {
            tool_time_path: Some(tool_time_path.clone()),
            trace_summary_path: Some(trace_summary_path),
            metrics_json_path: None,
            metrics_csv_path: None,
            backend_metadata_path: None,
        },
        &[
            ReplayTraceSupplement {
                trace_id: "successful".into(),
                trajectory_id: "trajectory-successful".into(),
                worker_id: 0,
                completed: true,
                terminal_reason: TraceTerminalReason::Exhausted,
                failure_cause: None,
                calls: vec![TraceCallMeasurement::completed("successful", 0)],
                tools: vec![
                    TraceToolMeasurement::new(0.2, "local").with_call_index(0),
                    TraceToolMeasurement::new(0.4, "docker:pinch:latest").with_call_index(1),
                ],
                trace_wall_ms: 1_000.0,
                warmup: None,
            },
            ReplayTraceSupplement {
                trace_id: "failed".into(),
                trajectory_id: "trajectory-failed".into(),
                worker_id: 1,
                completed: false,
                terminal_reason: TraceTerminalReason::Exhausted,
                failure_cause: None,
                calls: vec![TraceCallMeasurement::completed("failed", 0)],
                tools: vec![TraceToolMeasurement::new(99.0, "local")],
                trace_wall_ms: 99_000.0,
                warmup: None,
            },
        ],
    )
    .expect("controller writes strict artifacts");

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(tool_time_path).expect("tool-time artifact exists"))
            .expect("strict JSON");
    assert_eq!(
        artifact,
        serde_json::json!({
            "command_count": 2,
            "measured_command_count": 2,
            "trace_count": 1,
            "backend": "mixed",
            "total_s": 0.6,
            "mean_s": 0.3,
            "median_s": 0.3,
            "max_s": 0.4,
            "durations_s": [0.2, 0.4],
            "commands": [
                {
                    "call_index": 0,
                    "duration_s": 0.2,
                    "disposition": "execute",
                    "is_synthetic_observation": false,
                    "diverged": false
                },
                {
                    "call_index": 1,
                    "duration_s": 0.4,
                    "disposition": "execute",
                    "is_synthetic_observation": false,
                    "diverged": false
                }
            ]
        })
    );
}

#[test]
fn strict_writer_rejects_nonfinite_overflow_and_unknown_backend_before_json() {
    let output = tempfile::tempdir().expect("temporary output directory");
    let path = output.path().join("tool-time.json");
    let paths = ReplayArtifactPaths {
        tool_time_path: Some(path.clone()),
        ..ReplayArtifactPaths::default()
    };
    for tool in [
        TraceToolMeasurement::new(f64::NAN, "local"),
        TraceToolMeasurement::new(f64::MAX, "local"),
        TraceToolMeasurement::new(1.0, "remote"),
    ] {
        let trace = ReplayTraceSupplement {
            trace_id: "strict".into(),
            trajectory_id: "trajectory-strict".into(),
            worker_id: 0,
            completed: true,
            terminal_reason: TraceTerminalReason::Exhausted,
            failure_cause: None,
            calls: Vec::new(),
            tools: vec![tool.clone().with_call_index(0), tool.with_call_index(1)],
            trace_wall_ms: 1.0,
            warmup: None,
        };
        assert!(write_replay_artifacts(&paths, &[trace]).is_err());
        assert!(
            !path.exists(),
            "strict failure must not serialize JSON null"
        );
    }
}

#[test]
fn backend_metadata_reports_sorted_concrete_backends_from_successful_traces() {
    let output = tempfile::tempdir().expect("temporary output directory");
    let path = output.path().join("backend-metadata.json");
    write_replay_artifacts(
        &ReplayArtifactPaths {
            backend_metadata_path: Some(path.clone()),
            ..ReplayArtifactPaths::default()
        },
        &[ReplayTraceSupplement {
            trace_id: "successful".into(),
            trajectory_id: "trajectory-successful".into(),
            worker_id: 0,
            completed: true,
            terminal_reason: TraceTerminalReason::Exhausted,
            failure_cause: None,
            calls: Vec::new(),
            tools: vec![
                TraceToolMeasurement::new(0.2, "local").with_call_index(0),
                TraceToolMeasurement::new(0.4, "docker:pinch:latest").with_call_index(1),
            ],
            trace_wall_ms: 1_000.0,
            warmup: None,
        }],
    )
    .expect("controller writes resolved backend metadata");

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(path).expect("backend metadata artifact exists"))
            .expect("strict JSON");
    assert_eq!(
        artifact,
        serde_json::json!({
            "schema_version": 1,
            "backend": "mixed",
            "backends": ["docker:pinch:latest", "local"],
            "trace_count": 1,
            "command_count": 2
        })
    );
}

#[test]
fn backend_metadata_writes_a_deterministic_empty_schema_when_no_successful_tools_exist() {
    let output = tempfile::tempdir().expect("temporary output directory");
    let path = output.path().join("backend-metadata.json");
    write_replay_artifacts(
        &ReplayArtifactPaths {
            backend_metadata_path: Some(path.clone()),
            ..ReplayArtifactPaths::default()
        },
        &[ReplayTraceSupplement {
            trace_id: "failed".into(),
            trajectory_id: "trajectory-failed".into(),
            worker_id: 0,
            completed: false,
            terminal_reason: TraceTerminalReason::Exhausted,
            failure_cause: None,
            calls: Vec::new(),
            tools: vec![TraceToolMeasurement::new(0.2, "local").with_call_index(0)],
            trace_wall_ms: 1_000.0,
            warmup: None,
        }],
    )
    .expect("controller writes deterministic empty backend metadata");

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(path).expect("backend metadata artifact exists"))
            .expect("strict JSON");
    assert_eq!(
        artifact,
        serde_json::json!({
            "schema_version": 1,
            "backend": "none",
            "backends": [],
            "trace_count": 0,
            "command_count": 0
        })
    );
}
