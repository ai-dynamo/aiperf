// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Preparation remains useful without runtime construction or transport bindings.

use super::*;
use aiperf_core::model::metrics::Phase as MetricsPhase;
use aiperf_workloads::scheduled_phase::policy::metrics_phase;
use serde_json::json;

#[test]
fn preparation_converts_phase_kind_and_ordinal_without_runtime() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(json!([
        {"name": "warm", "type": "concurrency", "concurrency": 1,
         "kind": "warmup", "exclude_from_results": true},
        {"name": "measured", "type": "constant", "rate": 2.0,
         "requests": 3, "exclude_from_results": false}
    ]))
    .unwrap();
    assert_eq!(metrics_phase(&phases[0]).unwrap(), MetricsPhase::Warmup);
    assert_eq!(metrics_phase(&phases[1]).unwrap(), MetricsPhase::Profiling);
    assert_eq!(
        credit_phase(&phases[0]),
        aiperf_core::model::exchange::credit::CreditPhase::Warmup
    );
    let configured = phase_config(&phases[1], false).unwrap();
    assert_eq!(configured.kind, PhaseKind::Profiling);
}

#[test]
fn preparation_rejects_nonfinite_or_unrepresentable_slice_durations() {
    assert_eq!(
        resolve_slice_duration_ns(Some(0.25), "duration").unwrap(),
        Some(250_000_000)
    );
    assert_eq!(resolve_slice_duration_ns(None, "duration").unwrap(), None);
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY, i64::MAX as f64] {
        assert!(resolve_slice_duration_ns(Some(value), "duration").is_err());
    }
}

#[test]
fn preparation_path_policy_keeps_parent_components_out() {
    let root = Path::new("artifacts");
    assert_eq!(
        artifact_path(root, Path::new("phase/report.json"), "report").unwrap(),
        root.join("phase/report.json")
    );
    for path in ["", "../report.json", "phase/../report.json"] {
        assert!(artifact_path(root, Path::new(path), "report").is_err());
    }
}
