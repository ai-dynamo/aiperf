// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One results-sidecar port, from the operator's resolved setting through the
//! rendered controller Pod to the CLI dialer.
//!
//! The JobSet renders `AIPERF_RESULTS_SIDECAR_PORT` and the `results`
//! container port from `ports.results_sidecar`; the sidecar role binds that
//! same value. The CLI's pod-backed result retrieval must therefore read the
//! port the Pod declares instead of a literal, or an override leaves result
//! downloads dialing a port nothing listens on.

use aiperf_kube::operator::objects::{AIPerfJobSetSpec, ManifestEnvironment};
use k8s_openapi::api::core::v1::Pod;
use serde_json::Value;

/// Render the controller Pod the operator would create for `results_sidecar`.
fn rendered_controller_pod(results_sidecar: i64) -> Pod {
    let mut environment = ManifestEnvironment::default();
    environment.ports.results_sidecar = results_sidecar;
    let spec = AIPerfJobSetSpec::for_job("bench", "bench", "uid", "img:1", environment);
    let manifest = spec.to_k8s_manifest().expect("valid JobSet manifest");
    let controller = manifest["spec"]["replicatedJobs"]
        .as_array()
        .expect("replicated jobs")
        .iter()
        .find(|job| job["name"] == "controller")
        .expect("controller job");
    let template: Value = controller["template"]["spec"]["template"].clone();
    serde_json::from_value(template).expect("controller pod template")
}

#[test]
fn results_port_flows_from_the_operator_setting_to_the_dialer() {
    let pod = rendered_controller_pod(9191);
    assert_eq!(
        aiperf_kube::client::results_sidecar_port(&pod),
        9191,
        "the dialer must read the port the operator rendered, not a literal"
    );
}

#[test]
fn the_default_setting_and_the_dialer_fallback_agree() {
    let default = ManifestEnvironment::default().ports.results_sidecar;
    let pod = rendered_controller_pod(default);
    assert_eq!(aiperf_kube::client::results_sidecar_port(&pod), 9091);
    // The dialer's fallback for a Pod that declares no results port must be
    // the same default the operator resolves, so the two cannot drift.
    let port_less = Pod::default();
    assert_eq!(
        aiperf_kube::client::results_sidecar_port(&port_less),
        u16::try_from(default).expect("the default is a TCP port"),
        "the dialer fallback must match the operator's default"
    );
}
