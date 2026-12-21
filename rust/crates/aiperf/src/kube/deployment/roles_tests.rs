// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Role bootstrap admission and observation-gate proofs.

use super::*;
use crate::kube::deployment::contracts::{
    allocation::{AllocationSlot, SLOT_SCHEMA},
    deployment::{AIPerfEval, BOOTSTRAP_SCHEMA, EvalRole},
};
use serde_json::json;

fn bootstrap() -> EvalBootstrap {
    let resource = AIPerfEval::decode(include_bytes!(
        "../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    let slot: AllocationSlot = serde_json::from_value(json!({
        "schema":SLOT_SCHEMA,"name":"fixture-slot",
        "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
        "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
        "pvc":resource.spec.storage.pvc,
        "controllerServiceAccount":"fixture-controller",
        "leaseName":"fixture-lease","progressName":"fixture-progress",
        "controllerImage":resource.spec.runtime.helper.image,"helper":resource.spec.runtime.helper,
        "taskCapacity":resource.spec.execution.task_capacity,"credentials":resource.spec.credentials,
        "results":{"url":"https://fixture-results.svc","audience":"fixture-results"}
    })).unwrap();
    let mut spec = resource.spec;
    // Projected bootstrap tests use the ordinary, non-DinD controller baseline.
    spec.runtime.dind_image = None;
    spec.runtime.slot.sha256 = slot.digest().unwrap();
    EvalBootstrap {
        schema: BOOTSTRAP_SCHEMA.into(),
        role: EvalRole::Controller,
        submission_namespace: "fixture-submission".into(),
        eval: ObjectIdentity {
            name: "fixture-eval".into(),
            uid: "fixture-eval-uid".into(),
        },
        spec_sha256: spec.semantic_digest().unwrap(),
        writer_epoch: 1,
        resume_epoch: 0,
        spec,
        slot,
    }
}

#[test]
fn bootstrap_reads_the_real_projected_link_shape_without_host_fallback() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("..revision")).unwrap();
    let expected = bootstrap();
    std::fs::write(
        root.path().join("..revision/bootstrap.json"),
        serde_json::to_vec(&expected).unwrap(),
    )
    .unwrap();
    symlink("..revision", root.path().join("..data")).unwrap();
    symlink("..data/bootstrap.json", root.path().join("bootstrap.json")).unwrap();
    assert_eq!(
        read_bootstrap(&root.path().join("bootstrap.json")).unwrap(),
        expected
    );
    assert!(read_bootstrap(&root.path().join("missing.json")).is_err());
}

#[test]
fn bootstrap_refusals_discard_untrusted_document_diagnostics() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("bootstrap.json");
    let mut wire = serde_json::to_value(bootstrap()).unwrap();
    wire["private-document-canary"] = json!("private-value-canary");
    std::fs::write(&path, serde_json::to_vec(&wire).unwrap()).unwrap();
    let error = read_bootstrap(&path).unwrap_err();
    assert!(!format!("{error:?}").contains("canary"));
    assert!(std::error::Error::source(&error).is_none());
    let oversized = std::fs::File::create(&path).unwrap();
    oversized.set_len(MAX_BOOTSTRAP_BYTES + 1).unwrap();
    assert!(read_bootstrap(&path).is_err());
}

#[test]
fn explicit_api_config_must_match_the_admitted_control_namespace() {
    let bootstrap = bootstrap();
    let mut config = kube::Config::new("https://127.0.0.1:1".parse().unwrap());
    assert!(validate_namespace(&config, &bootstrap).is_err());
    config.default_namespace = bootstrap.slot.control_namespace.name.clone();
    validate_namespace(&config, &bootstrap).unwrap();
    config.accept_invalid_certs = true;
    assert!(validate_namespace(&config, &bootstrap).is_err());
    config.accept_invalid_certs = false;
    config.proxy_url = Some("http://127.0.0.1:9".parse().unwrap());
    assert!(validate_namespace(&config, &bootstrap).is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn the_observation_bridge_requires_the_gate_environment() {
    const TEST: &str = concat!(
        module_path!(),
        "::the_observation_bridge_requires_the_gate_environment"
    );
    if crate::kube::deployment::isolation::ran_in_child(
        TEST,
        &[(crate::kube::deployment::results::OBSERVE_ENABLED_ENV, None)],
    ) {
        return;
    }
    // In the child (gate absent): the bridge is never constructed, so no
    // token read, queue, or POST can follow — the gate fails closed.
    assert!(!super::observation_push_enabled());
    assert!(observation_bridge_for_test(&bootstrap()).is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn the_observation_bridge_constructs_with_the_gate_on() {
    const TEST: &str = concat!(
        module_path!(),
        "::the_observation_bridge_constructs_with_the_gate_on"
    );
    if crate::kube::deployment::isolation::ran_in_child(
        TEST,
        &[(
            crate::kube::deployment::results::OBSERVE_ENABLED_ENV,
            Some("1"),
        )],
    ) {
        return;
    }
    assert!(super::observation_push_enabled());
    assert!(observation_bridge_for_test(&bootstrap()).is_some());
}

/// The bridge constructor for the gate tests: the mint source's custody is
/// adopted lazily at the first mint, which these tests never perform, so a
/// never-created root is fine.
#[cfg(target_os = "linux")]
fn observation_bridge_for_test(
    bootstrap: &EvalBootstrap,
) -> Option<Rc<crate::kube::deployment::observe_bridge::ObservationBridge>> {
    let root = std::path::PathBuf::from("/nonexistent-evaldash-test-run");
    let admission = Arc::new(
        aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&root)
            .expect("the admission binds without creating"),
    );
    super::observation_bridge(bootstrap, &admission, &root)
}
