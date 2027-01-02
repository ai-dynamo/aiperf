// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Offline submission and multi-group credential manifest controls.

use aiperf_kube::operator::objects::{jobset::AIPerfJobSetSpec, placement::PodTemplateConfig};
use serde_json::{Value, json};

#[test]
fn expired_url_submission_fails_before_cluster_contact_or_job_replacement() {
    let document = json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob","metadata":{"name":"expired"},"spec":{"benchmark":{"dataset":{"type":"file","path":"https://must-not-contact.invalid/data?sig=private-canary&Expires=1"}}}});
    let error = aiperf_kube::client::submit(document, Some("bench"), true)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Remote Datasets") && error.contains("expired"),
        "{error}"
    );
    assert!(error.contains("AIPERF_INJECTED_DATASET_URLS"));
    assert!(!error.contains("private-canary"));
    assert!(!error.contains("must-not-contact.invalid"));
}

#[test]
fn role_environments_share_credentials_but_confine_dataset_urls_to_controller() {
    let names = [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "HF_TOKEN",
        "AIPERF_INJECTED_DATASET_URLS",
        "AIPERF_INJECTED_SECRET_SLOTS",
    ];
    let authored: Vec<Value> = names.iter().map(|name| json!({"name":name,"valueFrom":{"secretKeyRef":{"name":"remote-auth","key":name}}})).collect();
    for worker_groups in [1, 3] {
        let mut spec = AIPerfJobSetSpec::for_job("bench", "ns", "uid", "img:1", Default::default());
        spec.remote_dataset = true;
        spec.worker_replicas = worker_groups;
        spec.pod_template = PodTemplateConfig::from_value(&json!({"env":authored}));
        let manifest = spec.to_k8s_manifest().expect("valid credential JobSet");
        let jobs = manifest["spec"]["replicatedJobs"]
            .as_array()
            .expect("replicated jobs");
        assert_eq!(jobs.len(), 2);
        for (index, job_name, role, replicas) in [
            (0, "controller", "controller", 1),
            (1, "workers", "worker-group", worker_groups),
        ] {
            let job = &jobs[index];
            assert_eq!(job["name"], job_name);
            assert_eq!(job["replicas"], replicas);
            let pod = &job["template"]["spec"]["template"]["spec"];
            let containers = pod["containers"].as_array().expect("containers");
            assert_eq!(containers[0]["name"], role);
            if job_name == "controller" {
                assert_eq!(containers.len(), 2);
                assert_eq!(containers[1]["name"], "results-sidecar");
            } else {
                assert_eq!(containers.len(), 1);
            }
            let env = containers[0]["env"].as_array().expect("workload env");
            let cache: Vec<_> = env
                .iter()
                .filter(|entry| entry["name"] == "AIPERF_DATASET_REMOTE_CACHE_DIR")
                .collect();
            assert_eq!(
                cache,
                vec![
                    &json!({"name":"AIPERF_DATASET_REMOTE_CACHE_DIR","value":"/run/aiperf/remote-cache"})
                ]
            );
            for entry in &authored {
                let selected: Vec<_> = env
                    .iter()
                    .filter(|candidate| candidate["name"] == entry["name"])
                    .collect();
                // Only the controller acquires remote datasets. Every worker
                // replica still needs AWS signing and gated-tokenizer tokens,
                // but consumes landed dataset bytes, not private URL/slot transport.
                let dataset_only = matches!(
                    entry["name"].as_str(),
                    Some("AIPERF_INJECTED_DATASET_URLS" | "AIPERF_INJECTED_SECRET_SLOTS")
                );
                if job_name == "controller" || !dataset_only {
                    assert_eq!(
                        selected,
                        vec![entry],
                        "{role} must retain the Secret reference"
                    );
                    assert!(selected[0].get("value").is_none());
                } else {
                    assert!(
                        selected.is_empty(),
                        "dataset transport must stay controller-only"
                    );
                }
            }
            // Results and framework init containers are not acquirers and must
            // not inherit the workload's authored credential environment.
            let init = pod["initContainers"]
                .as_array()
                .expect("framework init containers");
            assert!(!init.is_empty());
            for container in containers.iter().skip(1).chain(init) {
                let env = container
                    .get("env")
                    .and_then(Value::as_array)
                    .map_or(&[][..], Vec::as_slice);
                assert!(
                    env.iter()
                        .all(|entry| !names.iter().any(|name| entry["name"] == *name))
                );
            }
        }
    }
}

#[test]
fn native_preflight_dataset_failure_is_reported_once_without_a_manager_topology() {
    let message = "Pre-flight failed: Remote Datasets: expired URL";
    let status = json!({"error":message,"conditions":[{"type":"DatasetReady","status":"False","reason":"RemoteDatasetPreflightFailed","message":message}]});
    let findings = aiperf_kube::client::benchmark_diagnosis::diagnose_job_failure(&status);
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].id, "dataset_unavailable");
    assert!(!findings[0].impact.contains("dataset-manager"));
    assert!(findings[0].impact.contains("preflight"));
}
