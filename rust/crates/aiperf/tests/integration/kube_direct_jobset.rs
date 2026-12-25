// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Pins: the direct-mode JobSet manifest must be valid
//! against the JobSet v1alpha2 schema and carry the operator-mode security
//! baseline.
//!
//! Schema evidence (pinned JobSet v0.8.0 CRD, served version v1alpha2):
//! `replicatedJobs[].template` is a JobTemplateSpec whose `spec` is a
//! batch/v1 JobSpec; the JobSpec has NO `containers`, `volumes` or
//! `restartPolicy` properties and REQUIRES `template` (the PodTemplateSpec,
//! whose own `spec.containers` is where containers live). A manifest that
//! emits `template.spec.{restartPolicy,volumes,containers}` and no
//! `template` is therefore refused by the apiserver.

use std::process::{Command, Output};

use serde::Deserialize;

fn direct_dry_run_with_env(extra: &[(&str, &str)]) -> Output {
    direct_dry_run_with_options(extra, &[])
}

fn direct_dry_run_with_options(extra: &[(&str, &str)], extra_args: &[&str]) -> Output {
    direct_dry_run_with_source(extra, extra_args, true)
}

fn direct_dry_run_with_source(
    extra: &[(&str, &str)],
    extra_args: &[&str],
    include_benchmark_flags: bool,
) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "kube",
        "profile",
        "--no-operator",
        "--manifest-dry-run",
        "--image",
        "nvcr.io/nvidia/aiperf:0.13.0",
        "-n",
        "bench",
    ]);
    if include_benchmark_flags {
        command.args(["--model", "m", "--url", "http://127.0.0.1:9"]);
    }
    command
        .args(extra_args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env_remove("KUBECONFIG")
        // Hermetic default path: the ambient developer
        // environment must never leak the JobSet knobs into the default-value
        // assertions; the override pin re-adds them explicitly via `extra`.
        .env_remove("AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT")
        .env_remove("AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT")
        .env_remove("AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS")
        .env("PATH", empty_path.path());
    for (key, value) in extra {
        command.env(key, value);
    }
    command.output().expect("run native aiperf binary")
}

#[test]
fn direct_results_retention_is_wired_only_to_controller_pod() {
    let jobset = direct_jobset_with_env(&[("AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS", "37")]);
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    for job in jobs {
        let pod = &job["template"]["spec"]["template"]["spec"];
        let volumes = pod["volumes"].as_array().unwrap();
        if job["name"] != "controller" {
            assert!(
                volumes
                    .iter()
                    .all(|volume| volume["name"] != "direct-lifecycle")
            );
            continue;
        }
        assert!(
            volumes.iter().any(
                |volume| volume["name"] == "direct-lifecycle" && volume["emptyDir"].is_object()
            )
        );
        for container in pod["containers"].as_array().unwrap() {
            let args = container["args"].as_array().unwrap();
            if container["name"] == "controller" {
                assert!(args.windows(2).any(|pair| pair
                    == [
                        serde_json::json!("--retain-results-seconds"),
                        serde_json::json!("37")
                    ]));
                assert!(args.windows(2).any(|pair| pair
                    == [
                        serde_json::json!("--controller-pod-uid"),
                        serde_json::json!("$(POD_UID)")
                    ]));
                assert!(
                    container["env"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|env| env["name"] == "POD_UID"
                            && env["valueFrom"]["fieldRef"]["fieldPath"] == "metadata.uid")
                );
            } else if container["name"] == "results-server" {
                assert_eq!(args[0], "--kube-direct-results-server");
                assert_eq!(args[1], "/run/aiperf-direct");
                assert!(
                    container["volumeMounts"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|mount| mount["name"] == "direct-lifecycle"
                            && mount["readOnly"] == true)
                );
            }
        }
    }
}

#[test]
fn direct_results_sidecar_exits_on_private_marker() {
    let directory = tempfile::tempdir().unwrap();
    let marker = directory.path().join(".aiperf_direct_results_shutdown");
    std::fs::write(&marker, b"").unwrap();
    let run = || {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("--kube-direct-results-server")
        .arg(directory.path())
        .env("AIPERF_PRIVATE_ROLE_PORT", "0")
        .output()
        .unwrap()
    };
    let output = run();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::write(&marker, b"invalid").unwrap();
    let output = run();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("invalid direct-results lifecycle marker")
    );
}

fn direct_jobset() -> serde_json::Value {
    direct_jobset_with_env(&[])
}

fn direct_jobset_with_env(extra: &[(&str, &str)]) -> serde_json::Value {
    jobset_from_output(direct_dry_run_with_env(extra))
}

fn jobset_from_output(output: Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "direct dry-run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut jobsets: Vec<serde_json::Value> = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|doc| serde_json::Value::deserialize(doc).expect("document is YAML"))
        .filter(|doc| doc.get("kind").and_then(|k| k.as_str()) == Some("JobSet"))
        .collect();
    assert_eq!(jobsets.len(), 1, "exactly one JobSet document expected");
    jobsets.remove(0)
}

/// Parse every document of a successful direct dry-run, returning the JobSet
/// and the run config carried by the ConfigMap.
fn direct_jobset_and_run_config(output: Output) -> (serde_json::Value, serde_json::Value) {
    assert!(
        output.status.success(),
        "direct dry-run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let documents: Vec<serde_json::Value> = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|doc| serde_json::Value::deserialize(doc).expect("document is YAML"))
        .collect();
    let jobset = documents
        .iter()
        .find(|doc| doc["kind"] == "JobSet")
        .expect("JobSet")
        .clone();
    let config_map = documents
        .iter()
        .find(|doc| doc["kind"] == "ConfigMap")
        .expect("ConfigMap");
    let run_config: serde_json::Value = serde_json::from_str(
        config_map["data"]["run_config.json"]
            .as_str()
            .expect("run_config.json"),
    )
    .expect("run config is JSON");
    // The ConfigMap carries the controller projection envelope, not a bare
    // BenchmarkRun.
    let run = run_config["projection"]["run"].clone();
    (jobset, run)
}

/// Bare CLI flags synthesize a complete smoke run before strict Config-v2
/// validation; the controller projection must carry that same dataset and phase.
#[test]
fn direct_jobset_bare_flags_project_the_complete_smoke_run() {
    let (_, run) = direct_jobset_and_run_config(direct_dry_run_with_env(&[]));
    let datasets = run["cfg"]["datasets"]
        .as_array()
        .expect("resolved datasets");
    assert_eq!(datasets.len(), 1);
    assert_eq!(datasets[0]["type"], "synthetic");
    assert_eq!(datasets[0]["prompts"]["isl"]["value"], 8.0);
    assert_eq!(datasets[0]["prompts"]["osl"]["value"], 4.0);
    let phases = run["cfg"]["phases"].as_array().expect("resolved phases");
    assert_eq!(phases.len(), 1);
    assert_eq!(phases[0]["type"], "concurrency");
    assert_eq!(phases[0]["requests"], 1);
    assert_eq!(phases[0]["concurrency"], 1);
}

/// CLI-only defaults must not weaken the authored-file dataset requirement,
/// even when model and URL flags accompany the config file.
#[test]
fn direct_jobset_config_without_dataset_is_rejected_before_manifest_emission() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("missing-dataset.yaml");
    std::fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: m
  endpoint: {url: "http://127.0.0.1:9"}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .unwrap();
    for include_benchmark_flags in [false, true] {
        let output = direct_dry_run_with_source(
            &[],
            &["--config", config.to_str().unwrap()],
            include_benchmark_flags,
        );
        assert!(!output.status.success());
        assert!(
            output.stdout.is_empty(),
            "invalid input must emit no manifests"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("Config-v2 requires exactly one finite dataset"),
            "{stderr}"
        );
    }
}

/// --total-workers is accepted in direct mode and owns the worker
/// topology — the JobSet workers replicas, the worker pods'
/// AIPERF_WORKER_GROUP_COUNT, and the run config's runtime.workers /
/// runtime.worker_groups all agree, so the controller expects exactly the
/// rendered pods.
#[test]
fn direct_jobset_total_workers_drives_a_self_consistent_worker_topology() {
    let worker_topology = |arguments: &[&str]| {
        let (jobset, run_config) =
            direct_jobset_and_run_config(direct_dry_run_with_options(&[], arguments));
        let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
        let workers = jobs.iter().find(|job| job["name"] == "workers").unwrap();
        let replicas = workers["replicas"].as_u64().unwrap();
        let env = workers["template"]["spec"]["template"]["spec"]["containers"][0]["env"]
            .as_array()
            .unwrap();
        let group_count = env
            .iter()
            .find(|entry| entry["name"] == "AIPERF_WORKER_GROUP_COUNT")
            .and_then(|entry| entry["value"].as_str())
            .map(str::to_owned)
            .expect("AIPERF_WORKER_GROUP_COUNT");
        (replicas, group_count, run_config)
    };
    // Twenty workers exceed the workers-per-pod default of ten: two
    // worker-group pods, and the run config's worker_groups matches so the
    // controller waits for both.
    let (replicas, group_count, run_config) = worker_topology(&["--total-workers", "20"]);
    assert_eq!(replicas, 2);
    assert_eq!(group_count, "2");
    assert_eq!(run_config["cfg"]["runtime"]["workers"], 20);
    assert_eq!(run_config["cfg"]["runtime"]["worker_groups"], 2);
    // A small total fits one pod: the flag stamps runtime.workers without
    // scaling the topology.
    let (replicas, group_count, run_config) = worker_topology(&["--total-workers", "5"]);
    assert_eq!(replicas, 1);
    assert_eq!(group_count, "1");
    assert_eq!(run_config["cfg"]["runtime"]["workers"], 5);
    assert_eq!(run_config["cfg"]["runtime"]["worker_groups"], 1);
}

fn assert_pull_references(jobset: &serde_json::Value, names: &[&str]) {
    let expected: Vec<_> = names
        .iter()
        .map(|name| serde_json::json!({"name": name}))
        .collect();
    for job in jobset["spec"]["replicatedJobs"].as_array().unwrap() {
        assert_eq!(
            job["template"]["spec"]["template"]["spec"]["imagePullSecrets"],
            serde_json::json!(expected),
            "{}: pull references cover application and init containers",
            job["name"]
        );
    }
}

fn write_pull_config(path: &std::path::Path, references: serde_json::Value) {
    let document = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": "private-pull", "namespace": "bench"},
        "spec": {
            "schemaVersion": "2.0",
            "podTemplate": {"imagePullSecrets": references},
            "benchmark": {
                "model": "m",
                "endpoint": {"url": "http://127.0.0.1:9"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "requests": 8, "concurrency": 4}
            }
        }
    });
    std::fs::write(path, serde_yaml::to_string(&document).unwrap()).unwrap();
}

#[test]
fn direct_controller_pod_satisfies_the_shared_jobset_selector() {
    let jobset = direct_jobset();
    let controller = jobset["spec"]["replicatedJobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|job| job["name"] == "controller")
        .unwrap();
    let labels = &controller["template"]["spec"]["template"]["metadata"]["labels"];
    assert_eq!(labels["app"], "aiperf");
    assert_eq!(
        labels["aiperf.nvidia.com/job-id"],
        jobset["metadata"]["labels"]["aiperf.nvidia.com/job-id"]
    );
    // JobSet stamps replicatedjob-name from this replicated job's name.
    assert_eq!(controller["name"], "controller");
}

#[test]
fn direct_jobset_carries_cli_pull_references_in_both_pods() {
    let jobset = jobset_from_output(direct_dry_run_with_options(
        &[],
        &["--image-pull-secrets", "cli-pull"],
    ));
    assert_pull_references(&jobset, &["cli-pull"]);
}

#[test]
fn direct_jobset_preserves_file_pull_references_and_cli_precedence() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("benchmark.yaml");
    write_pull_config(
        &config,
        serde_json::json!([{"name": "file-pull"}, {"name": "file.second"}]),
    );
    let path = config.to_str().unwrap();
    for include_benchmark_flags in [false, true] {
        let jobset = jobset_from_output(direct_dry_run_with_source(
            &[],
            &["--config", path],
            include_benchmark_flags,
        ));
        assert_pull_references(&jobset, &["file-pull", "file.second"]);
        assert_eq!(jobset["spec"]["replicatedJobs"][1]["replicas"], 1);
    }
    let jobset = jobset_from_output(direct_dry_run_with_source(
        &[],
        &["--config", path, "--image-pull-secrets", "cli-pull"],
        false,
    ));
    assert_pull_references(&jobset, &["cli-pull"]);
}

#[test]
fn direct_jobset_rejects_malformed_pull_references_without_echoing_data() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("benchmark.yaml");
    for references in [
        serde_json::Value::Null,
        serde_json::json!("not-an-array"),
        serde_json::json!(["not-an-object"]),
        serde_json::json!([{}]),
        serde_json::json!([{"name": ""}]),
        serde_json::json!([{"name": "UPPER"}]),
        serde_json::json!([{"name": "bad/name"}]),
        serde_json::json!([{"name": "valid", "auth": "must-not-appear"}]),
    ] {
        write_pull_config(&config, references);
        let output =
            direct_dry_run_with_source(&[], &["--config", config.to_str().unwrap()], false);
        assert!(
            !output.status.success(),
            "malformed pull reference was accepted"
        );
        assert!(!String::from_utf8_lossy(&output.stderr).contains("must-not-appear"));
    }
}

/// Parse every document of a successful direct dry-run.
fn direct_documents_from(output: Output) -> Vec<serde_json::Value> {
    assert!(
        output.status.success(),
        "direct dry-run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|doc| serde_json::Value::deserialize(doc).expect("document is YAML"))
        .collect()
}

/// --ttl-seconds owns the direct JobSet's retention window — the
/// JobSet's spec.ttlSecondsAfterFinished and the controller's
/// --retain-results-seconds (read back off the rendered JobSet) agree, and
/// the flag overrides the AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS knob
/// (oracle).
#[test]
fn direct_jobset_honors_the_ttl_seconds_flag() {
    let retention = |output: Output| {
        let jobset = jobset_from_output(output);
        let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
        let controller = jobs.iter().find(|job| job["name"] == "controller").unwrap();
        let containers = controller["template"]["spec"]["template"]["spec"]["containers"]
            .as_array()
            .unwrap();
        let args = containers
            .iter()
            .find(|container| container["name"] == "controller")
            .unwrap()["args"]
            .as_array()
            .unwrap()
            .clone();
        let retain = args
            .windows(2)
            .find(|pair| pair[0] == "--retain-results-seconds")
            .map(|pair| pair[1].as_str().unwrap().to_owned());
        (
            jobset["spec"]["ttlSecondsAfterFinished"].as_u64().unwrap(),
            retain,
        )
    };
    let (ttl, retain) = retention(direct_dry_run_with_options(&[], &["--ttl-seconds", "1234"]));
    assert_eq!(ttl, 1234);
    assert_eq!(retain.as_deref(), Some("1234"));
    // The flag overrides the env knob.
    let (ttl, _) = retention(direct_dry_run_with_options(
        &[("AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS", "37")],
        &["--ttl-seconds", "1234"],
    ));
    assert_eq!(ttl, 1234);
    // Unauthored: the documented 8h direct default, wired through to the
    // results lifecycle.
    let (ttl, retain) = retention(direct_dry_run_with_options(&[], &[]));
    assert_eq!(ttl, 28800);
    assert_eq!(retain.as_deref(), Some("28800"));
}

/// --image-pull-policy lands on every container the direct pods
/// carry, including the bootstrap init containers (oracle: the JobSet
/// builder passes spec.image_pull_policy to every container it builds), and
/// parses case-insensitively like the oracle's enum.
#[test]
fn direct_jobset_honors_the_image_pull_policy_flag() {
    let jobset = jobset_from_output(direct_dry_run_with_options(
        &[],
        &["--image-pull-policy", "never"],
    ));
    let mut container_count = 0;
    for job in jobset["spec"]["replicatedJobs"].as_array().unwrap() {
        let pod = &job["template"]["spec"]["template"]["spec"];
        for key in ["containers", "initContainers"] {
            if let Some(containers) = pod[key].as_array() {
                for container in containers {
                    assert_eq!(container["imagePullPolicy"], "Never");
                    container_count += 1;
                }
            }
        }
    }
    assert!(
        container_count >= 3,
        "controller, results-server, and worker containers at minimum"
    );
    // Unauthored: no imagePullPolicy anywhere (Kubernetes defaulting applies).
    let jobset = direct_jobset();
    for job in jobset["spec"]["replicatedJobs"].as_array().unwrap() {
        let pod = &job["template"]["spec"]["template"]["spec"];
        for key in ["containers", "initContainers"] {
            if let Some(containers) = pod[key].as_array() {
                for container in containers {
                    assert!(container.get("imagePullPolicy").is_none());
                }
            }
        }
    }
}

/// The pod-template, scheduling, and env flags render into the
/// direct resource set where the oracle's direct DeploymentConfig put them:
/// the pod spec and metadata, every main container's env and mounts, the
/// RoleBinding subject, and the JobSet's Kueue labels with spec.suspend.
#[test]
fn direct_jobset_honors_the_pod_template_and_scheduling_flags() {
    let documents = direct_documents_from(direct_dry_run_with_options(
        &[],
        &[
            "--node-selector",
            "role=bench",
            "--tolerations",
            r#"[{"key":"nvidia.com/gpu","operator":"Exists"}]"#,
            "--labels",
            "team=perf",
            "--labels",
            "app=hijacked",
            "--annotations",
            "a=b",
            "--env-vars",
            "BENCH_FLAG=1",
            "--env-from-secrets",
            "HF_TOKEN=hf/token",
            "--secret-mounts",
            r#"{"name":"llm-key","mount_path":"/etc/secrets"}"#,
            "--service-account",
            "runner",
            "--queue-name",
            "bench-lq",
            "--priority-class",
            "high",
        ],
    ));
    let jobset = documents
        .iter()
        .find(|doc| doc["kind"] == "JobSet")
        .expect("JobSet");
    assert_eq!(
        jobset["metadata"]["labels"]["kueue.x-k8s.io/queue-name"],
        "bench-lq"
    );
    assert_eq!(
        jobset["metadata"]["labels"]["kueue.x-k8s.io/priority-class"],
        "high"
    );
    assert_eq!(jobset["spec"]["suspend"], true);
    for job in jobset["spec"]["replicatedJobs"].as_array().unwrap() {
        let name = job["name"].as_str().unwrap_or("?");
        let pod = &job["template"]["spec"]["template"];
        let spec = &pod["spec"];
        assert_eq!(
            spec["nodeSelector"],
            serde_json::json!({"role": "bench"}),
            "{name}: node selector"
        );
        assert_eq!(
            spec["tolerations"],
            serde_json::json!([{"key":"nvidia.com/gpu","operator":"Exists"}]),
            "{name}: tolerations"
        );
        assert_eq!(
            spec["serviceAccountName"], "runner",
            "{name}: service account"
        );
        assert_eq!(pod["metadata"]["labels"]["team"], "perf", "{name}: labels");
        // The reserved identity labels stay authoritative over authored ones.
        assert_ne!(
            pod["metadata"]["labels"]["app"], "hijacked",
            "{name}: reserved labels win"
        );
        assert_eq!(
            pod["metadata"]["annotations"]["a"], "b",
            "{name}: annotations"
        );
        let volumes = spec["volumes"].as_array().unwrap();
        assert!(
            volumes
                .iter()
                .any(|v| v["name"] == "secret-llm-key" && v["secret"]["secretName"] == "llm-key"),
            "{name}: secret volume"
        );
        for container in spec["containers"].as_array().unwrap() {
            let cname = container["name"].as_str().unwrap_or("?");
            let env = container["env"].as_array().unwrap();
            assert!(
                env.iter()
                    .any(|e| e["name"] == "BENCH_FLAG" && e["value"] == "1"),
                "{name}/{cname}: env-vars entry"
            );
            assert!(
                env.iter().any(|e| e["name"] == "HF_TOKEN"
                    && e["valueFrom"]["secretKeyRef"]
                        == serde_json::json!({"name": "hf", "key": "token"})),
                "{name}/{cname}: env-from-secrets entry"
            );
            let mounts = container["volumeMounts"].as_array().unwrap();
            assert!(
                mounts.iter().any(|m| m["name"] == "secret-llm-key"
                    && m["mountPath"] == "/etc/secrets"
                    && m["readOnly"] == true),
                "{name}/{cname}: secret mount"
            );
        }
    }
    // The RoleBinding follows the pods' service account (the oracle's
    // `get_rbac_spec`), or the custom account runs with zero RBAC.
    let binding = documents
        .iter()
        .find(|doc| doc["kind"] == "RoleBinding")
        .expect("RoleBinding");
    assert_eq!(binding["subjects"][0]["name"], "runner");
}

/// An authored env entry never overrides a container's own
/// coordinate environment (oracle build_env_vars' reserved-name filter).
#[test]
fn direct_jobset_env_flags_never_override_container_coordinate_env() {
    let jobset = jobset_from_output(direct_dry_run_with_options(
        &[],
        &["--env-vars", "AIPERF_WORKER_GROUP_COUNT=99"],
    ));
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    let workers = jobs.iter().find(|job| job["name"] == "workers").unwrap();
    let env = workers["template"]["spec"]["template"]["spec"]["containers"][0]["env"]
        .as_array()
        .unwrap();
    let entries: Vec<_> = env
        .iter()
        .filter(|e| e["name"] == "AIPERF_WORKER_GROUP_COUNT")
        .collect();
    assert_eq!(entries.len(), 1, "no duplicate coordinate entry");
    assert_eq!(entries[0]["value"], "1", "the container's own value wins");
}

/// Every replicatedJob must nest the pod definition under the
/// batch/v1 JobSpec's own `template` — never flat on the JobSpec — with the
/// JobSet-indexed completion shape the orchestration expects.
#[test]
fn direct_jobset_uses_the_jobset_v1alpha2_pod_template_nesting() {
    let jobset = direct_jobset();
    let jobs = jobset["spec"]["replicatedJobs"]
        .as_array()
        .expect("replicatedJobs is an array");
    assert_eq!(jobs.len(), 2, "controller + workers replicatedJobs");
    for job in jobs {
        let name = job["name"].as_str().unwrap_or("?");
        let job_spec = &job["template"]["spec"];
        assert!(
            job_spec.get("containers").is_none(),
            "{name}: containers must not sit on the JobSpec (invalid vs JobSet v1alpha2)"
        );
        assert!(
            job_spec.get("volumes").is_none(),
            "{name}: volumes must not sit on the JobSpec (invalid vs JobSet v1alpha2)"
        );
        assert!(
            job_spec.get("restartPolicy").is_none(),
            "{name}: restartPolicy must not sit on the JobSpec (invalid vs JobSet v1alpha2)"
        );
        assert_eq!(job_spec["parallelism"], 1, "{name}: parallelism");
        assert_eq!(job_spec["completions"], 1, "{name}: completions");
        assert_eq!(
            job_spec["completionMode"], "Indexed",
            "{name}: JobSet identity requires Indexed completion"
        );
        let pod = &job_spec["template"];
        assert!(
            pod.get("metadata").is_some(),
            "{name}: pod template metadata (the JobSpec's required template)"
        );
        assert!(
            pod["spec"]["containers"]
                .as_array()
                .is_some_and(|c| !c.is_empty()),
            "{name}: containers live at template.spec.template.spec.containers"
        );
    }
    assert_eq!(
        jobs[0]["template"]["spec"]["backoffLimit"], 0,
        "controller backoff (operator mode: 0 retries)"
    );
    assert_eq!(
        jobs[1]["template"]["spec"]["backoffLimit"], 20,
        "workers backoff (operator mode: 20 retries)"
    );
}

/// Direct placement preserves the controller's planned membership and each
/// worker replica's JobSet-derived identity.
#[test]
fn direct_jobset_preserves_the_resolved_worker_group_topology() {
    let directory = tempfile::tempdir().expect("config directory");
    let config = directory.path().join("benchmark.yaml");
    std::fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: m
  endpoint: {url: "http://127.0.0.1:9"}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 8, concurrency: 4}
runtime:
  workers: 4
  workerGroups: 2
  dispatch: centralized
  ui: none
"#,
    )
    .expect("write benchmark config");
    let output = direct_dry_run_with_options(
        &[],
        &["--config", config.to_str().expect("UTF-8 config path")],
    );
    assert!(
        output.status.success(),
        "direct dry-run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let documents: Vec<serde_json::Value> = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|doc| serde_json::Value::deserialize(doc).expect("document is YAML"))
        .collect();
    let jobset = documents
        .iter()
        .find(|doc| doc["kind"] == "JobSet")
        .expect("JobSet");
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    let controller = jobs.iter().find(|job| job["name"] == "controller").unwrap();
    let workers = jobs.iter().find(|job| job["name"] == "workers").unwrap();
    assert_eq!(controller["replicas"], 1);
    assert_eq!(workers["replicas"], 2);
    for job in jobs {
        let spec = &job["template"]["spec"];
        assert_eq!(spec["parallelism"], 1);
        assert_eq!(spec["completions"], 1);
        assert_eq!(spec["completionMode"], "Indexed");
    }
    let worker = &workers["template"]["spec"]["template"]["spec"]["containers"][0];
    let env = worker["env"].as_array().unwrap();
    assert!(
        env.iter()
            .any(|entry| { entry["name"] == "AIPERF_WORKER_GROUP_COUNT" && entry["value"] == "2" })
    );
    assert!(env.iter().any(|entry| {
        entry["name"] == "AIPERF_WORKER_GROUP_ID"
            && entry["valueFrom"]["fieldRef"]["fieldPath"]
                == "metadata.labels['jobset.sigs.k8s.io/job-index']"
    }));
    #[cfg(feature = "distributed")]
    {
        let config = documents
            .iter()
            .find(|doc| doc["kind"] == "ConfigMap")
            .unwrap();
        let projection: serde_json::Value =
            serde_json::from_str(config["data"]["run_config.json"].as_str().unwrap())
                .expect("controller projection");
        assert_eq!(
            projection["projection"]["run"]["cfg"]["runtime"]["worker_groups"],
            2
        );
        assert_eq!(
            projection["projection"]["run"]["cfg"]["runtime"]["dispatch"],
            "centralized"
        );
        assert_eq!(
            documents
                .iter()
                .filter(|doc| doc["kind"] == "Secret")
                .count(),
            1
        );
        assert!(
            worker["volumeMounts"]
                .as_array()
                .unwrap()
                .iter()
                .all(|mount| { mount["mountPath"] != "/config" })
        );
    }
}

/// Dataset-bearing containers carry writable cache env so the
/// CWD-relative cache defaults (`.cache/aiperf/*`) can never land on the
/// read-only root filesystem — the ShareGPT-on-Kubernetes failure QA reported.
#[test]
fn direct_jobset_containers_carry_writable_dataset_cache_env() {
    let jobset = direct_jobset();
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    let expected: [(&str, &str); 4] = [
        ("HF_HOME", "/tmp/aiperf/hf_home"),
        ("AIPERF_CACHE_DIR", "/tmp/aiperf/cache"),
        ("AIPERF_DATASET_CACHE_DIR", "/tmp/aiperf/datasets"),
        (
            "AIPERF_DATASET_REMOTE_CACHE_DIR",
            "/run/aiperf/remote-cache",
        ),
    ];
    for job in jobs {
        let name = job["name"].as_str().unwrap_or("?");
        let pod = &job["template"]["spec"]["template"]["spec"];
        let init = &pod["initContainers"][0];
        assert_eq!(init["name"], "remote-cache-init");
        assert_eq!(init["securityContext"]["runAsUser"], 1000);
        assert_eq!(init["securityContext"]["allowPrivilegeEscalation"], false);
        assert!(
            pod["volumes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|volume| volume["name"] == "remote-cache" && volume["emptyDir"].is_object())
        );
        assert!(
            pod["containers"][0]["volumeMounts"]
                .as_array()
                .unwrap()
                .iter()
                .any(|mount| mount["name"] == "remote-cache"
                    && mount["mountPath"] == "/run/aiperf/remote-cache"
                    && mount["subPath"] == "private")
        );
        for container in job["template"]["spec"]["template"]["spec"]["containers"]
            .as_array()
            .unwrap()
        {
            let cname = container["name"].as_str().unwrap_or("?");
            if cname == "results-server" {
                continue;
            }
            let env: std::collections::BTreeMap<&str, &str> = container["env"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|e| Some((e["name"].as_str()?, e["value"].as_str()?)))
                        .collect()
                })
                .unwrap_or_default();
            for (key, value) in &expected {
                assert_eq!(
                    env.get(key),
                    Some(value),
                    "{name}/{cname}: {key} must point at a writable mount"
                );
            }
        }
    }
}

/// Direct-mode pods must carry the same hardened baselines the
/// operator-mode builder applies (jobset_specs.POD_SECURITY_CONTEXT and
/// jobset_helpers.build_security_context), including a writable /tmp since the
/// root filesystem becomes read-only.
#[test]
fn direct_jobset_pods_carry_the_operator_mode_security_baseline() {
    let jobset = direct_jobset();
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    for job in jobs {
        let name = job["name"].as_str().unwrap_or("?");
        let pod_spec = &job["template"]["spec"]["template"]["spec"];
        assert_eq!(
            pod_spec["securityContext"],
            serde_json::json!({
                "runAsNonRoot": true,
                "runAsUser": 1000,
                "runAsGroup": 1000,
                "fsGroup": 1000,
                "seccompProfile": {"type": "RuntimeDefault"},
            }),
            "{name}: pod security baseline (operator-mode parity)"
        );
        for container in pod_spec["containers"].as_array().unwrap() {
            let cname = container["name"].as_str().unwrap_or("?");
            assert_eq!(
                container["command"],
                serde_json::json!(["aiperf"]),
                "{name}/{cname}: native roles must not inherit the image's shell entrypoint"
            );
            assert_eq!(
                container["securityContext"],
                serde_json::json!({
                    "runAsNonRoot": true,
                    "runAsUser": 1000,
                    "runAsGroup": 1000,
                    "allowPrivilegeEscalation": false,
                    "readOnlyRootFilesystem": true,
                    "capabilities": {"drop": ["ALL"]},
                    "seccompProfile": {"type": "RuntimeDefault"},
                }),
                "{name}/{cname}: container security baseline (operator-mode parity)"
            );
        }
        let has_writable_tmp = pod_spec["volumes"]
            .as_array()
            .expect("pod volumes")
            .iter()
            .any(|v| v["name"] == "tmp" && v.get("emptyDir").is_some());
        assert!(
            has_writable_tmp,
            "{name}: a writable /tmp emptyDir is mandatory once the rootfs is read-only"
        );
    }
}

/// The direct JobSet's backoff limits and TTL are the oracle's
/// `AIPERF_K8S_JOBSET_*` env tunables (the oracle), not
/// hard-coded constants.
#[test]
fn direct_jobset_honors_the_oracle_jobset_env_knobs() {
    let jobset = direct_jobset_with_env(&[
        ("AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT", "3"),
        ("AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT", "7"),
        ("AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS", "1234"),
    ]);
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    assert_eq!(
        jobset["spec"]["ttlSecondsAfterFinished"], 1234,
        "AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS must override the 28800 default"
    );
    assert_eq!(
        jobs[0]["template"]["spec"]["backoffLimit"], 3,
        "AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT must override the 0 default"
    );
    assert_eq!(
        jobs[1]["template"]["spec"]["backoffLimit"], 7,
        "AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT must override the 20 default"
    );
}

/// Unparseable or out-of-oracle-range knob values are a hard
/// error naming the offending variable — never a silent fallback.
#[test]
fn direct_jobset_rejects_invalid_jobset_env_knob_values() {
    for (key, value) in [
        ("AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS", "abc"),
        ("AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS", "-5"),
        ("AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT", "11"),
        ("AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT", "21"),
    ] {
        let output = direct_dry_run_with_env(&[(key, value)]);
        assert!(
            !output.status.success(),
            "{key}={value} must be rejected (oracle range), got success"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(key),
            "{key}={value}: the error must name the variable, got: {stderr}"
        );
    }
}

/// The direct worker-group pods must carry the distributed
/// coordinate env — the role hard-errors at startup with "no controller
/// coordinate" without it (`worker_group.rs:88-90`). Mirrors the
/// operator-mode builder (`jobset_helpers.build_worker_group_container_env_vars`):
/// id from the JobSet job-index fieldRef, count, and the controller address
/// in the JobSet-DNS form (`<jobset>-controller-0-0.<jobset>.<ns>.svc...`).
#[test]
fn direct_jobset_workers_carry_the_distributed_coordinate_env() {
    let jobset = direct_jobset();
    let jobset_name = jobset["metadata"]["name"].as_str().unwrap();
    let namespace = jobset["metadata"]["namespace"].as_str().unwrap();
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    let workers = jobs
        .iter()
        .find(|job| job["name"] == "workers")
        .expect("workers replicatedJob");
    let containers = workers["template"]["spec"]["template"]["spec"]["containers"]
        .as_array()
        .unwrap();
    let worker = containers
        .iter()
        .find(|container| container["name"] == "worker")
        .expect("worker container");
    let env: std::collections::BTreeMap<&str, &serde_json::Value> = worker["env"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|e| Some((e["name"].as_str()?, e)))
                .collect()
        })
        .unwrap_or_default();
    let id = env
        .get("AIPERF_WORKER_GROUP_ID")
        .expect("AIPERF_WORKER_GROUP_ID must be set");
    assert_eq!(
        id["valueFrom"]["fieldRef"]["fieldPath"], "metadata.labels['jobset.sigs.k8s.io/job-index']",
        "the worker-group id must come from the JobSet job-index (operator-mode parity)"
    );
    assert!(
        env.get("AIPERF_WORKER_GROUP_COUNT")
            .and_then(|entry| entry["value"].as_str())
            .is_some_and(|value| value.parse::<u32>() == Ok(1)),
        "AIPERF_WORKER_GROUP_COUNT must match the workers replica count (1)"
    );
    let expected_addr = format!(
        "tcp://{jobset_name}-controller-0-0.{jobset_name}.{namespace}.svc.cluster.local:9500"
    );
    assert_eq!(
        env.get("AIPERF_DISTRIBUTED_CONTROLLER_ADDR")
            .and_then(|entry| entry["value"].as_str()),
        Some(expected_addr.as_str()),
        "the controller coordinate in the JobSet-DNS form"
    );
}

/// The JobSet-DNS form requires `network.enableDNSHostnames`, and
/// the controller-gated completion shape is the oracle's
/// `successPolicy: {operator: All, targetReplicatedJobs: [controller]}`
/// (oracle direct golden).
#[test]
fn direct_jobset_enables_dns_hostnames_and_the_controller_success_policy() {
    let jobset = direct_jobset();
    assert_eq!(
        jobset["spec"]["network"]["enableDNSHostnames"], true,
        "the JobSet-DNS controller address requires enableDNSHostnames"
    );
    assert_eq!(
        jobset["spec"]["successPolicy"],
        serde_json::json!({"operator": "All", "targetReplicatedJobs": ["controller"]}),
        "the JobSet succeeds only when the controller succeeds (oracle direct golden)"
    );
}

/// The direct WORKER pods must not mount the credential-bearing
/// run-config ConfigMap — operator mode deliberately forbids it, and the
/// native worker-group role reads env only, so the mount is dead weight
/// carrying endpoint credentials. The controller keeps it (it renders the run
/// from `/config/run_config.json`).
#[test]
fn direct_jobset_workers_do_not_mount_the_run_config() {
    let jobset = direct_jobset();
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    let workers = jobs
        .iter()
        .find(|job| job["name"] == "workers")
        .expect("workers replicatedJob");
    let pod_spec = &workers["template"]["spec"]["template"]["spec"];
    let volumes = pod_spec["volumes"].as_array().cloned().unwrap_or_default();
    assert!(
        !volumes.iter().any(|volume| volume["name"] == "config"),
        "the worker pod must not reference the run-config ConfigMap"
    );
    for container in pod_spec["containers"].as_array().unwrap() {
        let mounts = container["volumeMounts"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        assert!(
            !mounts.iter().any(|mount| mount["name"] == "config"),
            "container {} must not mount run-config",
            container["name"]
        );
    }
    let controller = jobs
        .iter()
        .find(|job| job["name"] == "controller")
        .expect("controller replicatedJob");
    let controller_volumes = controller["template"]["spec"]["template"]["spec"]["volumes"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        controller_volumes
            .iter()
            .any(|volume| volume["name"] == "config"),
        "the controller still mounts the run-config it renders from"
    );
    let controller_mounts =
        controller["template"]["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
            .as_array()
            .expect("controller mounts");
    let config_mount = controller_mounts
        .iter()
        .find(|mount| mount["name"] == "config")
        .expect("controller config mount");
    assert_eq!(config_mount["mountPath"], "/config/run_config.json");
    assert_eq!(config_mount["subPath"], "run_config.json");
    assert_eq!(config_mount["readOnly"], true);
}

fn direct_documents() -> Vec<serde_json::Value> {
    let output = direct_dry_run_with_env(&[]);
    assert!(
        output.status.success(),
        "direct dry-run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|doc| serde_json::Value::deserialize(doc).expect("document is YAML"))
        .collect()
}

/// One immutable run Secret is narrowly key-projected into each role. Main
/// containers receive only the init container's exact-0600 private copy.
#[test]
fn direct_jobset_mints_and_wires_the_bootstrap_security_material() {
    let documents = direct_documents();
    let secrets: Vec<_> = documents
        .iter()
        .filter(|doc| doc["kind"] == "Secret")
        .collect();
    assert_eq!(secrets.len(), 1);
    let secret = secrets[0];
    assert_eq!(secret["immutable"], true);
    assert_eq!(secret["type"], "Opaque");
    let data = secret["data"].as_object().unwrap();
    assert_eq!(
        data.keys().map(String::as_str).collect::<Vec<_>>(),
        ["controller", "worker"]
    );
    for key in ["controller", "worker"] {
        assert_eq!(data[key], "<redacted>");
        assert!(
            secret["metadata"]["annotations"][format!("aiperf.nvidia.com/sha256.{key}")]
                .as_str()
                .is_some_and(|digest| digest.len() == 64)
        );
    }
    let jobset = documents
        .iter()
        .find(|doc| doc["kind"] == "JobSet")
        .unwrap();
    for (index, key, volume_name) in [
        (0, "controller", "bootstrap-controller"),
        (1, "worker", "bootstrap-worker-group"),
    ] {
        let private_volume_name = format!("{volume_name}-private");
        let pod = &jobset["spec"]["replicatedJobs"][index]["template"]["spec"]["template"]["spec"];
        let volumes = pod["volumes"].as_array().unwrap();
        let source = volumes
            .iter()
            .find(|volume| volume["name"] == volume_name)
            .unwrap();
        assert_eq!(source["secret"]["secretName"], secret["metadata"]["name"]);
        assert_eq!(source["secret"]["defaultMode"], 0o444);
        assert_eq!(
            source["secret"]["items"],
            serde_json::json!([{"key": key, "path": "bootstrap"}])
        );
        assert!(
            volumes
                .iter()
                .any(|volume| volume["name"] == private_volume_name
                    && volume["emptyDir"].is_object())
        );
        let init = pod["initContainers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|init| init["name"] == "bootstrap-copy")
            .unwrap();
        assert_eq!(
            init["command"],
            serde_json::json!([
                "sh",
                "-c",
                "install -m 600 /run/aiperf/bootstrap-secret-src /run/aiperf/bootstrap-private/bootstrap"
            ])
        );
        assert_eq!(init["securityContext"]["allowPrivilegeEscalation"], false);
        assert!(init["securityContext"]["readOnlyRootFilesystem"].is_null());
        assert!(init["env"].is_null(), "no per-rank secret selection");
        let init_source = init["volumeMounts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|mount| mount["name"] == volume_name)
            .unwrap();
        assert_eq!(init_source["subPath"], "bootstrap");
        assert!(init_source["subPathExpr"].is_null());
        assert!(
            pod["containers"][0]["env"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["name"] == "AIPERF_PRIVATE_BOOTSTRAP_FILE"
                    && entry["value"] == "/run/aiperf/bootstrap")
        );
        assert!(
            pod["containers"][0]["volumeMounts"]
                .as_array()
                .unwrap()
                .iter()
                .any(|mount| mount["name"] == private_volume_name
                    && mount["subPath"] == "bootstrap"
                    && mount["readOnly"] == true)
        );
        assert_no_secret_backed_main_mounts(pod, volume_name);
    }
}

/// Resolve each MAIN container's mounts to their volumes and
/// reject any Secret-backed one — the raw projection is never 0600 under the
/// pod's fsGroup, regardless of the volume's name. Init containers are
/// exempt by design: they read the projection exactly to install the 0600
/// private copy.
fn assert_no_secret_backed_main_mounts(pod: &serde_json::Value, source_volume_name: &str) {
    let volumes = pod["volumes"].as_array().expect("pod volumes");
    let secret_backed: std::collections::BTreeSet<&str> = volumes
        .iter()
        .filter(|volume| volume.get("secret").is_some())
        .filter_map(|volume| volume["name"].as_str())
        .collect();
    assert!(
        secret_backed.contains(source_volume_name),
        "the Secret source volume itself stays (the init copy reads it)"
    );
    for container in pod["containers"].as_array().expect("main containers") {
        for mount in container["volumeMounts"].as_array().expect("mounts") {
            let name = mount["name"].as_str().unwrap_or("");
            assert!(
                !secret_backed.contains(name),
                "main container {:?} mounts the Secret-backed volume {name:?} — the raw \
                 projection is never 0600 under fsGroup",
                container["name"]
            );
        }
    }
}

/// Run the direct preview against an authored Config-v2 file (the
/// flag-based helper above cannot carry an endpoint api_key).
fn direct_dry_run_with_config(config: &std::path::Path) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args([
            "kube",
            "profile",
            "--no-operator",
            "--manifest-dry-run",
            "--image",
            "aiperf:test",
            "--config",
        ])
        .arg(config)
        .args(["-n", "bench"])
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env_remove("KUBECONFIG")
        .env_remove("AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT")
        .env_remove("AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT")
        .env_remove("AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS")
        .env("PATH", empty_path.path());
    command.output().expect("run native aiperf binary")
}

/// Security: the printed preview must never carry the freshly minted
/// bootstrap key material. A name-based redactor would hide only name-matched
/// keys and leave a Secret's `data.bootstrap` / `data.worker-group-0` payloads
/// (AIPRFSEC-magic bundles, b64 prefix `QUlQUkZTRU`) on stdout, so the preview
/// redacts Secret data/stringData values by shape, while the Secret names and
/// the JobSet's volume wiring stay visible — references are not credentials.
#[test]
fn direct_preview_redacts_secret_data_but_keeps_the_wiring_visible() {
    let output = direct_dry_run_with_env(&[]);
    assert!(
        output.status.success(),
        "direct dry-run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("preview output is UTF-8");
    assert!(
        !stdout.contains("QUlQUkZKMDE"),
        "the minted bundle bytes (b64 AIPRFSEC magic) must never print"
    );
    let documents: Vec<serde_json::Value> = serde_yaml::Deserializer::from_slice(stdout.as_bytes())
        .map(|doc| serde_json::Value::deserialize(doc).expect("document is YAML"))
        .collect();
    // The Secret volume WIRING stays visible: names and references are not
    // credentials.
    let jobset = documents
        .iter()
        .find(|doc| doc["kind"] == "JobSet")
        .expect("the JobSet document");
    let controller_volumes =
        &jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["volumes"];
    let bootstrap_volume = controller_volumes
        .as_array()
        .expect("controller volumes")
        .iter()
        .find(|volume| volume["name"] == "bootstrap-controller")
        .expect("the bootstrap Secret volume");
    assert_eq!(
        bootstrap_volume["secret"]["secretName"], "aiperf-aiperf-benchmark-bootstrap",
        "the volume's Secret reference stays inspectable (the default direct name is \
         `aiperf-benchmark`, so the resource carries a second prefix)"
    );
    assert_eq!(
        bootstrap_volume["secret"]["defaultMode"], 0o444,
        "the 0444 source mode stays inspectable"
    );
}

/// The ConfigMap's `run_config.json` string embeds the resolved endpoint
/// credentials, so an authored api_key (e.g. `sk-g4probe-SECRET-123`) must not
/// print verbatim in the preview or the live submit echo. The preview
/// redacts it through the config redactor while the rest of the run config
/// stays inspectable.
#[test]
fn direct_preview_redacts_the_endpoint_api_key_inside_run_config() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = directory.path().join("keyed.yaml");
    std::fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint:\n    url: \"http://endpoint.invalid:8000\"\n    api_key: sk-g4probe-SECRET-123\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write keyed config");
    let output = direct_dry_run_with_config(&config);
    assert!(
        output.status.success(),
        "direct dry-run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("preview output is UTF-8");
    assert!(
        !stdout.contains("sk-g4probe-SECRET-123"),
        "R3: the endpoint api_key must never print"
    );
    let documents: Vec<serde_json::Value> = serde_yaml::Deserializer::from_slice(stdout.as_bytes())
        .map(|doc| serde_json::Value::deserialize(doc).expect("document is YAML"))
        .collect();
    let config_map = documents
        .iter()
        .find(|doc| doc["kind"] == "ConfigMap")
        .expect("the ConfigMap document");
    let run: serde_json::Value = serde_json::from_str(
        config_map["data"]["run_config.json"]
            .as_str()
            .expect("run_config.json string"),
    )
    .expect("the run config still parses — redaction is surgical, not wholesale");
    assert_eq!(
        run["projection"]["run"]["cfg"]["endpoint"]["api_key"], "<aiperf-local-secret-v1>",
        "the endpoint api_key redacts inside the embedded run config"
    );
    assert_eq!(
        run["projection"]["run"]["artifact_dir"], "/results",
        "the rest of the run config stays inspectable"
    );
}

/// Model the cache ancestry exposed by a subPath bind without requiring a cluster.
/// The same owned private directory is rejected under a permissive emptyDir root
/// and accepted for offline lookup when exposed below a trusted parent instead.
#[cfg(all(unix, feature = "remote-datasets"))]
#[tokio::test(flavor = "current_thread")]
async fn remote_cache_requires_private_ancestry_not_only_a_private_leaf() {
    use aiperf_workloads::dataset::remote::{
        RemoteErrorKind, ResolveConstraints, resolve_input_file_with_constraints,
    };
    use std::os::unix::fs::PermissionsExt;
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let emptydir = root.join("emptydir");
    std::fs::create_dir(&emptydir).unwrap();
    std::fs::set_permissions(&emptydir, std::fs::Permissions::from_mode(0o2777)).unwrap();
    let private = emptydir.join("private");
    std::fs::create_dir(&private).unwrap();
    std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o700)).unwrap();
    let error = resolve_input_file_with_constraints(
        "http://127.0.0.1:1/no-network.jsonl",
        Some("custom"),
        ResolveConstraints {
            offline: true,
            cache_root: Some(&private),
            ambient_netrc: false,
            ..Default::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    // Relocation models the ancestry visible from the main container's bind
    // mount; it does not claim a live Kubernetes mount was exercised.
    let view = root.join("mounted-private");
    std::fs::rename(&private, &view).unwrap();
    let error = resolve_input_file_with_constraints(
        "http://127.0.0.1:1/no-network.jsonl",
        Some("custom"),
        ResolveConstraints {
            offline: true,
            cache_root: Some(&view),
            ambient_netrc: false,
            ..Default::default()
        },
    )
    .await
    .unwrap_err();
    assert_ne!(
        error.kind,
        RemoteErrorKind::UnsafePath,
        "a private root under trusted ancestry must reach the ordinary offline cache miss: {error}"
    );
}
