// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `kube preflight` operator view must read
//! `imagePullSecrets`/`serviceAccountName` from the JobSet's POD specs
//! (`spec.replicatedJobs[*].template.spec.template.spec`), where the operator
//! puts them — never from the JobSet's top-level
//! `spec`, which never carries them. The wrong-level read fails
//! `registry_secret_ok` for every registry-qualified image on a live
//! operator JobSet even when valid pod-level pull secrets exist.
//!
//! The stub apiserver models a healthy operator cluster: one AIPerfJob CR
//! (`bench-job`) correlating by label with one JobSet whose controller pod
//! carries `imagePullSecrets: [nvcr-pull]` and a registry-qualified image,
//! with the matching registry secret in the namespace. The endpoint-liveness
//! chain fails on the stub (no service mesh) — the pin asserts the
//! `image_pull_projection` check's own `ok` field from the JSON report, not
//! the leaf's exit code.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};

const NOT_FOUND: &str =
    r#"{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"NotFound","code":404}"#;

fn job_list() -> String {
    r#"{"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJobList","metadata":{"resourceVersion":"1"},"items":[
      {"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob",
       "metadata":{"name":"bench-job","namespace":"bench"},
       "spec":{"image":"nvcr.io/nvidia/aiperf:0.13.0","benchmark":{"model":"m","endpoint":{"urls":["http://127.0.0.1:9"]}}}}
    ]}"#
    .to_owned()
}

fn job_list_with_endpoint(url: &str) -> String {
    serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJobList","metadata":{"resourceVersion":"1"},"items":[
      {"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob",
       "metadata":{"name":"bench-job","namespace":"bench"},
       "spec":{"image":"nvcr.io/nvidia/aiperf:0.13.0","benchmark":{"model":"m","endpoint":{"urls":[url]}}}}
    ]})
    .to_string()
}

fn operator_jobset_list() -> String {
    r#"{"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSetList","metadata":{"resourceVersion":"1"},"items":[
      {"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSet",
       "metadata":{"name":"aiperf-bench-job","namespace":"bench","labels":{"aiperf.nvidia.com/job-id":"bench-job"}},
       "spec":{"replicatedJobs":[
         {"name":"controller","replicas":1,
          "template":{"metadata":{"labels":{"aiperf.nvidia.com/job-id":"bench-job"}},
            "spec":{"parallelism":1,"completions":1,"completionMode":"Indexed","backoffLimit":0,
              "template":{"metadata":{"labels":{"aiperf.nvidia.com/job-id":"bench-job"}},
                "spec":{
                  "serviceAccountName":"default",
                  "imagePullSecrets":[{"name":"nvcr-pull"}],
                  "restartPolicy":"Never",
                  "containers":[
                    {"name":"controller","image":"nvcr.io/nvidia/aiperf:0.13.0",
                     "resources":{"requests":{"cpu":"100m","memory":"128Mi"}}}
                  ]
                }
              }
            }
          }
         }
       ]}
      }
    ]}"#
    .to_owned()
}

fn registry_secret_list() -> String {
    let dockerconfig = base64_encode(br#"{"auths":{"nvcr.io":{"auth":"eA=="}}}"#);
    format!(
        r#"{{"apiVersion":"v1","kind":"SecretList","metadata":{{"resourceVersion":"1"}},"items":[
          {{"apiVersion":"v1","kind":"Secret","metadata":{{"name":"nvcr-pull","namespace":"bench"}},
            "type":"kubernetes.io/dockerconfigjson",
            "data":{{".dockerconfigjson":"{dockerconfig}"}}}}
        ]}}"#
    )
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        out.push(TABLE[(b[0] >> 2) as usize] as char);
        out.push(TABLE[(((b[0] & 0x03) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(((b[1] & 0x0f) << 2) | (b[2] >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(b[2] & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn crd(name: &str) -> String {
    serde_json::json!({
        "apiVersion":"apiextensions.k8s.io/v1","kind":"CustomResourceDefinition",
        "metadata":{"name":name},
        "spec":{"versions":[{"name":"v1alpha1","served":true,"schema":{
            "openAPIV3Schema":{"properties":{"spec":{"properties":{
                "image":{"default":"aiperf:installed"},
                "imagePullPolicy":{"default":"IfNotPresent"}
            }}}}
        }}]},
        "status":{"conditions":[{"type":"Established","status":"True"}]}
    })
    .to_string()
}

const OPERATOR_PROBE: &str = r#"{"workload_resources":{"schemaVersion":1,"available":true,"resources":{"controller":{"cpu":"75m","memory":"192Mi"},"resultsSidecar":{"cpu":"25m","memory":"192Mi"},"workerGroup":{"cpu":"3350m","memory":"6Gi"}}}}"#;

fn producer_pod(name: &str, uid: &str) -> serde_json::Value {
    serde_json::json!({"apiVersion":"v1","kind":"Pod",
        "metadata":{"name":name,"namespace":"operator-ns","uid":uid},
        "spec":{"containers":[{"name":"operator","image":"operator:test","ports":[{"name":"health","containerPort":8080}]}]},
        "status":{"phase":"Running","conditions":[{"type":"Ready","status":"True"}]}
    })
}

fn producer_pods(pods: Vec<serde_json::Value>) -> &'static str {
    Box::leak(
        serde_json::json!({"apiVersion":"v1","kind":"PodList","items":pods})
            .to_string()
            .into_boxed_str(),
    )
}

fn stub_apiserver() -> String {
    stub_apiserver_with_faults(&[])
}

const INTERNAL_ERROR: &str = r#"{"kind":"Status","apiVersion":"v1","status":"Failure","code":500}"#;

/// Serves the healthy operator cluster, except any path containing one of
/// `faults` answers a real HTTP 500.
fn stub_apiserver_with_faults(faults: &'static [&'static str]) -> String {
    stub_apiserver_with_overrides(
        faults
            .iter()
            .map(|fault| (*fault, "500 Internal Server Error", INTERNAL_ERROR))
            .collect(),
    )
}

/// Same stub, but the named paths answer a real HTTP 404 — a cluster where
/// those CRDs are simply not installed (a direct-only cluster).
fn stub_apiserver_without_crd_paths(missing: &'static [&'static str]) -> String {
    stub_apiserver_with_overrides(
        missing
            .iter()
            .map(|path| (*path, "404 Not Found", NOT_FOUND))
            .collect(),
    )
}

fn stub_apiserver_with_overrides(
    overrides: Vec<(&'static str, &'static str, &'static str)>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub apiserver");
    let addr = listener.local_addr().expect("stub apiserver address");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut request = Vec::new();
            let mut buf = [0_u8; 8192];
            loop {
                let read = stream.read(&mut buf).unwrap_or(0);
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buf[..read]);
                if let Some(header_end) = find_subsequence(&request, b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&request[..header_end]);
                    let content_length = headers
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|value| value.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if request.len() >= header_end + 4 + content_length {
                        break;
                    }
                }
                if request.len() > 1 << 20 {
                    break;
                }
            }
            let request_text = String::from_utf8_lossy(&request);
            let (method, rest) = request_text.split_once(' ').unwrap_or(("", ""));
            let path = rest.split(' ').next().unwrap_or("");
            if let Some((_, status, body)) = overrides
                .iter()
                .find(|(needle, _, _)| path.contains(needle))
            {
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                if stream.write_all(response.as_bytes()).is_err() {
                    break;
                }
                continue;
            }
            let route = path.split('?').next().unwrap_or(path);
            let (status, response_body): (&str, String) = match method {
                "GET" if route.ends_with("/proxy/healthz") => ("200 OK", OPERATOR_PROBE.to_owned()),
                "GET" if route.starts_with("/api/v1/namespaces/operator-ns/pods/") => {
                    ("200 OK", producer_pod(route.rsplit('/').next().unwrap(), "producer-uid").to_string())
                }
                "GET" if path == "/version" => (
                    "200 OK",
                    r#"{"major":"1","minor":"29","gitVersion":"v1.29.0"}"#.to_owned(),
                ),
                "GET" if path.ends_with("/api/v1/namespaces/bench") => (
                    "200 OK",
                    r#"{"apiVersion":"v1","kind":"Namespace","metadata":{"name":"bench"}}"#.to_owned(),
                ),
                "GET" if path.ends_with("/aiperfjobs/readiness-proof") => ("404 Not Found", NOT_FOUND.to_owned()),
                "POST" if route.ends_with("/aiperfjobs") => ("201 Created", r#"{"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob","metadata":{"name":"readiness-proof","namespace":"bench","uid":"proof"}}"#.to_owned()),
                "GET" if path.contains("/namespaces/bench/aiperfjobs") => ("200 OK", job_list()),
                "POST" if route.ends_with("/aiperfsweeps") => ("201 Created", r#"{"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfSweep","metadata":{"name":"readiness-proof","namespace":"bench","uid":"sweep-proof"}}"#.to_owned()),
                "GET" if path.contains("/namespaces/bench/aiperfsweeps") => (
                    "200 OK",
                    r#"{"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfSweepList","metadata":{"resourceVersion":"1"},"items":[]}"#.to_owned(),
                ),
                "GET"
                    if path.ends_with(
                        "/customresourcedefinitions/aiperfjobs.aiperf.nvidia.com",
                    ) =>
                {
                    ("200 OK", crd("aiperfjobs.aiperf.nvidia.com"))
                }
                "GET"
                    if path.ends_with(
                        "/customresourcedefinitions/aiperfsweeps.aiperf.nvidia.com",
                    ) =>
                {
                    ("200 OK", crd("aiperfsweeps.aiperf.nvidia.com"))
                }
                "GET"
                    if path.ends_with("/customresourcedefinitions/jobsets.jobset.x-k8s.io") =>
                {
                    ("200 OK", crd("jobsets.jobset.x-k8s.io"))
                }
                "GET" if path.contains("/jobsets") => ("200 OK", operator_jobset_list()),
                "POST" if path.contains("selfsubjectaccessreviews") => (
                    "200 OK",
                    r#"{"apiVersion":"authorization.k8s.io/v1","kind":"SelfSubjectAccessReview","status":{"allowed":true}}"#.to_owned(),
                ),
                "GET" if path.contains("/namespaces/kube-system/deployments") => (
                    "200 OK",
                    r#"{"apiVersion":"apps/v1","kind":"DeploymentList","metadata":{"resourceVersion":"1"},"items":[
                      {"apiVersion":"apps/v1","kind":"Deployment",
                       "metadata":{"name":"jobset-controller","namespace":"kube-system","generation":2,
                         "labels":{"app.kubernetes.io/name":"jobset","app.kubernetes.io/component":"controller","app.kubernetes.io/managed-by":"Helm","app.kubernetes.io/instance":"jobset"}},
                       "spec":{"selector":{"matchLabels":{"app.kubernetes.io/name":"jobset","app.kubernetes.io/component":"controller"}}},
                       "status":{"availableReplicas":1,"observedGeneration":2}}
                    ]}"#
                        .to_owned(),
                ),
                "GET" if path.contains("/api/v1/nodes") => (
                    "200 OK",
                    r#"{"apiVersion":"v1","kind":"NodeList","metadata":{"resourceVersion":"1"},"items":[
                      {"apiVersion":"v1","kind":"Node","metadata":{"name":"n1"},
                       "status":{"conditions":[{"type":"Ready","status":"True"}],"allocatable":{"cpu":"64","memory":"256Gi","pods":"200"}}}
                    ]}"#
                        .to_owned(),
                ),
                "GET" if path.contains("/namespaces/bench/secrets") => {
                    ("200 OK", registry_secret_list())
                }
                "GET" if path.contains("/namespaces/bench/serviceaccounts") => (
                    "200 OK",
                    r#"{"apiVersion":"v1","kind":"ServiceAccountList","metadata":{"resourceVersion":"1"},"items":[
                      {"apiVersion":"v1","kind":"ServiceAccount","metadata":{"name":"default","namespace":"bench"}}
                    ]}"#
                        .to_owned(),
                ),
                "GET"
                    if path.contains("/namespaces/bench/resourcequotas")
                        || path.contains("/namespaces/bench/limitranges")
                        || path.contains("/namespaces/bench/services")
                        || path.contains("/namespaces/bench/endpoints") =>
                {
                    (
                        "200 OK",
                        r#"{"apiVersion":"v1","kind":"List","metadata":{"resourceVersion":"1"},"items":[]}"#.to_owned(),
                    )
                }
                "GET" => ("404 Not Found", NOT_FOUND.to_owned()),
                "POST" | "PATCH" | "DELETE" => (
                    "200 OK",
                    r#"{"kind":"Status","apiVersion":"v1","status":"Success"}"#.to_owned(),
                ),
                _ => ("404 Not Found", NOT_FOUND.to_owned()),
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            if stream.write_all(response.as_bytes()).is_err() {
                break;
            }
        }
    });
    format!("http://{addr}")
}

const EMPTY_LIST: &str =
    r#"{"apiVersion":"v1","kind":"List","metadata":{"resourceVersion":"1"},"items":[]}"#;

fn planned_operator_report(
    overrides: Vec<(&'static str, &'static str, &'static str)>,
    resource_mode: &str,
) -> serde_json::Value {
    planned_operator_report_with_template(overrides, resource_mode, serde_json::json!({}))
}

fn planned_operator_report_with_template(
    overrides: Vec<(&'static str, &'static str, &'static str)>,
    resource_mode: &str,
    pod_template: serde_json::Value,
) -> serde_json::Value {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("planned.json");
    std::fs::write(
        &config,
        serde_json::json!({
            "schemaVersion":"2.0", "resourceMode":resource_mode, "podTemplate":pod_template,
            "benchmark":{"model":"m", "endpoint":{"url":"http://127.0.0.1:9"},
                "dataset":{"prompts":{"isl":8,"osl":4}},
                "phases":{"type":"concurrency","concurrency":1,"requests":1}}
        })
        .to_string(),
    )
    .unwrap();
    let output = preflight_output(
        &stub_apiserver_with_overrides(overrides),
        &[
            "-o",
            "json",
            "--config",
            config.to_str().unwrap(),
            "--mode",
            "operator",
        ],
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
    let checks = report["checks"].as_array().unwrap();
    assert!(
        checks.iter().all(|check| check["message"].is_string()),
        "{report}"
    );
    assert_eq!(
        report["has_warnings"],
        checks.iter().any(|check| check["status"] == "warn")
    );
    report
}

fn report_check<'a>(report: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    report["native"]["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == name)
        .unwrap()
}

fn preflight_output_with_server_metrics(server: &str, enabled: bool) -> Output {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("planned.json");
    std::fs::write(
        &config,
        serde_json::json!({
            "schemaVersion":"2.0",
            "benchmark":{"model":"m", "endpoint":{"url":"http://127.0.0.1:9"},
                "dataset":{"prompts":{"isl":8,"osl":4}},
                "phases":{"type":"concurrency","concurrency":1,"requests":1},
                "serverMetrics":{"enabled":enabled}}
        })
        .to_string(),
    )
    .unwrap();
    preflight_output(
        server,
        &["-o", "json", "--config", config.to_str().unwrap()],
    )
}

#[test]
fn preflight_warns_that_128_lacks_server_metrics_failure_isolation() {
    let server = stub_apiserver_with_overrides(vec![(
        "/version",
        "200 OK",
        r#"{"major":"1","minor":"28+","gitVersion":"v1.28.15-gke.1"}"#,
    )]);
    let output = preflight_output_with_server_metrics(&server, true);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
    let native = report_check(&report, "kubernetes_version");
    assert_eq!(native["severity"], "warn");
    assert_eq!(native["ok"], false);
    assert_eq!(
        native["message"],
        "Kubernetes v1.28.15-gke.1 supports runs with server metrics disabled; server metrics failure isolation requires Kubernetes 1.29+."
    );
    assert_eq!(
        native["hints"],
        serde_json::json!(["Upgrade to Kubernetes 1.29+ or set serverMetrics.enabled=false"])
    );
    let public = report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == "kubernetes_version")
        .unwrap();
    assert_eq!(public["status"], "warn");
    assert_eq!(public["message"], native["message"]);
}

#[test]
fn preflight_128_sidecar_warning_matches_the_oracle_without_workload() {
    let server = stub_apiserver_with_overrides(vec![(
        "/version",
        "200 OK",
        r#"{"major":"1","minor":"28+","gitVersion":"v1.28.15-gke.1"}"#,
    )]);
    for output in [
        preflight_json(&server),
        preflight_output_with_server_metrics(&server, false),
    ] {
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
        let native = report_check(&report, "kubernetes_version");
        assert_eq!(native["severity"], "warn");
        assert_eq!(native["ok"], false);
        assert_eq!(
            native["message"],
            "Kubernetes v1.28.15-gke.1 supports runs with server metrics disabled; server metrics failure isolation requires Kubernetes 1.29+."
        );
    }
}

#[test]
fn preflight_129_does_not_warn_when_server_metrics_is_enabled() {
    let server = stub_apiserver_with_overrides(vec![(
        "/version",
        "200 OK",
        r#"{"major":"1","minor":"29","gitVersion":"v1.29.0"}"#,
    )]);
    let output = preflight_output_with_server_metrics(&server, true);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
    let native = report_check(&report, "kubernetes_version");
    assert_eq!(native["severity"], "error");
    assert_eq!(native["ok"], true);
    assert_eq!(native["message"], "Kubernetes v1.29.0 (1.24+ required)");
}

#[test]
fn planned_operator_consumes_effective_probe_settings_not_direct_estimates() {
    let pods = producer_pods(vec![
        producer_pod("operator", "producer-uid"),
        serde_json::json!({
            "metadata":{"name":"helm-hook","namespace":"operator-ns"},
            "spec":{"containers":[{"name":"test","image":"test:1"}]},
            "status":{"phase":"Running","conditions":[{"type":"Ready","status":"True"}]}
        }),
    ]);
    let nodes = r#"{"apiVersion":"v1","kind":"NodeList","items":[{"metadata":{"name":"n1"},"status":{"conditions":[{"type":"Ready","status":"True"}],"allocatable":{"cpu":"4","memory":"256Gi","pods":"200"}}}]}"#;
    for (cpu, outcome) in [
        ("3350m", "placement_found"),
        ("5", "no_placement_found"),
        ("+3350000000n", "placement_found"),
    ] {
        let mut probe: serde_json::Value = serde_json::from_str(OPERATOR_PROBE).unwrap();
        probe["workload_resources"]["resources"]["workerGroup"]["cpu"] = cpu.into();
        let report = planned_operator_report(
            vec![
                ("/api/v1/pods?", "200 OK", pods),
                (
                    "/proxy/healthz",
                    "200 OK",
                    Box::leak(probe.to_string().into_boxed_str()),
                ),
                ("/api/v1/nodes", "200 OK", nodes),
            ],
            "burstable",
        );
        assert_eq!(
            report_check(&report, "operator_projection")["ok"],
            true,
            "{report}"
        );
        assert_eq!(
            report_check(&report, "request_fit")["outcome"],
            outcome,
            "{report}"
        );
        assert_eq!(
            report_check(&report, "image_pull_projection")["ok"],
            true,
            "{report}"
        );
    }
}

#[test]
fn planned_operator_unknown_probes_never_fall_back_to_direct_geometry() {
    let pods = producer_pods(vec![producer_pod("operator", "producer-uid")]);
    for (status, probe, outcome) in [
        (
            "403 Forbidden",
            r#"{"kind":"Status","apiVersion":"v1","status":"Failure","code":403}"#,
            "forbidden",
        ),
        ("404 Not Found", NOT_FOUND, "unknown"),
        (
            "200 OK",
            r#"{"workload_resources":{"schemaVersion":1,"available":false}}"#,
            "unknown",
        ),
        (
            "200 OK",
            r#"{"workload_resources":{"schemaVersion":2,"available":false}}"#,
            "unknown",
        ),
    ] {
        let report = planned_operator_report(
            vec![
                ("/api/v1/pods?", "200 OK", pods),
                ("/proxy/healthz", status, probe),
            ],
            "burstable",
        );
        let check = report_check(&report, "operator_projection");
        assert_eq!(check["ok"], false, "{report}");
        assert_eq!(check["outcome"], outcome, "{report}");
        assert_eq!(
            report_check(&report, "request_fit")["outcome"],
            "unknown",
            "{report}"
        );
    }
    let report =
        planned_operator_report(vec![("/api/v1/pods?", "200 OK", EMPTY_LIST)], "burstable");
    assert_eq!(
        report_check(&report, "operator_projection")["outcome"],
        "unknown",
        "{report}"
    );
    let report = planned_operator_report(vec![("/api/v1/pods?", "200 OK", EMPTY_LIST)], "none");
    assert_eq!(
        report_check(&report, "operator_projection")["ok"],
        true,
        "{report}"
    );
    assert_eq!(
        report_check(&report, "request_fit")["outcome"],
        "placement_found",
        "{report}"
    );
}

#[test]
fn planned_operator_rejects_replaced_or_conflicting_producers() {
    let pods = producer_pods(vec![producer_pod("operator", "producer-uid")]);
    let replacement = Box::leak(
        producer_pod("operator", "replacement")
            .to_string()
            .into_boxed_str(),
    );
    let report = planned_operator_report(
        vec![
            ("/api/v1/pods?", "200 OK", pods),
            (
                "/pods/operator:8080/proxy/healthz",
                "200 OK",
                OPERATOR_PROBE,
            ),
            ("/pods/operator", "200 OK", replacement),
        ],
        "burstable",
    );
    assert_eq!(
        report_check(&report, "operator_projection")["outcome"],
        "unknown",
        "{report}"
    );
    let pods = producer_pods(vec![
        producer_pod("operator-a", "producer-uid"),
        producer_pod("operator-b", "producer-uid"),
    ]);
    let conflicting = Box::leak(OPERATOR_PROBE.replace("3350m", "5").into_boxed_str());
    let report = planned_operator_report(
        vec![
            ("/api/v1/pods?", "200 OK", pods),
            ("/pods/operator-b:8080/proxy/healthz", "200 OK", conflicting),
        ],
        "burstable",
    );
    assert_eq!(
        report_check(&report, "operator_projection")["outcome"],
        "unknown",
        "{report}"
    );
}

#[test]
fn public_preflight_distinguishes_quota_limit_overflow_from_unknown_accounting() {
    let pods = producer_pods(vec![producer_pod("operator", "producer-uid")]);
    let defaults = r#"{"apiVersion":"v1","kind":"LimitRangeList","items":[{"metadata":{"name":"defaults"},"spec":{"limits":[{"type":"Container","default":{"cpu":"100m"},"defaultRequest":{"cpu":"100m"}}]}}]}"#;
    for (hard, scope, status, expected) in [
        ("1", false, true, "exceeded"),
        ("64", false, true, "within_snapshot"),
        ("1", true, true, "unknown"),
        ("64", false, false, "unknown"),
    ] {
        let mut quota =
            serde_json::json!({"metadata":{"name":"quota"},"spec":{"hard":{"limits.cpu":hard}}});
        if scope {
            quota["spec"]["scopes"] = serde_json::json!(["BestEffort"]);
        }
        if status {
            quota["status"] =
                serde_json::json!({"hard":{"limits.cpu":hard},"used":{"limits.cpu":"0"}});
        }
        let quotas = Box::leak(
            serde_json::json!({"apiVersion":"v1","kind":"ResourceQuotaList","items":[quota]})
                .to_string()
                .into_boxed_str(),
        );
        let report = planned_operator_report(
            vec![
                ("/api/v1/pods?", "200 OK", pods),
                ("/resourcequotas", "200 OK", quotas),
                ("/limitranges", "200 OK", defaults),
            ],
            "guaranteed",
        );
        assert_eq!(
            report_check(&report, "quota_capacity")["outcome"],
            expected,
            "{report}"
        );
    }
}

#[test]
fn public_preflight_preserves_pod_level_resources_in_active_inventory() {
    let pods = producer_pods(vec![
        producer_pod("operator", "producer-uid"),
        serde_json::json!({
            "metadata":{"name":"busy","namespace":"bench"},
            "spec":{"nodeName":"n1","resources":{"requests":{"cpu":"64"}},"containers":[{"name":"c","resources":{"requests":{"cpu":"1"}}}]},
            "status":{"phase":"Running"}
        }),
    ]);
    let report = planned_operator_report(vec![("/api/v1/pods?", "200 OK", pods)], "burstable");
    assert_eq!(
        report_check(&report, "request_fit")["outcome"],
        "unknown",
        "{report}"
    );
    let report = planned_operator_report_with_template(
        vec![(
            "/api/v1/pods?",
            "200 OK",
            producer_pods(vec![producer_pod("operator", "producer-uid")]),
        )],
        "burstable",
        serde_json::json!({"extraPodSpec":{"resources":{"requests":{"cpu":"64"}}}}),
    );
    assert_eq!(
        report_check(&report, "request_fit")["outcome"],
        "unknown",
        "{report}"
    );
}

#[test]
fn secret_and_service_account_verdicts_have_independent_authority() {
    let pods = producer_pods(vec![producer_pod("operator", "producer-uid")]);
    let forbidden = r#"{"kind":"Status","apiVersion":"v1","status":"Failure","code":403}"#;
    let report = planned_operator_report(
        vec![
            ("/api/v1/pods?", "200 OK", pods),
            ("/serviceaccounts", "403 Forbidden", forbidden),
        ],
        "burstable",
    );
    assert_eq!(
        report_check(&report, "service_account_projection")["outcome"],
        "unknown",
        "{report}"
    );
    assert_eq!(
        report_check(&report, "referenced_secrets")["ok"],
        true,
        "{report}"
    );
    assert_eq!(
        report_check(&report, "image_pull_projection")["ok"],
        true,
        "{report}"
    );
    let report = planned_operator_report_with_template(
        vec![
            ("/api/v1/pods?", "200 OK", pods),
            ("/secrets", "403 Forbidden", forbidden),
        ],
        "burstable",
        serde_json::json!({"serviceAccountName":"missing"}),
    );
    assert_eq!(
        report_check(&report, "service_account_projection")["outcome"],
        "missing",
        "{report}"
    );
    assert_eq!(
        report_check(&report, "referenced_secrets")["ok"],
        false,
        "{report}"
    );
    let accounts = r#"{"apiVersion":"v1","kind":"ServiceAccountList","items":[{"metadata":{"name":"typed"}},{"metadata":{"name":"actual"}}]}"#;
    let report = planned_operator_report_with_template(
        vec![
            ("/api/v1/pods?", "200 OK", pods),
            ("/serviceaccounts", "200 OK", accounts),
        ],
        "burstable",
        serde_json::json!({"serviceAccountName":"typed","extraPodSpec":{"serviceAccountName":"actual"}}),
    );
    assert_eq!(
        report_check(&report, "service_account_projection")["outcome"],
        "binding_mismatch",
        "{report}"
    );
}

#[test]
fn public_planned_secret_checks_use_final_init_and_projected_keys_with_optionality() {
    let pods = producer_pods(vec![producer_pod("operator", "producer-uid")]);
    for (key, optional, expected) in [
        (".dockerconfigjson", false, true),
        ("missing", false, false),
        ("missing", true, true),
        ("", true, false),
    ] {
        let template = serde_json::json!({
            "initContainers":[{"name":"inputs","image":"init:test","envFrom":[{"secretRef":{"name":"nvcr-pull"}}],
                "env":[{"name":"INPUT","valueFrom":{"secretKeyRef":{"name":"nvcr-pull","key":key,"optional":optional}}}]}],
            "extraPodSpec":{"volumes":[{"name":"inputs","projected":{"sources":[{"secret":{"name":"nvcr-pull","optional":optional,"items":[{"key":key,"path":"input"}]}}]}}]}
        });
        let report = planned_operator_report_with_template(
            vec![("/api/v1/pods?", "200 OK", pods)],
            "burstable",
            template,
        );
        assert_eq!(
            report_check(&report, "referenced_secrets")["ok"],
            expected,
            "{report}"
        );
    }
}

#[test]
fn fresh_namespace_succeeds_without_fabricating_workload_evidence() {
    let server = stub_apiserver_with_overrides(vec![
        ("/namespaces/bench/aiperfjobs", "200 OK", EMPTY_LIST),
        ("/namespaces/bench/aiperfsweeps", "200 OK", EMPTY_LIST),
        ("/namespaces/bench/jobsets", "200 OK", EMPTY_LIST),
        ("/api/v1/pods", "200 OK", EMPTY_LIST),
        (
            "/version",
            "200 OK",
            r#"{"major":"1","minor":"24","gitVersion":"v1.24.0"}"#,
        ),
    ]);
    let output = preflight_json(&server);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON report");
    assert!(output.status.success(), "{report}");
    assert_eq!(report["passed"], true);
    for name in [
        "request_fit",
        "limit_range",
        "quota_capacity",
        "image_pull_projection",
        "referenced_secrets",
    ] {
        let check = report["native"]["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == name)
            .unwrap();
        assert_eq!(check["ok"], false, "{check}");
        assert!(
            check["skipped"].as_str().unwrap().contains("--config"),
            "{check}"
        );
    }
}

#[test]
fn planned_config_checks_free_capacity_and_mode_specific_submission_permissions() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("benchmark.yaml");
    std::fs::write(&config, "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: 'http://127.0.0.1:9'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n").unwrap();
    for mode in ["operator", "direct"] {
        let pods = if mode == "operator" {
            producer_pods(vec![producer_pod("operator", "producer-uid")])
        } else {
            EMPTY_LIST
        };
        let server = stub_apiserver_with_overrides(vec![
            ("labelSelector=", "200 OK", pods),
            ("/namespaces/bench/aiperfjobs", "200 OK", EMPTY_LIST),
            ("/namespaces/bench/aiperfsweeps", "200 OK", EMPTY_LIST),
            ("/namespaces/bench/jobsets", "200 OK", EMPTY_LIST),
            ("/api/v1/pods", "200 OK", EMPTY_LIST),
        ]);
        let output = preflight_output(
            &server,
            &[
                "-o",
                "json",
                "--config",
                config.to_str().unwrap(),
                "--image",
                "aiperf:test",
                "--mode",
                mode,
            ],
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&output.stderr)));
        assert!(output.status.success(), "{report}");
        let checks = report["native"]["checks"].as_array().unwrap();
        let fit = checks
            .iter()
            .find(|check| check["name"] == "request_fit")
            .unwrap();
        assert_eq!(fit["outcome"], "placement_found", "{report}");
        let rbac = checks
            .iter()
            .find(|check| check["name"] == "rbac_required_verbs")
            .unwrap();
        let expected = if mode == "operator" {
            "aiperfjobs"
        } else {
            "secrets"
        };
        assert!(
            rbac["permissions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|permission| permission["verb"] == "create"
                    && permission["resource"] == expected)
        );
    }
}

#[test]
fn explicit_submission_denial_and_unverifiable_reviews_are_distinct() {
    for (status, body, outcome) in [
        (
            "200 OK",
            r#"{"apiVersion":"authorization.k8s.io/v1","kind":"SelfSubjectAccessReview","status":{"allowed":false}}"#,
            "denied",
        ),
        ("500 Internal Server Error", INTERNAL_ERROR, "unknown"),
    ] {
        let server =
            stub_apiserver_with_overrides(vec![("selfsubjectaccessreviews", status, body)]);
        let output = preflight_json(&server);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let check = report["native"]["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "rbac_required_verbs")
            .unwrap();
        assert_eq!(check["outcome"], outcome, "{report}");
        assert_eq!(
            check["severity"],
            if outcome == "denied" { "error" } else { "warn" }
        );
    }
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn preflight_json(server: &str) -> Output {
    preflight_output(server, &["-o", "json"])
}

fn preflight_output(server: &str, extra: &[&str]) -> Output {
    let mut args = vec!["kube", "preflight", "-n", "bench"];
    args.extend_from_slice(extra);
    native_output(server, &args)
}

fn native_output(server: &str, args: &[&str]) -> Output {
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env_remove("KUBERNETES_SERVICE_HOST")
        .env_remove("KUBERNETES_SERVICE_PORT")
        .env("PATH", empty_path.path())
        .env("KUBECONFIG", &kubeconfig)
        .env(
            "AIPERF_LAST_KUBE_BENCHMARK_PATH",
            dir.path().join("last-benchmark.json"),
        )
        .env("NO_PROXY", "*")
        .stdin(std::process::Stdio::null());
    for proxy in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        command.env_remove(proxy);
    }
    command.output().expect("run native aiperf binary")
}

#[test]
fn operator_readiness_is_reported_by_the_public_preflight_flow() {
    for (phase, ready, deleting, expected) in [
        ("Running", Some("True"), false, true),
        ("Running", Some("True"), true, false),
        ("Pending", Some("True"), false, false),
        ("Running", None, false, false),
        ("Running", Some("False"), false, false),
    ] {
        let body = serde_json::json!({"apiVersion":"v1","kind":"PodList","items":[{
            "metadata":{"name":"operator","namespace":"operator-ns",
                "deletionTimestamp":deleting.then_some("2026-10-21T00:00:00Z")},
            "spec":{"containers":[{"name":"operator","image":"operator:test"}]},
            "status":{"phase":phase,"conditions":ready.map(|value| vec![serde_json::json!({"type":"Ready","status":value})])}
        }]}).to_string();
        let server = stub_apiserver_with_overrides(vec![(
            "/api/v1/pods?",
            "200 OK",
            Box::leak(body.into_boxed_str()),
        )]);
        let output = preflight_json(&server);
        let report: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("public JSON report");
        let check = report["native"]["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "aiperf_operator")
            .expect("registered operator check");
        assert_eq!(check["ok"], expected, "{report}");
        assert_eq!(check["severity"], "warn", "{report}");
        if !expected {
            let text = preflight_output(&server, &[]);
            assert!(String::from_utf8_lossy(&text.stdout).contains("WARN aiperf_operator:"));
        }
    }
}

#[test]
fn operator_readiness_excludes_helm_hooks_and_requires_a_reconciler_container() {
    let mut hook = producer_pod("aiperf-operator-test-health", "hook-uid");
    hook["metadata"]["labels"] = serde_json::json!({"app.kubernetes.io/name":"aiperf-operator", "app.kubernetes.io/component":"test"});
    hook["metadata"]["annotations"] = serde_json::json!({"helm.sh/hook":"test"});
    hook["spec"]["containers"][0]["name"] = "health-check".into();
    let mut hook_named_operator = hook.clone();
    hook_named_operator["spec"]["containers"][0]["name"] = "operator".into();
    let mut unrelated = hook.clone();
    unrelated["metadata"]
        .as_object_mut()
        .unwrap()
        .remove("annotations");
    unrelated["metadata"]
        .as_object_mut()
        .unwrap()
        .remove("labels");
    for (pods, expected) in [
        (vec![hook.clone()], false),
        (vec![hook_named_operator], false),
        (vec![unrelated], false),
        (vec![hook, producer_pod("reconciler", "real-uid")], true),
    ] {
        let server =
            stub_apiserver_with_overrides(vec![("/api/v1/pods?", "200 OK", producer_pods(pods))]);
        let output = preflight_json(&server);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            report_check(&report, "aiperf_operator")["ok"],
            expected,
            "{report}"
        );
    }
}

#[test]
fn planned_operator_checks_init_image_and_pull_policy_independently() {
    for (image, policy, expected) in [
        ("invalid image", "IfNotPresent", false),
        ("prepare:test", "NotAPolicy", false),
        ("prepare:test", "IfNotPresent", true),
    ] {
        let report = planned_operator_report_with_template(
            vec![],
            "none",
            serde_json::json!({
                "initContainers":[{"name":"prepare", "image":image, "imagePullPolicy":policy}]
            }),
        );
        assert_eq!(
            report_check(&report, "operator_projection")["ok"],
            true,
            "{report}"
        );
        assert_eq!(
            report_check(&report, "image_pull_projection")["ok"],
            expected,
            "{report}"
        );
    }
}

#[test]
fn operator_readiness_missing_forbidden_and_unverifiable_are_advisory() {
    for (path, status, body, message) in [
        (
            "/api/v1/pods?",
            "200 OK",
            r#"{"apiVersion":"v1","kind":"PodList","items":[]}"#,
            "no operator pod found",
        ),
        (
            "/api/v1/pods?",
            "403 Forbidden",
            r#"{"kind":"Status","apiVersion":"v1","status":"Failure","code":403,"message":"sensitive-do-not-reflect"}"#,
            "forbidden",
        ),
        (
            "/api/v1/pods?",
            "500 Internal Server Error",
            INTERNAL_ERROR,
            "could not be verified",
        ),
        (
            "/customresourcedefinitions/aiperfjobs.aiperf.nvidia.com",
            "404 Not Found",
            NOT_FOUND,
            "CRD not found",
        ),
        (
            "/customresourcedefinitions/aiperfjobs.aiperf.nvidia.com",
            "403 Forbidden",
            r#"{"kind":"Status","apiVersion":"v1","status":"Failure","code":403}"#,
            "could not be verified",
        ),
    ] {
        let server = stub_apiserver_with_overrides(vec![(path, status, body)]);
        let output = preflight_json(&server);
        let report: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("public JSON report");
        let check = report["native"]["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "aiperf_operator")
            .unwrap();
        assert_eq!(check["ok"], false);
        assert_eq!(check["severity"], "warn");
        assert!(
            check["message"].as_str().unwrap().contains(message),
            "{check}"
        );
        assert!(!check.to_string().contains("sensitive-do-not-reflect"));
    }
}

#[test]
fn operator_profile_warns_without_silently_changing_route() {
    for mode in [None, Some("--operator")] {
        let server = stub_apiserver_with_overrides(vec![(
            "/api/v1/pods?",
            "403 Forbidden",
            r#"{"kind":"Status","apiVersion":"v1","status":"Failure","code":403}"#,
        )]);
        let mut args = vec![
            "kube",
            "profile",
            "-n",
            "bench",
            "--name",
            "readiness-proof",
            "--model",
            "m",
            "--url",
            "http://127.0.0.1:9",
        ];
        args.extend(mode);
        let output = native_output(&server, &args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert!(stderr.contains("WARN AIPerf Operator:"), "{stderr}");
        let response: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("CR submission response");
        assert_eq!(response["kind"], "AIPerfJob");
    }
}

#[test]
fn operator_sweep_warns_and_still_submits_the_explicit_cr_route() {
    let server = stub_apiserver_with_overrides(vec![(
        "/api/v1/pods?",
        "200 OK",
        r#"{"apiVersion":"v1","kind":"PodList","items":[]}"#,
    )]);
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("sweep.yaml");
    std::fs::write(&config, "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: http://127.0.0.1:9}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n").unwrap();
    let output = native_output(
        &server,
        &[
            "kube",
            "sweep",
            "-n",
            "bench",
            "--name",
            "readiness-proof",
            "--config",
            config.to_str().unwrap(),
        ],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("WARN AIPerf Operator:"), "{stderr}");
    let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["kind"], "AIPerfSweep");
}

/// With pod-level `imagePullSecrets` + a matching registry secret
/// in the namespace, the operator-view `image_pull_projection` must PASS for
/// a registry-qualified image. The wrong-level (top-level spec) read never
/// sees the secrets, so it fails closed even here.
#[test]
fn preflight_image_pull_projection_reads_pod_level_pull_secrets() {
    let server = stub_apiserver();
    let output = preflight_json(&server);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!("the preflight report must be JSON: {error}\nstdout: {stdout}\nstderr: {stderr}")
    });
    let projection = report["native"]["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .find(|check| check["name"] == "image_pull_projection")
        .unwrap_or_else(|| panic!("the report must carry image_pull_projection: {stdout}"));
    assert_eq!(
        projection["ok"], true,
        "pod-level imagePullSecrets must satisfy the projection \
         (the top-level spec read never sees them): {stdout}"
    );
}

/// The `aiperf_crd_access` and `jobset_access` checks must
/// reflect the real list outcomes — never vacuous `true`, never a collapse
/// of the whole report. A 500 on each list must fail exactly its own check.
#[test]
fn preflight_list_failures_fail_their_own_checks() {
    let server = stub_apiserver_with_faults(&["/namespaces/bench/aiperfjobs"]);
    let output = preflight_json(&server);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let report: serde_json::Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|error| panic!("report must be JSON: {error}\n{stdout}"));
    let check = |name: &str| {
        report["native"]["checks"]
            .as_array()
            .expect("checks array")
            .iter()
            .find(|check| check["name"] == name)
            .unwrap_or_else(|| panic!("report must carry {name}: {stdout}"))["ok"]
            .clone()
    };
    assert_eq!(
        check("aiperf_crd_access"),
        false,
        "a failing AIPerfJob list must fail aiperf_crd_access: {stdout}"
    );

    let server = stub_apiserver_with_faults(&["/namespaces/bench/jobsets"]);
    let output = preflight_json(&server);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!("report must be JSON: {error}\nstdout: {stdout}\nstderr: {stderr}")
    });
    let jobset_access = report["native"]["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .find(|check| check["name"] == "jobset_access")
        .unwrap_or_else(|| panic!("report must carry jobset_access: {stdout}"))["ok"]
        .clone();
    assert_eq!(
        jobset_access, false,
        "a failing JobSet list must fail jobset_access: {stdout}"
    );
}

/// An API error must surface as the REAL error — never a
/// fabricated connectivity failure. A 403-forbidden namespace read must name
/// its actual cause.
#[test]
fn preflight_api_errors_surface_the_real_error() {
    let server = stub_apiserver_with_faults(&["/api/v1/namespaces/bench"]);
    let output = preflight_json(&server);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !output.status.success(),
        "a 403 on the namespace read must fail the preflight: {stdout}{stderr}"
    );
    let combined = format!("{stdout}{stderr}");
    assert!(
        combined.contains("500")
            || combined.contains("Internal Server Error")
            || combined.contains("Failure"),
        "the failure must surface the real API error, got: {combined}"
    );
    assert!(
        !combined.contains(r#"[{"name":"connectivity","severity":"error","ok":false"#),
        "the failure must NOT collapse into a fabricated connectivity check: {combined}"
    );
}

/// The text report must name the FAILING check, not checks[0].
/// A forbidden RBAC review must print `rbac_required_verbs` in the verdict.
#[test]
fn preflight_text_report_names_the_failing_check() {
    let server = stub_apiserver_with_faults(&["selfsubjectaccessreviews"]);
    let output = preflight_output(&server, &["-o", "text"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("rbac_required_verbs"),
        "the text report must name the failing check, got: {stdout}"
    );
}

/// With an unreachable cluster the preflight leaf must still EMIT the report
/// — connectivity false with the real error, every later check present and
/// honestly marked skipped — and exit 1. The oracle's dispatcher never dies on
/// a single check failure,
/// so a swallowed /version error
/// must not abort the report.
#[test]
fn preflight_json_reports_connectivity_failure_when_the_cluster_is_unreachable() {
    // Nothing listens on 127.0.0.1:1 — a real connection refusal.
    let output = preflight_json("http://127.0.0.1:1");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an unreachable cluster fails the preflight (exit 1)\nstdout: {stdout}\nstderr: {stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!(
            "the JSON report must still print on a dead cluster: {error}\nstdout: {stdout}\nstderr: {stderr}"
        )
    });
    assert_eq!(report["passed"], false);
    assert!(report["has_warnings"].is_boolean());
    let checks = report["native"]["checks"].as_array().expect("checks array");
    for check in report["checks"].as_array().unwrap() {
        assert_eq!(
            check.as_object().unwrap().len(),
            6,
            "oracle check keys must be exact: {check}"
        );
        assert!(
            matches!(
                check["status"].as_str(),
                Some("pass" | "fail" | "warn" | "skip" | "info")
            ),
            "{check}"
        );
        assert!(check["message"].is_string(), "{check}");
        assert!(check["details"].is_array(), "{check}");
        assert!(check["hints"].is_array(), "{check}");
        assert!(
            check["duration_ms"].is_null() || check["duration_ms"].is_number(),
            "{check}"
        );
    }
    let connectivity = checks
        .iter()
        .find(|check| check["name"] == "connectivity")
        .expect("the connectivity check must be present");
    assert_eq!(connectivity["ok"], false);
    assert_eq!(connectivity["severity"], "error");
    assert!(
        checks.iter().all(|check| check["outcome"].is_string()),
        "{report}"
    );
    assert_eq!(connectivity["outcome"], "unknown");
    assert_eq!(
        report_check(&report, "kubernetes_version")["outcome"],
        "not_evaluated"
    );
    assert!(
        connectivity["error"]
            .as_str()
            .is_some_and(|note| !note.is_empty()),
        "the connectivity check names the real connection error: {connectivity}"
    );
    // Remote dataset diagnostics do not require cluster connectivity. With no
    // remote source they explicitly skip; all cluster checks remain unrun.
    let remote = report_check(&report, "Remote Datasets");
    assert_eq!(remote["status"], "skip");
    assert_eq!(remote["outcome"], "not_evaluated");
    let expected_order = [
        "connectivity",
        "kubernetes_version",
        "Remote Datasets",
        "namespace",
        "aiperf_crd_access",
        "jobset_access",
        "crd_definitions",
        "controller_projection",
        "aiperf_operator",
        "rbac_required_verbs",
        "jobset_controller",
        "coredns_controller",
        "network_policies",
        "schedulable_nodes",
        "workload_visibility",
        "quota_capacity",
        "limit_range",
        "referenced_secrets",
        "image_pull_projection",
        "request_fit",
        "endpoint_projection",
        "endpoint_readiness",
        "endpoint_reachability",
        "endpoint_http_readiness",
        "target_endpoint_binding",
    ];
    let names: Vec<&str> = checks
        .iter()
        .filter_map(|check| check["name"].as_str())
        .collect();
    assert_eq!(
        names, expected_order,
        "the ordered check list is the preflight contract"
    );
    for name in &expected_order[3..] {
        let check = &checks[names.iter().position(|n| *n == *name).expect("present")];
        assert_eq!(check["ok"], false, "{name}");
        assert_eq!(check["outcome"], "not_evaluated", "{check}");
        assert!(
            check["skipped"]
                .as_str()
                .is_some_and(|note| note.contains("unreachable")),
            "{name}: the unrun state must be marked honestly: {check}"
        );
    }
}

/// On a direct-only cluster (no AIPerf CRDs installed) the
/// operator-CRD checks are advisory — the oracle's check_aiperf_operator
/// WARNs ("Direct mode still works without it, hence WARN rather than FAIL")
/// while native hard-failed the whole report.
/// The demotion is scoped: it applies only when the AIPerf CRDs are absent
/// (404 NotFound), never to a real API error, and the JobSet CRD checks stay
/// error-severity (direct mode needs JobSet).
#[test]
fn preflight_marks_missing_aiperf_crds_warn_not_error() {
    let server = stub_apiserver_without_crd_paths(&["/aiperfjobs", "/aiperfsweeps"]);
    let output = preflight_json(&server);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!("the report must be JSON: {error}\nstdout: {stdout}\nstderr: {stderr}")
    });
    let checks = report["native"]["checks"].as_array().expect("checks array");
    let find = |name: &str| {
        checks
            .iter()
            .find(|check| check["name"] == name)
            .unwrap_or_else(|| panic!("report must carry {name}: {stdout}"))
    };
    for name in [
        "aiperf_crd_access",
        "crd_definitions",
        "controller_projection",
    ] {
        let check = find(name);
        assert_eq!(check["ok"], false, "{name}: the CRDs really are absent");
        assert_eq!(
            check["severity"], "warn",
            "{name}: a missing AIPerf operator CRD set is advisory on the direct path (oracle WARN): {check}"
        );
    }
    // The JobSet CRD is present on this stub; the demotion must not leak into
    // the connectivity/RBAC checks, which ran healthy.
    assert_eq!(find("connectivity")["ok"], true);
    assert_eq!(find("jobset_access")["ok"], true);
}

/// With the JobSet CRD installed but
/// NO JobSet controller deployment in either discovery namespace, JobSets
/// would be accepted yet never reconciled — every benchmark hangs with no
/// pods. The oracle CLI's `check_jobset_controller` FAILed "JobSet
/// controller not found" and exited 1; the
/// native check must gate the same way. Found-but-unready and unverifiable
/// discovery stay advisory (oracle WARN/SKIP).
#[test]
fn missing_jobset_controller_gates_native_preflight() {
    const EMPTY_DEPLOYMENTS: &str = r#"{"apiVersion":"apps/v1","kind":"DeploymentList","metadata":{"resourceVersion":"1"},"items":[]}"#;
    let server = stub_apiserver_with_overrides(vec![
        (
            "/namespaces/jobset-system/deployments",
            "200 OK",
            EMPTY_DEPLOYMENTS,
        ),
        (
            "/namespaces/kube-system/deployments",
            "200 OK",
            EMPTY_DEPLOYMENTS,
        ),
    ]);
    let output = preflight_json(&server);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a missing JobSet controller must gate the preflight (exit 1)\nstdout: {stdout}\nstderr: {stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!("the report must be JSON: {error}\nstdout: {stdout}\nstderr: {stderr}")
    });
    assert_eq!(report["passed"], false, "{stdout}");
    let check = report_check(&report, "jobset_controller");
    assert_eq!(check["severity"], "error", "{check}");
    assert_eq!(check["ok"], false, "{check}");
    assert_eq!(check["outcome"], "missing", "{check}");
    let projected = report["checks"]
        .as_array()
        .expect("oracle-shaped checks")
        .iter()
        .find(|check| check["name"] == "jobset_controller")
        .expect("the oracle projection carries jobset_controller");
    assert_eq!(projected["status"], "fail", "{projected}");
    // The text verdict names the failing check, never checks[0].
    let text = preflight_output(
        &stub_apiserver_with_overrides(vec![
            (
                "/namespaces/jobset-system/deployments",
                "200 OK",
                EMPTY_DEPLOYMENTS,
            ),
            (
                "/namespaces/kube-system/deployments",
                "200 OK",
                EMPTY_DEPLOYMENTS,
            ),
        ]),
        &["-o", "text"],
    );
    let text_stdout = String::from_utf8_lossy(&text.stdout);
    assert!(
        text_stdout.contains("jobset_controller"),
        "the text verdict must name the failing check, got: {text_stdout}"
    );
}

/// The companion pin: a ready JobSet controller passes as `info` and never
/// gates — the restore only tightens the confirmed-absence arm.
#[test]
fn ready_jobset_controller_does_not_gate_preflight() {
    let server = stub_apiserver_with_overrides(vec![
        ("/namespaces/bench/aiperfjobs", "200 OK", EMPTY_LIST),
        ("/namespaces/bench/aiperfsweeps", "200 OK", EMPTY_LIST),
        ("/namespaces/bench/jobsets", "200 OK", EMPTY_LIST),
        ("/api/v1/pods", "200 OK", EMPTY_LIST),
    ]);
    let output = preflight_json(&server);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!("the report must be JSON: {error}\nstdout: {stdout}\nstderr: {stderr}")
    });
    let check = report_check(&report, "jobset_controller");
    assert_eq!(check["severity"], "info", "{check}");
    assert_eq!(check["ok"], true, "{check}");
    assert_eq!(check["outcome"], "ready", "{check}");
    assert!(
        output.status.success(),
        "a ready JobSet controller must not gate the preflight\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert_eq!(report["passed"], true, "{stdout}");
}

/// The demotion never masks a real error: a 500 on the AIPerf
/// list path — the CRDs installed but the API erroring — stays
/// error-severity. Only a genuine absence (404) demotes.
#[test]
fn preflight_keeps_aiperf_crd_access_error_severity_on_a_real_api_error() {
    let server = stub_apiserver_with_faults(&["/namespaces/bench/aiperfjobs"]);
    let output = preflight_json(&server);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let report: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("the report must be JSON");
    let check = report["native"]["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .find(|check| check["name"] == "aiperf_crd_access")
        .expect("the check must be present");
    assert_eq!(check["ok"], false);
    assert_eq!(
        check["severity"], "error",
        "a 500 is not 'not installed' — the demotion is 404-scoped: {check}"
    );
}

/// IP-literal endpoints are external targets, never in-cluster Service DNS:
/// an IPv6 host carries no dot and must not flip `target_endpoint_binding`
/// (or the paired `endpoint_readiness` gate) to error severity. Dotless and
/// `.svc` DNS names keep the genuine Service-binding gate.
#[test]
fn preflight_target_binding_scopes_service_dns_gating_to_dns_names() {
    for url in [
        "http://[::1]:9",
        "http://[2001:db8::1]:8080",
        "http://127.0.0.1:9",
    ] {
        let jobs = Box::leak(job_list_with_endpoint(url).into_boxed_str());
        let server =
            stub_apiserver_with_overrides(vec![("/namespaces/bench/aiperfjobs", "200 OK", jobs)]);
        let output = preflight_json(&server);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
        let binding = report_check(&report, "target_endpoint_binding");
        assert_eq!(binding["severity"], "info", "{url}: {binding}");
        assert_eq!(
            binding["outcome"], "external_target_not_applicable",
            "{url}: {binding}"
        );
        let readiness = report_check(&report, "endpoint_readiness");
        assert_eq!(readiness["severity"], "info", "{url}: {readiness}");
        assert_eq!(
            readiness["skipped"], "no selected cluster Service endpoint",
            "{url}: {readiness}"
        );
    }
    for url in [
        "http://modelservice:8000",
        "http://modelservice.bench.svc:8000",
    ] {
        let jobs = Box::leak(job_list_with_endpoint(url).into_boxed_str());
        let server =
            stub_apiserver_with_overrides(vec![("/namespaces/bench/aiperfjobs", "200 OK", jobs)]);
        let output = preflight_json(&server);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
        let binding = report_check(&report, "target_endpoint_binding");
        assert_eq!(binding["severity"], "error", "{url}: {binding}");
        assert_eq!(binding["outcome"], "unbound", "{url}: {binding}");
        assert_eq!(report["passed"], false, "{url}: {report}");
        assert!(!output.status.success(), "{url}");
    }
}
