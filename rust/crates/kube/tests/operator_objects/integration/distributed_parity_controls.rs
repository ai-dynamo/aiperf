// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controls against the CURRENT Python operator (ai-dynamo/aiperf at
//! da03753e8204471d88478e760821ea9bc168e235), covering vocabulary and the
//! operator-managed environment marker.
//!
//! `python_operator_vectors.rs` pins the final Python kopf operator, which
//! predates the `DatasetReady` condition and therefore cannot see the drift
//! these controls assert.

use aiperf_core::kubernetes_contracts::status::ConditionType;
use aiperf_kube::operator::objects::environment::ManifestEnvironment;
use aiperf_kube::operator::objects::jobset::ResourceMode;
use aiperf_kube::operator::objects::sweep::SweepControllerSpec;
use serde_json::json;

/// Every `ConditionType` member of the Python operator's `operator/status.py`
/// at da03753 (`DatasetReady` is absent from the final kopf operator).
const ORACLE_CONDITION_TYPES: [&str; 12] = [
    "ConfigValid",
    "EndpointReachable",
    "PreflightPassed",
    "ResourcesCreated",
    "WorkersReady",
    "BenchmarkRunning",
    "DatasetReady",
    "ResultsAvailable",
    "IndexUpdated",
    "PreflightHasWarnings",
    "Complete",
    "Failed",
];

#[test]
fn every_current_oracle_condition_type_is_in_the_native_vocabulary() {
    let missing: Vec<&str> = ORACLE_CONDITION_TYPES
        .iter()
        .copied()
        .filter(|name| ConditionType::parse(name).map(ConditionType::as_str) != Some(*name))
        .collect();
    assert!(
        missing.is_empty(),
        "native ConditionType lacks the oracle's condition types {missing:?}: a CR whose \
         dataset-manager failure is reported as `DatasetReady=False` (reason \
         `DatasetUnavailable`) is a foreign condition to the typed manager"
    );
}

#[test]
fn workers_stopped_is_a_native_only_condition_that_round_trips() {
    // The oracle has no `WorkersStopped`; the native shutdown handshake owns
    // it, so it must stay in the vocabulary and parse case-insensitively.
    assert_eq!(
        ConditionType::parse("WorkersStopped").map(ConditionType::as_str),
        Some("WorkersStopped")
    );
    assert_eq!(
        ConditionType::parse("workersstopped").map(ConditionType::as_str),
        Some("WorkersStopped")
    );
    assert!(
        !ORACLE_CONDITION_TYPES.contains(&"WorkersStopped"),
        "WorkersStopped must stay recorded as native-only; the oracle list above is the \
         set native must be a superset of"
    );
}

#[test]
fn the_sweep_controller_pod_does_not_carry_the_dead_operator_managed_marker() {
    // `AIPERF_OPERATOR_MANAGED=1` gated the Python in-process sweep
    // (`cli_runner/_multi_run.py::_reject_in_process_sweep_under_operator`).
    // Nothing in the native workspace reads it: the controller receives one
    // bare single-config `BenchmarkRun`, so the gate is structurally
    // unreachable and the variable promises behaviour that does not exist.
    let spec = SweepControllerSpec {
        name: "marker".to_owned(),
        namespace: "bench".to_owned(),
        sweep_uid: "sweep-uid".to_owned(),
        generation: 1,
        epoch: "1700000000".to_owned(),
        image: "aiperf:test".to_owned(),
        image_pull_policy: None,
        resource_mode: ResourceMode::Burstable,
        pod_template: json!({}),
        operator_base_url: "http://operator.test:9090".to_owned(),
        environment: ManifestEnvironment::default(),
    };
    let manifest = spec.to_k8s_manifest().to_string();
    assert!(
        !manifest.contains("AIPERF_OPERATOR_MANAGED"),
        "the sweep-controller JobSet renders AIPERF_OPERATOR_MANAGED, a variable no \
         native role reads; remove it (and its golden entry)"
    );
}

/// Credential canaries planted in places the persisted/served spec must redact:
/// recursive endpoint extras, request templates, server-metrics and GPU scrape
/// URLs, and exporter/sink URLs. `aiperf_core::config::redact::redact_input_config`
/// already redacts every one of these in the exported `input_config`; the
/// index copy (and, through it, the config and results routes) is the weaker
/// boundary.
const REDACTION_CANARIES: [&str; 11] = [
    "extra-key-canary",
    "extra-password-canary",
    "extra-url-canary",
    "template-token-canary",
    "scrape-userinfo-canary",
    "scrape-query-canary",
    "gpu-query-canary",
    "otel-canary",
    "mlflow-canary",
    "wandb-canary",
    "profiler-canary",
];

fn credential_bearing_extras() -> serde_json::Value {
    json!({
        "temperature": 0.2,
        "metadata": {"deep": {"api_key": "extra-key-canary"}},
        "tools": [{"auth": {"password": "extra-password-canary"}}],
        "image_url": "https://img.example/a.png?X-Amz-Signature=extra-url-canary",
    })
}

fn leaked(redacted: &serde_json::Value) -> Vec<&'static str> {
    let text = redacted.to_string();
    REDACTION_CANARIES
        .iter()
        .copied()
        .filter(|canary| text.contains(canary))
        .collect()
}

#[test]
fn the_persisted_spec_projection_redacts_extras_templates_scrape_and_sink_urls() {
    use aiperf_core::model::exchange::redact::redact_endpoint_spec;

    // The CR spelling (camelCase, under `benchmark`) and the snake_case model
    // dump (the benchmark at the root) both cross the persistence boundary.
    let cr = json!({"benchmark": {
        "endpoint": {
            "urls": ["http://127.0.0.1:1"],
            "extra": credential_bearing_extras(),
            "template": {"body": "{\"auth\":{\"token\":\"template-token-canary\"}}"},
            "serverProfiler": {"urls": ["http://p.example/?token=profiler-canary"]},
        },
        "endpointProfiles": {
            "secondary": {
                "apiKey": "extra-key-canary",
                "urls": ["https://user:extra-url-canary@example.com"],
                "extra": credential_bearing_extras(),
            }
        },
        "serverMetrics": {"urls": [
            "https://user:scrape-userinfo-canary@metrics.example:9400/metrics?token=scrape-query-canary",
        ]},
        "gpuTelemetry": {"urls": ["http://dcgm.example:9400/metrics?api_key=gpu-query-canary"]},
        "otel": {"metricsUrl": "https://collector.example/v1/metrics?token=otel-canary"},
        "mlflow": {"trackingUri": "https://user:mlflow-canary@mlflow.example"},
        "wandb": {"syncUrl": "https://wandb.example/?api_key=wandb-canary"},
    }});
    let snake = json!({
        "endpoint": {
            "urls": ["http://127.0.0.1:1"],
            "extra": credential_bearing_extras(),
            "template": {"body": "{\"auth\":{\"token\":\"template-token-canary\"}}"},
            "server_profiler": {"urls": ["http://p.example/?token=profiler-canary"]},
        },
        "server_metrics": {"urls": [
            "https://user:scrape-userinfo-canary@metrics.example:9400/metrics?token=scrape-query-canary",
        ]},
        "gpu_telemetry": {"urls": ["http://dcgm.example:9400/metrics?api_key=gpu-query-canary"]},
        "export": {
            "otel": {"endpoint": "https://collector.example/v1/metrics?token=otel-canary"},
            "mlflow": {"tracking_uri": "https://user:mlflow-canary@mlflow.example"},
            "wandb": {"sync_url": "https://wandb.example/?api_key=wandb-canary"},
        },
    });
    for (label, spec) in [("CR", cr), ("snake_case dump", snake)] {
        let redacted = redact_endpoint_spec(&spec);
        let leaks = leaked(&redacted);
        assert!(
            leaks.is_empty(),
            "{label}: the persisted spec projection leaked {leaks:?}: {redacted}"
        );
    }
}

/// Neighbours of the control above: redaction must stay value-targeted, so it
/// cannot pass by deleting whole sections, and the inline-records tombstone
/// must stay non-replayable.
#[test]
fn the_persisted_spec_projection_keeps_benign_content_and_the_inline_records_tombstone() {
    use aiperf_core::model::exchange::redact::redact_endpoint_spec;
    use aiperf_kube::runs_index::omit_inline_records_carrier;

    let spec = json!({
        "inlineRecords": {"version": 1, "json": "{\"secret\":\"records-canary\"}", "digest": "d"},
        "benchmark": {
            "endpoint": {"urls": ["http://127.0.0.1:1"], "extra": credential_bearing_extras()},
            "serverMetrics": {"urls": [
                "https://user:scrape-userinfo-canary@metrics.example:9400/metrics?token=scrape-query-canary",
            ]},
        },
    });
    let redacted = redact_endpoint_spec(&omit_inline_records_carrier(&spec));
    assert_eq!(redacted["inlineRecords"], "omitted-non-replayable");
    assert!(!redacted.to_string().contains("records-canary"));
    assert_eq!(
        redacted["benchmark"]["endpoint"]["extra"]["temperature"],
        0.2
    );
    let scrape = redacted["benchmark"]["serverMetrics"]["urls"][0]
        .as_str()
        .expect("scrape URL stays a string");
    assert!(
        scrape.contains("metrics.example:9400/metrics"),
        "redaction must keep the non-secret host and path: {scrape}"
    );
}

/// The persisted dataset-path projection only rewrites strings that carry a
/// URI scheme, so a credential-bearing reference authored without one (a bare
/// `host/path?X-Amz-Signature=...`) and presigned URLs kept in dataset
/// `options` persist verbatim. The canaries below are inert fixture strings.
#[test]
fn the_persisted_dataset_projection_redacts_scheme_less_and_option_urls() {
    use aiperf_core::model::exchange::redact::redact_endpoint_spec;

    let spec = json!({"benchmark": {"datasets": [
        {"type": "file", "path": "bucket.test/data.jsonl?X-Amz-Signature=ds-query-canary"},
        {"type": "file", "path": "/data/corpus.jsonl", "options": {
            "source_url": "https://bucket.test/x?X-Amz-Signature=ds-options-canary",
        }},
    ]}});
    let redacted = redact_endpoint_spec(&spec);
    let text = redacted.to_string();
    let leaked: Vec<&str> = ["ds-query-canary", "ds-options-canary"]
        .into_iter()
        .filter(|canary| text.contains(canary))
        .collect();
    assert!(
        leaked.is_empty(),
        "the persisted dataset projection leaked {leaked:?}: {text}"
    );
}

/// Neighbour: a legal local path that merely contains a colon and an `@` is
/// not a URL and must stay byte-stable, so the control above cannot pass by
/// rewriting every path.
#[test]
fn the_persisted_dataset_projection_keeps_local_paths_byte_stable() {
    use aiperf_core::model::exchange::redact::redact_endpoint_spec;

    let spec = json!({"benchmark": {"datasets": [
        {"type": "file", "path": "C:/corpus/user@corp.jsonl"},
        {"type": "file", "path": "/data/corpus.jsonl"},
    ]}});
    let redacted = redact_endpoint_spec(&spec);
    assert_eq!(
        redacted["benchmark"]["datasets"][0]["path"],
        "C:/corpus/user@corp.jsonl"
    );
    assert_eq!(
        redacted["benchmark"]["datasets"][1]["path"],
        "/data/corpus.jsonl"
    );
}

fn controller_spec_named(name: &str) -> SweepControllerSpec {
    SweepControllerSpec {
        name: name.to_owned(),
        namespace: "bench".to_owned(),
        sweep_uid: "sweep-uid".to_owned(),
        generation: 1,
        epoch: "1700000000".to_owned(),
        image: "aiperf:test".to_owned(),
        image_pull_policy: None,
        resource_mode: ResourceMode::Burstable,
        pod_template: json!({}),
        operator_base_url: "http://operator.test:9090".to_owned(),
        environment: ManifestEnvironment::default(),
    }
}

/// A sweep name of 230-253 characters is a valid object name, but the derived
/// `aiperf-sweep-controller-<name>` ServiceAccount/Role/RoleBinding name is not.
/// An apiserver rejection would read as a temporary failure and the
/// create handler would retry forever; the derived names are validated up front
/// so the sweep is refused permanently. 229 characters is the exact longest
/// name that can be provisioned.
#[test]
fn sweep_names_whose_derived_controller_names_overflow_are_refused_up_front() {
    use aiperf_kube::operator::objects::BuildError;

    assert_eq!(
        controller_spec_named(&"a".repeat(229)).validate_derived_names(),
        Ok(())
    );
    for length in [230, 234, 235, 253] {
        let error = controller_spec_named(&"a".repeat(length))
            .validate_derived_names()
            .expect_err("an overlong derived name must be refused");
        assert!(
            matches!(
                error,
                BuildError::SweepControllerNameTooLong | BuildError::StagingSecretNameTooLong
            ),
            "{length}: {error}"
        );
        assert!(
            error.to_string().contains("cannot be provisioned"),
            "{length}: the refusal must say the name cannot be provisioned: {error}"
        );
    }
}
