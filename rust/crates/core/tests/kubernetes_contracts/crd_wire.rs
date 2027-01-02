// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire-level contracts for the two admitted AIPerf custom resources.

use aiperf_core::kubernetes_contracts::{AIPerfJob, AIPerfSweep, KubernetesContractError};
use serde_json::json;

#[test]
fn job_round_trips_the_external_envelope_without_rewriting_benchmark_authoring() {
    let authored_benchmark = json!({
        "model": "native-model",
        "endpoint": {"type": "chat", "url": "http://127.0.0.1:8080"},
        "dataset": {"prompts": {"isl": 8, "osl": 4}},
        "phases": {"type": "concurrency", "requests": 1, "concurrency": 1},
    });
    let bytes = serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": "smoke", "namespace": "bench", "labels": {"team": "perf"}},
        "spec": {"image": "aiperf:test", "cancel": false, "benchmark": authored_benchmark},
    }))
    .expect("encode admitted Job fixture");

    let job = AIPerfJob::decode(&bytes).expect("decode admitted Job fixture");
    assert_eq!(job.metadata.name, "smoke");
    assert!(!job.spec.cancel);
    assert_eq!(job.spec.benchmark, authored_benchmark);

    let encoded: serde_json::Value =
        serde_json::from_slice(&job.encode().expect("encode Job")).expect("decode encoded Job");
    assert_eq!(encoded["apiVersion"], "aiperf.nvidia.com/v1alpha1");
    assert_eq!(encoded["kind"], "AIPerfJob");
    assert_eq!(encoded["spec"]["cancel"], false);
    assert_eq!(encoded["spec"]["benchmark"], authored_benchmark);
}

#[test]
fn sweep_rejects_wrong_kind_and_unknown_outer_spec_fields() {
    let wrong_kind = serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": "grid"},
        "spec": {"benchmark": {}, "sweep": {"type": "grid", "dimensions": []}},
    }))
    .expect("encode wrong-kind fixture");
    assert!(matches!(
        AIPerfSweep::decode(&wrong_kind),
        Err(KubernetesContractError::UnexpectedKind { .. })
    ));

    let unknown_field = serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {"name": "grid"},
        "spec": {
            "benchmark": {},
            "sweep": {"type": "grid", "dimensions": []},
            "unknownDeploymentPolicy": true,
        },
    }))
    .expect("encode unknown-field fixture");
    assert!(matches!(
        AIPerfSweep::decode(&unknown_field),
        Err(KubernetesContractError::Decode(_))
    ));
}

#[test]
fn sweep_rejects_a_non_mapping_benchmark_and_empty_sweep() {
    let malformed = serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {"name": "grid"},
        "spec": {"benchmark": [], "sweep": {}},
    }))
    .expect("encode malformed sweep fixture");
    assert!(matches!(
        AIPerfSweep::decode(&malformed),
        Err(KubernetesContractError::InvalidSpec { .. })
    ));
}

#[test]
fn job_decodes_yaml_with_the_same_camel_case_contract() {
    let job = AIPerfJob::decode_yaml(
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: yaml-smoke
spec:
  image: aiperf:test
  cancel: false
  benchmark:
    endpoint:
      type: chat
      url: http://127.0.0.1:8080
"#,
    )
    .expect("decode admitted YAML Job fixture");

    assert_eq!(job.metadata.name, "yaml-smoke");
    assert_eq!(job.spec.benchmark["endpoint"]["type"], "chat");
}

fn sweep_with_failure_policy(policy: serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {"name": "grid"},
        "spec": {
            "benchmark": {},
            "sweep": {"type": "grid", "dimensions": []},
            "failurePolicy": policy,
        },
    }))
    .expect("encode failure-policy fixture")
}

#[test]
fn failure_policy_decodes_python_defaults_and_rejects_invalid_shapes() {
    use aiperf_core::kubernetes_contracts::{FailurePolicy, OnChildFailure};

    let defaults =
        AIPerfSweep::decode(&sweep_with_failure_policy(json!({}))).expect("empty policy");
    assert_eq!(defaults.spec.failure_policy, Some(FailurePolicy::default()));
    assert_eq!(
        FailurePolicy::default(),
        FailurePolicy {
            on_child_failure: OnChildFailure::Continue,
            max_failures: 0
        }
    );

    let authored = AIPerfSweep::decode(&sweep_with_failure_policy(
        json!({"onChildFailure": "abort", "maxFailures": 3}),
    ))
    .expect("authored policy");
    assert_eq!(
        authored.spec.failure_policy,
        Some(FailurePolicy {
            on_child_failure: OnChildFailure::Abort,
            max_failures: 3
        })
    );
    let lax = AIPerfSweep::decode(&sweep_with_failure_policy(
        json!({"onChildFailure": "abort", "maxFailures": "2"}),
    ))
    .expect("string maxFailures coerces like the oracle");
    assert_eq!(
        lax.spec.failure_policy,
        Some(FailurePolicy {
            on_child_failure: OnChildFailure::Abort,
            max_failures: 2
        })
    );

    let encoded: serde_json::Value =
        serde_json::from_slice(&authored.encode().expect("encode")).expect("decode encoded");
    assert_eq!(
        encoded["spec"]["failurePolicy"],
        json!({"onChildFailure": "abort", "maxFailures": 3})
    );

    for invalid in [
        json!({"onChildFailure": "explode"}),
        json!({"maxFailures": -1}),
        json!({"maxFailures": 1, "retries": 2}),
    ] {
        assert!(
            AIPerfSweep::decode(&sweep_with_failure_policy(invalid.clone())).is_err(),
            "{invalid} must be rejected like the Python FailurePolicy model"
        );
    }
}

#[test]
fn failure_policy_threshold_and_terminal_phase_match_python_sweep_controller() {
    use aiperf_core::kubernetes_contracts::{FailurePolicy, OnChildFailure};

    let continue_unbounded = FailurePolicy::default();
    let budget_two = FailurePolicy {
        on_child_failure: OnChildFailure::Continue,
        max_failures: 2,
    };
    let abort = FailurePolicy {
        on_child_failure: OnChildFailure::Abort,
        max_failures: 0,
    };

    // MultiRunOrchestrator._sweep_failure_threshold_exceeded
    assert!(!continue_unbounded.threshold_exceeded(5));
    assert!(!budget_two.threshold_exceeded(1));
    assert!(budget_two.threshold_exceeded(2));
    assert!(!abort.threshold_exceeded(0));
    assert!(abort.threshold_exceeded(1));

    // sweep_controller.main.resolve_terminal_phase doctests
    assert_eq!(
        continue_unbounded.resolve_terminal_phase(5, 1, 0, false),
        "PartiallyFailed"
    );
    assert_eq!(
        continue_unbounded.resolve_terminal_phase(0, 6, 0, false),
        "Failed"
    );
    assert_eq!(
        continue_unbounded.resolve_terminal_phase(6, 0, 0, false),
        "Succeeded"
    );
    assert_eq!(budget_two.resolve_terminal_phase(4, 2, 0, false), "Failed");
    assert_eq!(
        continue_unbounded.resolve_terminal_phase(1, 0, 0, true),
        "Cancelled"
    );
    assert_eq!(
        budget_two.resolve_terminal_phase(0, 0, 4, false),
        "Cancelled"
    );
    // Cancelled children never consume the budget or demote a success.
    assert_eq!(
        budget_two.resolve_terminal_phase(3, 1, 4, false),
        "PartiallyFailed"
    );
    assert_eq!(
        continue_unbounded.resolve_terminal_phase(2, 0, 1, false),
        "Succeeded"
    );
    // Abort makes the first genuine failure terminal even after a success.
    assert_eq!(abort.resolve_terminal_phase(3, 1, 0, false), "Failed");
}

#[test]
fn decode_error_debug_never_exposes_the_raw_path_or_value_even_with_an_authored_map_key() {
    let secret = "sk-SECRET-UNKNOWN-FIELD";
    let bytes = serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": "x"},
        "spec": {"benchmark": {}, secret: true},
    }))
    .expect("encode fixture with an authored unknown-field name");

    let error = AIPerfJob::decode(&bytes).expect_err("unknown field must be rejected");

    // Display is intentionally rich (see KubernetesContractError's doc
    // comment) for local, trusted CLI callers, and is expected to contain
    // the authored field name.
    assert!(format!("{error}").contains(secret));

    // Debug, in both forms, and source() must not: a Kubernetes-boundary
    // caller (the bound sweep controller, the private validation/
    // materialization roles) must never be able to reach the raw value
    // through anything but the deliberately value-free diagnostic().
    assert!(!format!("{error:?}").contains(secret));
    assert!(!format!("{error:#?}").contains(secret));
    assert!(std::error::Error::source(&error).is_none());

    let diagnostic = error.diagnostic(|_| false);
    assert!(!diagnostic.path.contains(secret));
}

fn job_with_carrier(benchmark: serde_json::Value, carrier: serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": "carried", "namespace": "bench"},
        "spec": {"benchmark": benchmark, "inlineRecords": carrier},
    }))
    .expect("encode carrier Job fixture")
}

#[test]
fn job_round_trips_a_valid_inline_records_carrier_without_leaking_it() {
    use aiperf_core::kubernetes_contracts::inline_records::{
        InlineRecords, InlineRecordsOwner, InlineRecordsPhase,
    };

    let records = r#"[{"hash_ids":[18446744073709551616,18446744073709551617]}]"#;
    let carrier = InlineRecords::new(
        InlineRecordsOwner::Dataset,
        InlineRecordsPhase::Effective,
        records,
    )
    .expect("carrier");
    let carrier_value = serde_json::to_value(&carrier).expect("carrier value");
    let digest = carrier.entry().digest().to_owned();
    let bytes = job_with_carrier(
        json!({"dataset": {"type": "file", "format": "weka_trace"}}),
        carrier_value.clone(),
    );

    let job = AIPerfJob::decode(&bytes).expect("decode carrier Job");
    assert_eq!(
        job.spec
            .inline_records
            .as_ref()
            .expect("carrier")
            .entry()
            .json(),
        records
    );
    let encoded: serde_json::Value =
        serde_json::from_slice(&job.encode().expect("encode Job")).expect("decode encoded Job");
    assert_eq!(encoded["spec"]["inlineRecords"], carrier_value);

    // Neither the source text nor its digest (a verification oracle over it)
    // may ride the spec's derived Debug.
    let debug = format!("{job:?}");
    assert!(!debug.contains(records));
    assert!(!debug.contains(&digest));
    assert!(!debug.contains("18446744073709551616"));
}

#[test]
fn job_rejects_a_carrier_that_does_not_match_the_detached_skeleton() {
    use aiperf_core::kubernetes_contracts::inline_records::{
        InlineRecords, InlineRecordsOwner, InlineRecordsPhase,
    };
    use aiperf_core::model::exchange::diagnostics::DiagnosticCode;

    let carrier = InlineRecords::new(
        InlineRecordsOwner::Dataset,
        InlineRecordsPhase::Authored,
        "[1]",
    )
    .expect("carrier");
    let carrier_value = serde_json::to_value(&carrier).expect("carrier value");

    // Ordinary records still present beside the carrier.
    let competing = job_with_carrier(
        json!({"dataset": {"type": "file", "records": [1]}}),
        carrier_value.clone(),
    );
    assert!(matches!(
        AIPerfJob::decode(&competing),
        Err(KubernetesContractError::InvalidSpec {
            code: DiagnosticCode::Conflict,
            ..
        })
    ));
    // A non-null path source competes too.
    let path = job_with_carrier(
        json!({"dataset": {"type": "file", "path": "input.json"}}),
        carrier_value.clone(),
    );
    assert!(matches!(
        AIPerfJob::decode(&path),
        Err(KubernetesContractError::InvalidSpec {
            code: DiagnosticCode::Conflict,
            ..
        })
    ));
    // Singular carrier against the plural skeleton spelling.
    let wrong_owner = job_with_carrier(
        json!({"datasets": [{"type": "file"}]}),
        carrier_value.clone(),
    );
    assert!(matches!(
        AIPerfJob::decode(&wrong_owner),
        Err(KubernetesContractError::InvalidSpec {
            code: DiagnosticCode::InvalidValue,
            ..
        })
    ));
    // A file type must be explicit; the carrier never repairs a missing one.
    let missing_type =
        job_with_carrier(json!({"dataset": {"format": "weka_trace"}}), carrier_value);
    assert!(matches!(
        AIPerfJob::decode(&missing_type),
        Err(KubernetesContractError::InvalidSpec {
            code: DiagnosticCode::InvalidValue,
            ..
        })
    ));
}

#[test]
fn job_rejects_a_tampered_or_unknown_version_carrier_at_decode() {
    use aiperf_core::kubernetes_contracts::inline_records::{
        InlineRecords, InlineRecordsOwner, InlineRecordsPhase,
    };

    let carrier_value = serde_json::to_value(
        InlineRecords::new(
            InlineRecordsOwner::Dataset,
            InlineRecordsPhase::Authored,
            "[1]",
        )
        .expect("carrier"),
    )
    .expect("carrier value");
    let benchmark = json!({"dataset": {"type": "file"}});
    for (pointer, value) in [
        ("/version", json!(2)),
        ("/entries/0/digest", json!("sha256:bad")),
        ("/entries/0/json", json!("[2]")),
        ("/entries/0/owner", json!("/datasets/0/records")),
    ] {
        let mut tampered = carrier_value.clone();
        *tampered.pointer_mut(pointer).expect("pointer") = value;
        assert!(
            matches!(
                AIPerfJob::decode(&job_with_carrier(benchmark.clone(), tampered)),
                Err(KubernetesContractError::Decode(_))
            ),
            "{pointer}"
        );
    }
}

/// Both CRDs advertise the Config-v2 envelope `runtime` placement
/// (`spec.runtime`, recorded departure
/// `config-v2-envelope-runtime-placement`) and the materializer accepts
/// either placement, so the typed specs must decode and carry it: an
/// admitted CR must never fail the strict wrapper decode.
#[test]
fn admitted_specs_decode_and_carry_the_envelope_runtime_placement() {
    let runtime = json!({"workers": 4, "ui": "none"});
    let job = AIPerfJob::decode(
        &serde_json::to_vec(&json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {"name": "smoke"},
            "spec": {"benchmark": {"model": "m"}, "runtime": runtime},
        }))
        .expect("encode job fixture"),
    )
    .expect("an admitted spec.runtime decodes");
    assert_eq!(job.spec.runtime.as_ref(), Some(&runtime));
    let encoded: serde_json::Value =
        serde_json::from_slice(&job.encode().expect("encode job")).expect("decode encoded job");
    assert_eq!(encoded["spec"]["runtime"], runtime);

    let sweep = AIPerfSweep::decode(
        &serde_json::to_vec(&json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "metadata": {"name": "grid"},
            "spec": {
                "benchmark": {"model": "m"},
                "sweep": {"type": "grid", "dimensions": []},
                "runtime": runtime,
            },
        }))
        .expect("encode sweep fixture"),
    )
    .expect("an admitted spec.runtime decodes on sweeps");
    assert_eq!(sweep.spec.runtime.as_ref(), Some(&runtime));
}

#[test]
fn sweep_rejects_the_unenrolled_inline_records_carrier() {
    use aiperf_core::kubernetes_contracts::inline_records::{
        InlineRecords, InlineRecordsOwner, InlineRecordsPhase,
    };

    let carrier_value = serde_json::to_value(
        InlineRecords::new(
            InlineRecordsOwner::Dataset,
            InlineRecordsPhase::Authored,
            "[1]",
        )
        .expect("carrier"),
    )
    .expect("carrier value");
    let bytes = serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {"name": "grid"},
        "spec": {
            "benchmark": {"dataset": {"type": "file"}},
            "sweep": {"type": "grid", "dimensions": []},
            "inlineRecords": carrier_value,
        },
    }))
    .expect("encode sweep carrier fixture");
    // Unenrolled sweeps reject the field at typed decode; nothing is dropped.
    assert!(matches!(
        AIPerfSweep::decode(&bytes),
        Err(KubernetesContractError::Decode(_))
    ));
}

fn job_with_spec(spec: serde_json::Value) -> Vec<u8> {
    let mut spec = spec;
    spec["benchmark"] = json!({"model": "m"});
    serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": "lax"},
        "spec": spec,
    }))
    .expect("encode lax fixture")
}

fn crd_spec_schema(template_path: &str) -> serde_json::Value {
    let template = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../")
            .join(template_path),
    )
    .unwrap_or_else(|error| panic!("read CRD template {template_path}: {error}"));
    let stripped: String = template
        .lines()
        .filter(|line| !line.contains("{{") && !line.contains("}}"))
        .collect::<Vec<_>>()
        .join("\n");
    let crd: serde_json::Value = serde_yaml::from_str(&stripped)
        .unwrap_or_else(|error| panic!("parse CRD template {template_path}: {error}"));
    crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"]["spec"].clone()
}

fn has_failure_policy_immutability_rule(spec: &serde_json::Value) -> bool {
    spec["x-kubernetes-validations"]
        .as_array()
        .is_some_and(|rules| {
            rules.iter().any(|rule| {
                rule["rule"]
                    .as_str()
                    .is_some_and(|text| text.contains("oldSelf.failurePolicy"))
            })
        })
}

/// AIPerfJob has no child jobs for a failure policy to govern. The field must
/// be refused at typed decode and absent from the published Job CRD, while the
/// implemented AIPerfSweep policy and its immutability rule remain intact.
#[test]
fn job_failure_policy_is_rejected_and_sweep_policy_is_retained() {
    for field in ["failurePolicy", "failure_policy"] {
        let bytes = job_with_spec(json!({
            field: {"onChildFailure": "abort", "maxFailures": 1},
        }));
        let error = AIPerfJob::decode(&bytes).expect_err("Job failure policy must be rejected");
        assert!(matches!(&error, KubernetesContractError::Decode(_)));
        assert!(
            error.to_string().contains(field),
            "{field} rejection must name the offending field: {error}"
        );
    }

    let job_spec = crd_spec_schema("deploy/helm/aiperf-operator/templates/crd-aiperfjob.yaml");
    assert!(job_spec["properties"]["benchmark"].is_object());
    assert!(job_spec["properties"].get("failurePolicy").is_none());
    assert!(!has_failure_policy_immutability_rule(&job_spec));

    let sweep_spec = crd_spec_schema("deploy/helm/aiperf-operator/templates/crd-aiperfsweep.yaml");
    assert!(sweep_spec["properties"]["failurePolicy"].is_object());
    assert!(sweep_spec["properties"]["childMetadata"].is_object());
    assert!(has_failure_policy_immutability_rule(&sweep_spec));
}

/// The oracle's CRD models run pydantic v2 in LAX mode (no `strict=True`),
/// so the wrapper's scalar leaves coerce what pydantic coerces — measured
/// against the pinned oracle (pydantic 2.13.4 / pydantic-core 2.46.4).
#[test]
fn job_scalar_leaves_decode_pydantic_lax_coercions() {
    let job = AIPerfJob::decode(&job_with_spec(json!({
        "connectionsPerWorker": "4",
        "timeoutSeconds": "60",
        "ttlSecondsAfterFinished": "300",
        "resultsTtlDays": 7.0,
        "keepFailedPods": 1,
        "cancel": "off",
        "randomSeed": "1_000",
        "noSweepTable": 0.0,
        "skipEndpointCheck": "YES",
    })))
    .expect("lax scalar spellings decode like the oracle");
    assert_eq!(job.spec.connections_per_worker, Some(4));
    assert_eq!(job.spec.timeout_seconds, Some(60.0));
    assert_eq!(job.spec.ttl_seconds_after_finished, Some(300));
    assert_eq!(job.spec.results_ttl_days, Some(7));
    assert_eq!(job.spec.keep_failed_pods, Some(true));
    assert!(!job.spec.cancel);
    assert_eq!(job.spec.random_seed, Some(1000));
    assert_eq!(job.spec.no_sweep_table, Some(false));
    assert_eq!(job.spec.skip_endpoint_check, Some(true));

    // Canonical re-encode emits the typed value, exactly like the oracle's
    // model_dump of a coerced scalar.
    let encoded: serde_json::Value =
        serde_json::from_slice(&job.encode().expect("encode")).expect("decode encoded");
    assert_eq!(encoded["spec"]["connectionsPerWorker"], 4);
    assert_eq!(encoded["spec"]["cancel"], false);
}

#[test]
fn job_scalar_leaves_reject_what_pydantic_lax_rejects() {
    for (key, value) in [
        ("connectionsPerWorker", json!("4.5")), // fractional string
        ("connectionsPerWorker", json!("1e3")), // exponent form is not an int string
        ("connectionsPerWorker", json!(4.5)),   // fractional float
        ("timeoutSeconds", json!("inf")),       // FiniteFloat rejects non-finite
        ("timeoutSeconds", json!("nan")),
        ("cancel", json!(2)),
        ("cancel", json!(0.5)),
        ("cancel", json!(" true")), // bool strings are never trimmed
        ("cancel", json!("1.0")),
        ("cancel", serde_json::Value::Null), // non-optional leaf, like the oracle
        ("keepFailedPods", json!("enabled")),
    ] {
        assert!(
            AIPerfJob::decode(&job_with_spec(json!({key: value}))).is_err(),
            "{key}={value} must reject like the oracle"
        );
    }
}

/// The oracle's `populate_by_name=True` accepts every wrapper key in
/// snake_case as well as camelCase.
#[test]
fn job_wrapper_keys_accept_snake_case_spellings() {
    let job = AIPerfJob::decode(&job_with_spec(json!({
        "image_pull_policy": "Always",
        "resource_mode": "guaranteed",
        "connections_per_worker": 4,
        "timeout_seconds": 30,
        "ttl_seconds_after_finished": 60,
        "results_ttl_days": 7,
        "keep_failed_pods": true,
        "pod_template": {"labels": {"a": "b"}},
        "schema_version": "2.0",
        "multi_run": {"numRuns": 1},
        "random_seed": 7,
        "no_sweep_table": true,
        "skip_endpoint_check": true,
    })))
    .expect("snake_case spellings decode like the oracle");
    assert_eq!(job.spec.connections_per_worker, Some(4));
    assert_eq!(job.spec.keep_failed_pods, Some(true));
    assert_eq!(job.spec.random_seed, Some(7));

    // Both spellings at once reject on both sides: serde reports a
    // duplicate field, the oracle's `extra="forbid"` rejects the shadowed
    // snake_case key.
    assert!(
        AIPerfJob::decode(&job_with_spec(json!({
            "keepFailedPods": true,
            "keep_failed_pods": false,
        })))
        .is_err()
    );
}

#[test]
fn sweep_wrapper_keys_accept_snake_case_and_lax_scalars() {
    let bytes = serde_json::to_vec(&json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {"name": "grid"},
        "spec": {
            "benchmark": {},
            "sweep": {"type": "grid", "dimensions": []},
            "connections_per_worker": "8",
            "cancel": 1,
            "no_sweep_table": "true",
            "child_metadata": {"labels": {"team": "perf"}},
            "failure_policy": {"on_child_failure": "abort", "max_failures": "2"},
        },
    }))
    .expect("encode sweep lax fixture");
    let sweep = AIPerfSweep::decode(&bytes).expect("sweep lax spellings decode");
    assert_eq!(sweep.spec.connections_per_worker, Some(8));
    assert!(sweep.spec.cancel);
    assert_eq!(sweep.spec.no_sweep_table, Some(true));
    assert_eq!(
        sweep.spec.failure_policy,
        Some(aiperf_core::kubernetes_contracts::FailurePolicy {
            on_child_failure: aiperf_core::kubernetes_contracts::OnChildFailure::Abort,
            max_failures: 2,
        })
    );
    assert_eq!(
        sweep.spec.child_metadata.expect("child_metadata")["labels"]["team"],
        "perf"
    );
}

/// The oracle's `DeploymentConfig` / `AIPerfWorkloadSpec` / `PodTemplateConfig`
/// constraints the typed wrapper enforces after decoding.
mod deployment_contract {
    use aiperf_core::kubernetes_contracts::{AIPerfJob, KubernetesContractError};
    use aiperf_core::model::exchange::diagnostics::DiagnosticCode;
    use serde_json::{Value, json};

    fn job_bytes(spec: Value) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {"name": "contract", "namespace": "bench"},
            "spec": spec,
        }))
        .expect("encode contract Job fixture")
    }

    fn benchmark() -> Value {
        json!({
            "model": "m",
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:8080"},
            "dataset": {"prompts": {"isl": 8, "osl": 4}},
            "phases": {"type": "concurrency", "requests": 1, "concurrency": 1},
        })
    }

    fn spec_with(patch: Value) -> Value {
        let mut spec = json!({"image": "aiperf:test", "benchmark": benchmark()});
        let object = spec.as_object_mut().expect("spec object");
        for (key, value) in patch.as_object().expect("patch object") {
            object.insert(key.clone(), value.clone());
        }
        spec
    }

    fn rejection(spec: Value) -> (String, DiagnosticCode) {
        match AIPerfJob::decode(&job_bytes(spec)) {
            Err(KubernetesContractError::InvalidSpec { path, code, .. }) => (path.to_owned(), code),
            other => panic!("expected an InvalidSpec rejection, got {other:?}"),
        }
    }

    #[test]
    fn deployment_fields_enforce_the_oracle_domains() {
        for (patch, path, code) in [
            (
                json!({"resultsTtlDays": 400}),
                "spec.resultsTtlDays",
                DiagnosticCode::OutOfRange,
            ),
            (
                json!({"resultsTtlDays": 0}),
                "spec.resultsTtlDays",
                DiagnosticCode::OutOfRange,
            ),
            (
                json!({"timeoutSeconds": -1}),
                "spec.timeoutSeconds",
                DiagnosticCode::OutOfRange,
            ),
            (
                json!({"image": ""}),
                "spec.image",
                DiagnosticCode::InvalidValue,
            ),
            (
                json!({"image": "   "}),
                "spec.image",
                DiagnosticCode::InvalidValue,
            ),
            (
                json!({"imagePullPolicy": "Bogus"}),
                "spec.imagePullPolicy",
                DiagnosticCode::InvalidValue,
            ),
            (
                json!({"resourceMode": "bogus"}),
                "spec.resourceMode",
                DiagnosticCode::InvalidValue,
            ),
            (
                json!({"schemaVersion": "3.0"}),
                "spec.schemaVersion",
                DiagnosticCode::InvalidValue,
            ),
            (
                json!({"podTemplate": {"bogus": 1}}),
                "spec.podTemplate",
                DiagnosticCode::UnknownField,
            ),
            (
                json!({"scheduling": {"bogus": 1}}),
                "spec.scheduling",
                DiagnosticCode::UnknownField,
            ),
            (
                json!({"scheduling": {"queueName": 1}}),
                "spec.scheduling",
                DiagnosticCode::InvalidType,
            ),
            (
                json!({"podTemplate": {"dnsPolicy": "Bogus"}}),
                "spec.podTemplate.dnsPolicy",
                DiagnosticCode::InvalidValue,
            ),
            (
                json!({"podTemplate": {"terminationGracePeriodSeconds": -1}}),
                "spec.podTemplate.terminationGracePeriodSeconds",
                DiagnosticCode::OutOfRange,
            ),
            (
                json!({"podTemplate": {"extraPodSpec": {"hostNetwork": true}}}),
                "spec.podTemplate.extraPodSpec",
                DiagnosticCode::Unsupported,
            ),
            (
                json!({"podTemplate": {"containerSecurityContext": {"privileged": true}}}),
                "spec.podTemplate.containerSecurityContext",
                DiagnosticCode::InvalidValue,
            ),
            (
                json!({"podTemplate": {"podSecurityContext": {"runAsNonRoot": false}}}),
                "spec.podTemplate.podSecurityContext",
                DiagnosticCode::InvalidValue,
            ),
            (
                json!({"podTemplate": {"volumes": "x"}}),
                "spec.podTemplate",
                DiagnosticCode::InvalidType,
            ),
            (
                json!({"podTemplate": {"affinity": []}}),
                "spec.podTemplate",
                DiagnosticCode::InvalidType,
            ),
            (
                json!({"podTemplate": {"nodeSelector": {"a": 1}}}),
                "spec.podTemplate",
                DiagnosticCode::InvalidType,
            ),
            (
                json!({"podTemplate": {"env": [1]}}),
                "spec.podTemplate",
                DiagnosticCode::InvalidType,
            ),
            (
                json!({"podTemplate": {"serviceAccountName": 1}}),
                "spec.podTemplate",
                DiagnosticCode::InvalidType,
            ),
            (
                // pydantic's bool strings are never whitespace-trimmed.
                json!({"podTemplate": {"shareProcessNamespace": " true"}}),
                "spec.podTemplate",
                DiagnosticCode::InvalidType,
            ),
        ] {
            let (actual_path, actual_code) = rejection(spec_with(patch.clone()));
            assert_eq!(
                (actual_path.as_str(), actual_code),
                (path, code),
                "patch {patch}"
            );
        }
    }

    #[test]
    fn deployment_fields_accept_the_oracle_domains() {
        for patch in [
            json!({"resultsTtlDays": 1}),
            json!({"resultsTtlDays": 365}),
            json!({"timeoutSeconds": 0}),
            json!({"imagePullPolicy": "always"}),
            json!({"imagePullPolicy": "IfNotPresent"}),
            json!({"resourceMode": "guaranteed"}),
            json!({"schemaVersion": "2.0"}),
            json!({"podTemplate": {}}),
            json!({"podTemplate": {"node_selector": {"gpu": "true"}}}),
            json!({"podTemplate": {"shareProcessNamespace": "true"}}),
            json!({"podTemplate": {"shareProcessNamespace": "t"}}),
            json!({"podTemplate": {"terminationGracePeriodSeconds": "30"}}),
            json!({"podTemplate": {"terminationGracePeriodSeconds": "30.0"}}),
            json!({"podTemplate": {"terminationGracePeriodSeconds": "1_0"}}),
            json!({"podTemplate": {"dnsPolicy": "None"}}),
            json!({"podTemplate": {"extraPodSpec": {"overhead": {"cpu": "25m"}}}}),
            json!({
                "podTemplate": {"containerSecurityContext": {"capabilities": {"add": ["SYS_ADMIN"]}}}
            }),
            json!({"scheduling": {"queueName": "q", "priorityClass": "high"}}),
        ] {
            assert!(
                AIPerfJob::decode(&job_bytes(spec_with(patch.clone()))).is_ok(),
                "patch {patch} must be admitted"
            );
        }
    }

    #[test]
    fn pod_template_duplicate_spellings_are_refused() {
        let (path, code) = rejection(spec_with(json!({
            "podTemplate": {"nodeSelector": {"a": "1"}, "node_selector": {"b": "2"}}
        })));
        assert_eq!(
            (path.as_str(), code),
            ("spec.podTemplate", DiagnosticCode::Conflict)
        );
    }
}
