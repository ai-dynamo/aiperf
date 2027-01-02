// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic API fixtures proving exact-identity renewal, lease custody, and
//! revoke/unavailable classification; they grant no live authority.

use super::*;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use crate::kube::deployment::contracts::ObjectIdentity;
use crate::kube::deployment::contracts::allocation::{CLAIM_SCHEMA, SLOT_SCHEMA};
use crate::kube::deployment::contracts::deployment::{BOOTSTRAP_SCHEMA, EvalRole};
use crate::kube::deployment::frozen_clock::FrozenClock;
use bytes::Bytes;
use http::{Request, Response};
use http_body_util::{BodyExt, Full};
use kube::client::Body;
use serde_json::{Value, json};
use tower::service_fn;

fn bootstrap() -> EvalBootstrap {
    let mut eval = AIPerfEval::decode(include_bytes!(
        "../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    // This fixture exercises ordinary controller custody, not DinD execution.
    eval.spec.runtime.dind_image = None;
    let slot: AllocationSlot = serde_json::from_value(json!({
        "schema": SLOT_SCHEMA, "name": "fixture-slot",
        "controlNamespace": {"name": "fixture-control", "uid": "fixture-control-uid"},
        "workloadNamespace": {"name": "fixture-workload", "uid": "fixture-workload-uid"},
        "pvc": eval.spec.storage.pvc,
        "controllerServiceAccount": "fixture-controller",
        "leaseName": "fixture-lease", "progressName": "fixture-progress",
        "controllerImage": eval.spec.runtime.helper.image, "helper": eval.spec.runtime.helper,
        "taskCapacity": eval.spec.execution.task_capacity, "credentials": eval.spec.credentials,
        "results": {"url": "https://fixture-results.svc", "audience": "fixture-results"}
    }))
    .unwrap();
    eval.spec.runtime.slot.sha256 = slot.digest().unwrap();
    let bootstrap = EvalBootstrap {
        schema: BOOTSTRAP_SCHEMA.into(),
        role: EvalRole::Controller,
        submission_namespace: "fixture-submission".into(),
        eval: ObjectIdentity {
            name: eval.metadata.name,
            uid: "fixture-eval-uid".into(),
        },
        spec_sha256: eval.spec.semantic_digest().unwrap(),
        writer_epoch: 1,
        resume_epoch: 0,
        spec: eval.spec,
        slot,
    };
    bootstrap.validate().unwrap();
    bootstrap
}

fn acknowledged_status(bootstrap: &EvalBootstrap) -> Value {
    json!({
        "writerEpoch":bootstrap.writer_epoch,
        "allocation":{"writerEpoch":bootstrap.writer_epoch,"evalUid":bootstrap.eval.uid},
        "controlCustody":{"lease":{
            "name":bootstrap.slot.lease_name,
            "namespace":bootstrap.slot.control_namespace.name,
            "uid":"fixture-lease-uid",
        }},
    })
}

#[derive(Default)]
struct Scenario {
    wrong_namespace_uid: bool,
    wrong_claim_owner: bool,
    different_holder: bool,
    admission_fenced: bool,
    conflict: bool,
    cancel: bool,
    replacement_lease: bool,
    clear_holder: bool,
    status_override: Option<Value>,
    replacement_confirmation: bool,
    puts: Vec<Value>,
    pause: Option<Value>,
    lose_pause_response: bool,
}

fn client(bootstrap: &EvalBootstrap, scenario: Arc<Mutex<Scenario>>) -> Client {
    let bootstrap = bootstrap.clone();
    let service = service_fn(move |request: Request<Body>| {
        let bootstrap = bootstrap.clone();
        let scenario = scenario.clone();
        async move {
            let method = request.method().to_string();
            let path = request.uri().path().to_owned();
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let mut state = scenario.lock().unwrap();
            let mut code = 200;
            let mut live_spec = bootstrap.spec.clone();
            live_spec.cancel = state.cancel;
            let value = match (method.as_str(), path.as_str()) {
                ("GET", "/api/v1/namespaces/fixture-control") => {
                    json!({"apiVersion":"v1","kind":"Namespace","metadata":{"name":"fixture-control","uid":if state.wrong_namespace_uid {"replacement-uid"} else {"fixture-control-uid"}}})
                }
                ("GET", "/api/v1/namespaces/fixture-workload") => {
                    json!({"apiVersion":"v1","kind":"Namespace","metadata":{"name":"fixture-workload","uid":"fixture-workload-uid"}})
                }
                ("GET", "/api/v1/namespaces/fixture-control/configmaps/fixture-slot") => {
                    json!({"apiVersion":"v1","kind":"ConfigMap","metadata":{"name":"fixture-slot","uid":"fixture-slot-uid"},"immutable":true,"data":{"slot.json":serde_json::to_string(&bootstrap.slot).unwrap()}})
                }
                ("GET", path)
                    if path
                        == format!(
                            "/api/v1/namespaces/fixture-control/configmaps/{}",
                            claim_name(&bootstrap.slot).unwrap()
                        ) =>
                {
                    json!({"apiVersion":"v1","kind":"ConfigMap","metadata":{"name":"claim","uid":"fixture-claim-uid"},"data":{"claim.json":serde_json::to_string(&AllocationClaim {
                    schema:CLAIM_SCHEMA.into(), slot_sha256:bootstrap.slot.digest().unwrap(),
                    owner_uid:Some(if state.wrong_claim_owner {"different-eval".into()} else {bootstrap.eval.uid.clone()}), writer_epoch:1,
                }).unwrap()}})
                }
                (
                    "GET",
                    "/api/v1/namespaces/fixture-control/persistentvolumeclaims/fixture-state",
                ) => {
                    json!({"apiVersion":"v1","kind":"PersistentVolumeClaim","metadata":{"name":"fixture-state","uid":"fixture-pvc-uid"},"status":{"phase":"Bound"}})
                }
                ("GET", "/api/v1/namespaces/fixture-control/pods/fixture-controller") => {
                    json!({"apiVersion":"v1","kind":"Pod","metadata":{"name":"fixture-controller","uid":"fixture-controller-uid"},"spec":{"containers":[],"serviceAccountName":"fixture-controller","restartPolicy":"Never"}})
                }
                (
                    "GET",
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/fixture-submission/aiperfevals/fixture-eval",
                ) => {
                    json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfEval","metadata":{"name":"fixture-eval","namespace":"fixture-submission","uid":"fixture-eval-uid"},"spec":live_spec,"status":state.status_override.clone().unwrap_or_else(|| acknowledged_status(&bootstrap))})
                }
                (
                    "GET",
                    "/apis/coordination.k8s.io/v1/namespaces/fixture-control/leases/fixture-lease",
                ) => {
                    let holder = if state.different_holder {
                        Some("expired-other-writer")
                    } else if state.admission_fenced {
                        Some(
                            "ae-no-admission-0000000000000000000000000000000000000000000000000000000000000000",
                        )
                    } else if state.clear_holder || state.replacement_lease {
                        None
                    } else {
                        state
                            .puts
                            .last()
                            .and_then(|put| put["spec"]["holderIdentity"].as_str())
                    };
                    json!({"apiVersion":"coordination.k8s.io/v1","kind":"Lease","metadata":{"name":"fixture-lease","namespace":"fixture-control","uid":if state.replacement_lease {"replacement-lease-uid"} else {"fixture-lease-uid"},"resourceVersion":"7"},"spec":{"holderIdentity": holder, "leaseDurationSeconds":1,"renewTime":"2000-01-01T00:00:00Z"}})
                }
                (
                    "PUT",
                    "/apis/coordination.k8s.io/v1/namespaces/fixture-control/leases/fixture-lease",
                ) => {
                    let mut value: Value = serde_json::from_slice(&bytes).unwrap();
                    state.puts.push(value.clone());
                    if state.replacement_confirmation {
                        value["metadata"]["uid"] = json!("replacement-lease-uid");
                    }
                    if state.conflict {
                        code = 409;
                        json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"Conflict","message":"fixture","code":409})
                    } else {
                        value
                    }
                }
                ("POST", "/api/v1/namespaces/fixture-control/configmaps") => {
                    if state.pause.is_some() {
                        code = 409;
                        json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"AlreadyExists","code":409})
                    } else {
                        let mut value: Value = serde_json::from_slice(&bytes).unwrap();
                        value["metadata"]["uid"] = json!("fixture-pause-uid");
                        state.pause = Some(value.clone());
                        if state.lose_pause_response {
                            code = 503;
                            json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"ServiceUnavailable","code":503})
                        } else {
                            value
                        }
                    }
                }
                ("GET", path)
                    if path.starts_with("/api/v1/namespaces/fixture-control/configmaps/ae-") =>
                {
                    state.pause.clone().unwrap()
                }
                _ => panic!("unexpected authority request {method} {path}"),
            };
            Ok::<_, Infallible>(
                Response::builder()
                    .status(code)
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(serde_json::to_vec(&value).unwrap())))
                    .unwrap(),
            )
        }
    });
    Client::new(service, "unused-default")
}

fn source(state: Arc<Mutex<Scenario>>) -> KubernetesAuthority {
    let bootstrap = bootstrap();
    let clock: Rc<dyn Clock> = FrozenClock::new();
    let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, clock.now_ns(), 0).unwrap();
    KubernetesAuthority::new(
        client(&bootstrap, state),
        bootstrap,
        "fixture-controller".into(),
        "fixture-controller-uid".into(),
        clock,
        anchor,
    )
    .unwrap()
}

#[tokio::test]
async fn immutable_pause_is_confirmed_after_an_ambiguous_create_response() {
    let state = Arc::new(Mutex::new(Scenario {
        lose_pause_response: true,
        ..Default::default()
    }));
    let mut source = source(state.clone());
    let interval = PauseInterval {
        sequence: u64::MAX,
        stopped_at_ns: source.clock.now_ns(),
        excluded_ns: 123,
    };
    assert_eq!(
        source.prepare_resume(interval).await.unwrap_err(),
        AuthorityError::Unavailable
    );
    source.prepare_resume(interval).await.unwrap();
    source.prepare_resume(interval).await.unwrap();
    let stored = state.lock().unwrap().pause.clone().unwrap();
    assert!(stored["metadata"]["name"].as_str().unwrap().len() <= 63);
    assert!(stored["metadata"].get("ownerReferences").is_none());
    let receipt: PauseReceipt =
        serde_json::from_str(stored["data"]["pause.json"].as_str().unwrap()).unwrap();
    receipt.validate().unwrap();
    assert_eq!(receipt.sequence, u64::MAX);
    assert_eq!(receipt.excluded_ns, 123);
    assert_eq!(
        receipt.binding.sealing_writer.pod_uid,
        "fixture-controller-uid"
    );
    let changed = PauseInterval {
        excluded_ns: 124,
        ..interval
    };
    assert_eq!(
        source.prepare_resume(changed).await.unwrap_err(),
        AuthorityError::Binding
    );
}

#[tokio::test]
async fn a_mutable_or_deleting_pause_object_cannot_authorize_continuation() {
    for deleting in [false, true] {
        let state = Arc::new(Mutex::new(Scenario::default()));
        let mut source = source(state.clone());
        let interval = PauseInterval {
            sequence: 1,
            stopped_at_ns: source.clock.now_ns(),
            excluded_ns: 0,
        };
        source.prepare_resume(interval).await.unwrap();
        {
            let mut state = state.lock().unwrap();
            let stored = state.pause.as_mut().unwrap();
            if deleting {
                stored["metadata"]["deletionTimestamp"] = json!("2026-10-19T00:00:00Z");
            } else {
                stored["immutable"] = json!(false);
            }
        }
        assert_eq!(
            source.prepare_resume(interval).await.unwrap_err(),
            AuthorityError::Binding
        );
    }
}

#[tokio::test]
async fn missing_or_malformed_lease_acknowledgement_never_acquires_authority() {
    let mut cases = vec![Value::Null, json!({})];
    for (pointer, value) in [
        ("/writerEpoch", json!(0)),
        ("/writerEpoch", json!(true)),
        ("/allocation/writerEpoch", json!(2)),
        ("/allocation/evalUid", json!("another-eval-uid")),
        ("/controlCustody/lease/name", json!("another-lease")),
        ("/controlCustody/lease/namespace", json!("another-control")),
        ("/controlCustody/lease/uid", json!("")),
        ("/controlCustody/lease/uid", json!("invalid/uid")),
        ("/controlCustody/lease", Value::Null),
    ] {
        let mut status = acknowledged_status(&bootstrap());
        *status.pointer_mut(pointer).unwrap() = value;
        cases.push(status);
    }
    for status in cases {
        let state = Arc::new(Mutex::new(Scenario {
            status_override: Some(status),
            ..Default::default()
        }));
        assert_eq!(
            source(state.clone()).observe().await.unwrap_err(),
            AuthorityError::Binding
        );
        assert!(state.lock().unwrap().puts.is_empty());
    }
}

#[tokio::test]
async fn first_acquisition_cannot_adopt_a_recreated_lease_name() {
    let state = Arc::new(Mutex::new(Scenario {
        replacement_lease: true,
        ..Default::default()
    }));
    assert_eq!(
        source(state.clone()).observe().await.unwrap_err(),
        AuthorityError::Revoked
    );
    assert!(state.lock().unwrap().puts.is_empty());
}

#[tokio::test]
async fn acquisition_confirmation_must_retain_acknowledged_lease_uid() {
    let state = Arc::new(Mutex::new(Scenario {
        replacement_confirmation: true,
        ..Default::default()
    }));
    assert_eq!(
        source(state.clone()).observe().await.unwrap_err(),
        AuthorityError::Revoked
    );
    let state = state.lock().unwrap();
    assert_eq!(state.puts.len(), 1);
    assert_eq!(state.puts[0]["metadata"]["uid"], "fixture-lease-uid");
}

#[tokio::test]
async fn full_identity_validation_precedes_resource_version_bound_renewal() {
    let state = Arc::new(Mutex::new(Scenario::default()));
    let mut source = source(state.clone());
    let observed = source.observe().await.unwrap();
    assert_eq!(observed.identity, source.expected);
    assert!(!observed.cancel);
    let state = state.lock().unwrap();
    assert_eq!(state.puts.len(), 1);
    assert_eq!(state.puts[0]["metadata"]["resourceVersion"], "7");
    assert_eq!(
        state.puts[0]["spec"]["holderIdentity"],
        holder_identity(&source.expected).unwrap()
    );
    assert_eq!(state.puts[0]["spec"]["leaseDurationSeconds"], LEASE_SECONDS);
}

#[tokio::test]
async fn namespace_replacement_or_claim_loss_revokes_without_renewal() {
    for state in [
        Scenario {
            wrong_namespace_uid: true,
            ..Default::default()
        },
        Scenario {
            wrong_claim_owner: true,
            ..Default::default()
        },
    ] {
        let state = Arc::new(Mutex::new(state));
        assert_eq!(
            source(state.clone()).observe().await.unwrap_err(),
            AuthorityError::Revoked
        );
        assert!(state.lock().unwrap().puts.is_empty());
    }
}

#[tokio::test]
async fn expired_other_holder_is_never_stolen() {
    let state = Arc::new(Mutex::new(Scenario {
        different_holder: true,
        ..Default::default()
    }));
    assert_eq!(
        source(state.clone()).observe().await.unwrap_err(),
        AuthorityError::Revoked
    );
    assert!(state.lock().unwrap().puts.is_empty());
}

#[tokio::test]
async fn operator_admission_fence_revokes_before_any_native_lease_put() {
    let state = Arc::new(Mutex::new(Scenario {
        admission_fenced: true,
        ..Default::default()
    }));
    assert_eq!(
        source(state.clone()).observe().await.unwrap_err(),
        AuthorityError::Revoked
    );
    assert!(state.lock().unwrap().puts.is_empty());
}

#[tokio::test]
async fn conflicting_renewal_is_unavailable_not_confirmed_authority() {
    let state = Arc::new(Mutex::new(Scenario {
        conflict: true,
        ..Default::default()
    }));
    assert_eq!(
        source(state.clone()).observe().await.unwrap_err(),
        AuthorityError::Unavailable
    );
    assert_eq!(state.lock().unwrap().puts.len(), 1);
}

#[tokio::test]
async fn sticky_cancel_is_observed_under_confirmed_current_authority() {
    let state = Arc::new(Mutex::new(Scenario {
        cancel: true,
        ..Default::default()
    }));
    assert!(source(state.clone()).observe().await.unwrap().cancel);
    assert_eq!(state.lock().unwrap().puts.len(), 1);
}

#[tokio::test]
async fn confirmed_lease_renewal_retains_same_uid_and_holder() {
    let state = Arc::new(Mutex::new(Scenario::default()));
    let mut source = source(state.clone());
    source.observe().await.unwrap();
    source.observe().await.unwrap();
    assert_eq!(
        source.confirmed_lease_uid.as_deref(),
        Some("fixture-lease-uid")
    );
    assert_eq!(state.lock().unwrap().puts.len(), 2);
}

#[tokio::test]
async fn recreated_or_cleared_confirmed_lease_never_reacquires_authority() {
    for replacement in [true, false] {
        let state = Arc::new(Mutex::new(Scenario::default()));
        let mut source = source(state.clone());
        source.observe().await.unwrap();
        {
            let mut state = state.lock().unwrap();
            state.replacement_lease = replacement;
            state.clear_holder = !replacement;
        }
        assert_eq!(source.observe().await.unwrap_err(), AuthorityError::Revoked);
        assert_eq!(state.lock().unwrap().puts.len(), 1);
    }
}
