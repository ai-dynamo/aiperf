// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AIPerfEval handlers against the fake apiserver: fresh admission,
//! cancellation, deletion, resume refusal, receipt projection and the
//! terminal claim handoff — the adversarial ports of the Python
//! operator eval suites that exercise the acknowledged
//! CAS protocols end to end.
//!
//! The private native roles (`--kube-materialize-eval`,
//! `--kube-validate-eval-receipt`) are stood in for by a small Python stub
//! that reproduces their request-bound response contract (`sourceSha256`
//! binds the exact request bytes; exit code 2 carries the closed rejection
//! report). The stub never fabricates operator-side custody decisions; it
//! only echoes request identity, exactly what the parse layer checks.

use std::sync::Arc;
use std::{collections::BTreeMap, rc::Rc};

use aiperf_kube::operator::config::OperatorConfig;
use aiperf_kube::operator::engine::cancellation::CancellationRegistry;
use aiperf_kube::operator::engine::error::HandlerError;
use aiperf_kube::operator::engine::{clock::EngineClock, handler::HandlerKind};
use aiperf_kube::operator::handlers::{HandlerContext, eval as eval_handlers};
use aiperf_kube::operator::objects::environment::ManifestEnvironment;
use aiperf_kube::runs_index::RunsIndex;
use serde_json::{Value, json};

use crate::operator_handlers_integration::fake_kube::FakeKube;
use crate::operator_handlers_integration::harness;

// `SPEC_SHA` is the stub materializer's semantic digest of `eval_body()`'s
// spec — `sha256(json.dumps(spec, separators=(",", ":")))`. Seeded
// reservations and allocation bindings must carry exactly what the stub
// produces, or the receipt/binding consistency checks rightly conflict.
const SPEC_SHA: &str = "cd95a08ad3a36bb5917488e7422fef78fa75b758bf5a3b7eccdf77296a7ddd86";
const SLOT_SHA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const CLAIM_NAME: &str = "ae-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-claim";
const INPUT_SHA: &str = "9999999999999999999999999999999999999999999999999999999999999999";

/// The stub native binary: `--kube-materialize-eval` (full and
/// `admissionOnly`) and `--kube-validate-eval-receipt`, request-bound.
const STUB_ROLE: &str = r#"
import hashlib, json, sys

data = sys.stdin.buffer.read()
request = json.loads(data)
source = hashlib.sha256(data).hexdigest()

def reject(path, code):
    sys.stdout.write(json.dumps({
        "schemaVersion": "aiperf.kube-config-rejection.v1",
        "diagnostics": [{"path": path, "code": code}],
        "truncated": False,
    }))
    sys.exit(2)

def semantic_digest(spec):
    # Mirror the native contract: the semantic digest zeroes the mutable
    # control fields (cancel, resumeEpoch) before hashing.
    semantic = {k: v for k, v in spec.items() if k not in ("cancel", "resumeEpoch")}
    semantic["cancel"] = False
    semantic["resumeEpoch"] = 0
    return hashlib.sha256(json.dumps(semantic, separators=(",", ":")).encode()).hexdigest()

if request.get("admissionOnly"):
    spec = request["resource"]["spec"]
    previous = request.get("previousSpec")
    if previous is not None and (
        semantic_digest(spec) != semantic_digest(previous)
        or previous.get("cancel", False) and not spec.get("cancel", False)
        or spec.get("resumeEpoch", 0) != 0 or previous.get("resumeEpoch", 0) != 0
    ):
        reject("spec", "invalid")
    expected = request.get("expectedSpecSha256")
    if expected is not None and expected != semantic_digest(spec):
        reject("spec", "invalid")
    admission = {
        "schema": "aiperf.eval.admission-digest/1",
        "inputManifestSha256": spec["input"]["inputManifestSha256"],
    }
    if request.get("slot") is None:
        admission["submittedSpecSha256"] = hashlib.sha256(
            json.dumps(spec, separators=(",", ":")).encode()).hexdigest()
        admission["semanticallyValid"] = False
    else:
        admission["specSha256"] = semantic_digest(spec)
        admission["slotSha256"] = hashlib.sha256(
            json.dumps(request["slot"], separators=(",", ":")).encode()).hexdigest()
        admission["semanticallyValid"] = True
    sys.stdout.write(json.dumps({"sourceSha256": source, "admission": admission}))
    sys.exit(0)

if sys.argv[-1] == "--kube-materialize-eval":
    resource = request["resource"]
    slot = request["slot"]
    meta = resource["metadata"]
    epoch = request["writerEpoch"]
    spec_sha = semantic_digest(resource["spec"])
    identity = hashlib.sha256(meta["uid"].encode()).hexdigest()
    labels = {
        "app.kubernetes.io/name": "aiperf-eval",
        "aiperf.nvidia.com/eval-identity": identity[:32],
        "aiperf.nvidia.com/eval-role": "controller",
    }
    annotations = {
        "aiperf.nvidia.com/eval-uid": meta["uid"],
        "aiperf.nvidia.com/eval-spec-sha256": spec_sha,
        "aiperf.nvidia.com/eval-slot-sha256": resource["spec"]["runtime"]["slot"]["sha256"],
        "aiperf.nvidia.com/eval-writer-epoch": str(epoch),
    }
    bootstrap = {
        "eval": {"name": meta["name"], "uid": meta["uid"]},
        "submissionNamespace": meta["namespace"],
        "writerEpoch": epoch,
        "role": request["role"],
        "specSha256": spec_sha,
        "spec": resource["spec"],
        "slot": slot,
    }
    bootstrap_bytes = json.dumps(bootstrap, separators=(",", ":"))
    control = slot["controlNamespace"]["name"]
    workload = slot["workloadNamespace"]["name"]
    role_pod = {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {
            "name": f"ae-{identity[:16]}-controller-{epoch}", "namespace": control,
            "labels": labels, "annotations": annotations,
            "finalizers": ["aiperf.nvidia.com/eval-role-custody"],
        },
        "spec": {"restartPolicy": "Never", "containers": [{"name": "controller"}]},
    }
    anchor_labels = dict(labels)
    anchor_annotations = dict(annotations)
    anchor_labels.pop("aiperf.nvidia.com/eval-role")
    anchor_annotations.pop("aiperf.nvidia.com/eval-writer-epoch")
    materialized = {
        "schema": "aiperf.eval.role-materialization/1",
        "bootstrap": bootstrap,
        "bootstrapConfigMap": {
            "apiVersion": "v1", "kind": "ConfigMap",
            "metadata": {
                "name": f"ae-{identity[:16]}-bootstrap-{epoch}", "namespace": control,
                "labels": labels, "annotations": annotations,
            },
            "immutable": True,
            "data": {"bootstrap.json": bootstrap_bytes},
        },
        "rolePod": role_pod,
        "lease": {
            "apiVersion": "coordination.k8s.io/v1", "kind": "Lease",
            "metadata": {
                "name": slot["leaseName"], "namespace": control,
                "annotations": annotations,
            },
            "spec": {},
        },
        "workloadAnchor": {
            "apiVersion": "v1", "kind": "ConfigMap",
            "metadata": {
                "name": f"ae-{identity[:16]}-anchor", "namespace": workload,
                "labels": anchor_labels, "annotations": anchor_annotations,
                "finalizers": ["aiperf.nvidia.com/eval-allocation-custody"],
            },
            "immutable": True,
            "data": {},
        },
        "bootstrapSha256": hashlib.sha256(bootstrap_bytes.encode()).hexdigest(),
        "roleIntentSha256": hashlib.sha256(
            json.dumps(role_pod, separators=(",", ":")).encode()).hexdigest(),
    }
    sys.stdout.write(json.dumps({"sourceSha256": source, "materialized": materialized}))
    sys.exit(0)

# --kube-validate-eval-receipt
receipt = json.loads(request["receiptJson"])
binding = receipt.get("binding") or {}
writer = request["writer"]
if (binding.get("evalUid") != request["resource"]["metadata"]["uid"]
        or binding.get("specSha256") != request["specSha256"]
        or binding.get("slotSha256") != request["slotSha256"]
        or binding.get("sealingWriter") != writer
        or binding.get("publishingWriter") != writer):
    reject("receipt", "invalid")
sys.stdout.write(json.dumps({
    "sourceSha256": source,
    "validated": {"kind": request["expectedKind"], "receipt": receipt},
}))
"#;

/// The eval operator context over the fake apiserver and the stub binary.
fn eval_context(
    kube: &FakeKube,
    results_dir: &std::path::Path,
    native: &std::path::Path,
    registry: Value,
) -> HandlerContext {
    let env = BTreeMap::from([(
        "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY".to_owned(),
        registry.to_string(),
    )]);
    let config = OperatorConfig::from_map(&env).expect("config parses");
    let index = RunsIndex::open(&results_dir.join(".aiperf_index.sqlite")).expect("index opens");
    HandlerContext::new(
        kube.client(),
        EngineClock::real().expect("real clock anchors"),
        Arc::new(config),
        Arc::new(ManifestEnvironment::default()),
        results_dir.to_path_buf(),
        Arc::new(index),
        Rc::new(CancellationRegistry::new(200)),
        Some(native.to_path_buf()),
    )
}

/// The registry admitting the `slot` slot in `control` for `submission`.
fn slot_registry() -> Value {
    json!([{
        "name": "slot",
        "controlNamespace": "control",
        "submissionNamespaces": ["submission"],
    }])
}

/// A context whose native binary is the stub.
fn stubbed_context(
    kube: &FakeKube,
    results_dir: &std::path::Path,
) -> (HandlerContext, tempfile::TempDir) {
    stubbed_context_with(kube, results_dir, slot_registry())
}

/// A context whose native binary is the stub, over a custom registry.
fn stubbed_context_with(
    kube: &FakeKube,
    results_dir: &std::path::Path,
    registry: Value,
) -> (HandlerContext, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let stub = dir.path().join("python-stub");
    std::fs::write(&stub, STUB_ROLE).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    // The stub is a Python script; run it through the interpreter.
    let wrapper = dir.path().join("aiperf");
    std::fs::write(
        &wrapper,
        format!("#!/bin/sh\nexec python3 {} \"$@\"\n", stub.display()),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    (eval_context(kube, results_dir, &wrapper, registry), dir)
}

/// The AIPerfEval CR body, as the watch delivers it.
fn eval_body() -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfEval",
        "metadata": {
            "name": "eval", "namespace": "submission", "uid": "eval-uid",
            "resourceVersion": "1", "generation": 1,
            "creationTimestamp": "2026-10-19T00:00:00Z",
        },
        "spec": {
            "input": {"inputManifestSha256": INPUT_SHA},
            "runtime": {"slot": {
                "namespace": "control",
                "object": {"name": "slot", "uid": "slot-uid"},
                "sha256": SLOT_SHA,
            }},
        },
    })
}

/// Seed the slot's namespaces, PVC, descriptor and free claim.
fn seed_slot(kube: &FakeKube) {
    kube.insert(
        "",
        "v1",
        "namespaces",
        "",
        "control",
        json!({
            "metadata": {"name": "control", "uid": "control-uid"},
        }),
    );
    kube.insert(
        "",
        "v1",
        "namespaces",
        "",
        "workload",
        json!({
            "metadata": {"name": "workload", "uid": "workload-uid"},
        }),
    );
    kube.insert(
        "",
        "v1",
        "persistentvolumeclaims",
        "control",
        "state",
        json!({
            "metadata": {"name": "state", "namespace": "control", "uid": "state-uid"},
            "status": {"phase": "Bound"},
        }),
    );
    kube.insert(
        "",
        "v1",
        "configmaps",
        "control",
        "slot",
        json!({
            "metadata": {"name": "slot", "namespace": "control", "uid": "slot-uid"},
            "immutable": true,
            "data": {"slot.json": serde_json::to_string(&json!({
                "schema": "aiperf.eval.allocation-slot/1",
                "controlNamespace": {"name": "control", "uid": "control-uid"},
                "workloadNamespace": {"name": "workload", "uid": "workload-uid"},
                "pvc": {"name": "state", "uid": "state-uid"},
                "leaseName": "lease",
                "progressName": "progress",
            })).unwrap()},
        }),
    );
    kube.insert(
        "",
        "v1",
        "configmaps",
        "control",
        CLAIM_NAME,
        json!({
            "metadata": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
            "data": {"claim.json": serde_json::to_string(&json!({
                "schema": "aiperf.eval.allocation-claim/1",
                "slotSha256": SLOT_SHA,
                "ownerUid": null,
                "writerEpoch": 0,
            })).unwrap()},
        }),
    );
}

/// Insert the eval CR and return its stored key.
fn seed_eval(
    kube: &FakeKube,
    body: Value,
) -> crate::operator_handlers_integration::fake_kube::ObjectKey {
    kube.insert(
        "aiperf.nvidia.com",
        "v1alpha1",
        "aiperfevals",
        "submission",
        "eval",
        body,
    );
    (
        "aiperf.nvidia.com".to_owned(),
        "v1alpha1".to_owned(),
        "aiperfevals".to_owned(),
        "submission".to_owned(),
        "eval".to_owned(),
    )
}

fn eval_key() -> crate::operator_handlers_integration::fake_kube::ObjectKey {
    (
        "aiperf.nvidia.com".to_owned(),
        "v1alpha1".to_owned(),
        "aiperfevals".to_owned(),
        "submission".to_owned(),
        "eval".to_owned(),
    )
}

/// A handler entry point, with the lifetime shape `registration.rs::bind`
/// erases to (the returned future borrows the context).
type EntryPoint = for<'a> fn(
    &'a HandlerContext,
    aiperf_kube::operator::engine::handler::HandlerArgs,
) -> std::pin::Pin<
    Box<
        dyn std::future::Future<Output = aiperf_kube::operator::engine::handler::HandlerOutcome>
            + 'a,
    >,
>;

/// Call one handler entry point with the live body from the store.
async fn call(
    ctx: &HandlerContext,
    events: &harness::Events,
    kube: &FakeKube,
    handler: EntryPoint,
) -> aiperf_kube::operator::engine::handler::HandlerOutcome {
    let body = kube.get(&eval_key()).expect("eval CR seeded");
    let (args, _patch) = harness::args(
        HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
        body,
        None,
        None,
        &events.sink,
        ctx.clock(),
        None,
    );
    handler(ctx, args).await
}

/// A request path without its query string.
fn bare_path(request: &crate::operator_handlers_integration::fake_kube::Request) -> &str {
    request.path.split('?').next().unwrap_or(&request.path)
}

/// Count requests to one object by method.
fn request_count(kube: &FakeKube, method: &str, name: &str) -> usize {
    kube.requests()
        .iter()
        .filter(|request| {
            request.method == method && bare_path(request).ends_with(&format!("/{name}"))
        })
        .count()
}

#[tokio::test(flavor = "current_thread")]
async fn fresh_admission_dispatches_once_through_acknowledged_custody() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        seed_eval(&kube, eval_body());

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await
        .expect("admission succeeds");

        let stored = kube.get(&eval_key()).expect("stored");
        let status = &stored["status"];
        assert_eq!(status["phase"], json!("Initializing"));
        assert_eq!(status["writerEpoch"], json!(1));
        assert_eq!(
            status["allocation"]["schema"],
            json!("aiperf.eval.admission-status/1")
        );
        assert_eq!(status["allocation"]["evalUid"], json!("eval-uid"));
        assert_eq!(status["allocation"]["slotSha256"], json!(SLOT_SHA));
        assert_eq!(status["writer"]["role"], json!("controller"));
        for kind in [
            "bootstrap",
            "workloadAnchor",
            "lease",
            "progress",
            "intent",
            "pod",
        ] {
            assert!(
                status["controlCustody"][kind]["uid"]
                    .as_str()
                    .is_some_and(|uid| !uid.is_empty()),
                "custody for {kind}"
            );
        }
        // The claim was CAS'd exactly once, after the reservation write.
        assert_eq!(request_count(&kube, "PATCH", CLAIM_NAME), 1);
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .expect("claim")["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!("eval-uid"));
        assert_eq!(claim["writerEpoch"], json!(1));
        // One role Pod POST, one dispatch reservation.
        assert_eq!(request_count(&kube, "POST", "pods"), 1);

        // A second reconcile observes; nothing is re-created or re-CAS'd.
        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await
        .expect("re-admission observes");
        assert_eq!(request_count(&kube, "PATCH", CLAIM_NAME), 1);
        assert_eq!(request_count(&kube, "POST", "pods"), 1);
        let writer = kube.get(&eval_key()).unwrap()["status"]["writer"].clone();
        assert_eq!(writer["epoch"], json!(1));
        let _ = events;
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn direct_spec_edits_are_refused_without_effects() {
    harness::run_local(async {
        use aiperf_kube::operator::engine::{
            client::KubeLeaseStore,
            namespace_claim::NamespaceClaim,
            registry::{CauseView, HandlerRegistry, ResourceSelector},
        };
        let kube = FakeKube::start().await;
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let claims = Rc::new(NamespaceClaim::new(
            String::new(),
            30,
            Rc::new(KubeLeaseStore::new(ctx.client().clone())),
            ctx.clock().clone(),
        ));
        claims.refresh_all().await;
        let mut registry = HandlerRegistry::new();
        aiperf_kube::operator::handlers::registration::register_all(&mut registry, &ctx, &claims);
        let registrations = registry.changing_handlers_for(&ResourceSelector::aiperf_evals());
        let registration = registrations
            .iter()
            .find(|handler| handler.id == "on_aiperfeval_spec_update/spec")
            .expect("production eval registration watches the entire spec");
        assert_eq!(registration.field, Some(vec!["spec".to_owned()]));
        assert!(registration.filters.when.is_some());
        for old in [None, Some(Value::Null)] {
            let (args, _) = harness::args(
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                eval_body(),
                old,
                None,
                &events.sink,
                ctx.clock(),
                None,
            );
            assert!(matches!(
                registration.handler.handle(args).await,
                Err(HandlerError::Permanent { .. })
            ));
        }
        let body = eval_body();
        let (args, _) = harness::args(
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            body.clone(),
            Some(body["spec"].clone()),
            Some(body["spec"].clone()),
            &events.sink,
            ctx.clock(),
            None,
        );
        registration
            .handler
            .handle(args)
            .await
            .expect("unchanged spec is accepted");
        for (previous_environment, environment) in [
            (
                json!([]),
                json!([{"environment":"TOKEN","secretName":"token","secretKey":"key"}]),
            ),
            (
                json!([{"environment":"TOKEN","secretName":"token","secretKey":"key"}]),
                json!([]),
            ),
            (
                json!([{"environment":"TOKEN","secretName":"token","secretKey":"key"}]),
                json!([{"environment":"TOKEN","secretName":"other","secretKey":"key"}]),
            ),
        ] {
            let mut body = eval_body();
            body["spec"]["taskEnvironment"] = previous_environment;
            let old = body["spec"].clone();
            body["spec"]["taskEnvironment"] = environment;
            body["metadata"]["generation"] = json!(2);
            let old_essence = json!({"spec": old});
            let new_essence = json!({"spec": body["spec"]});
            let resource = ResourceSelector::aiperf_evals();
            let mut cause = CauseView {
                resource: &resource,
                reason: aiperf_kube::operator::engine::handler::Reason::Update,
                body: &body,
                old: Some(&old_essence),
                new: Some(&new_essence),
                initial: false,
                deleted: false,
            };
            assert!(
                registry
                    .matched_changing_handlers(&cause)
                    .iter()
                    .any(|h| h.id == registration.id)
            );
            cause.old = Some(&new_essence);
            assert!(
                !registry
                    .matched_changing_handlers(&cause)
                    .iter()
                    .any(|h| h.id == registration.id)
            );
            let (args, patch) = harness::args(
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                body.clone(),
                Some(old),
                Some(body["spec"].clone()),
                &events.sink,
                ctx.clock(),
                None,
            );
            let outcome = registration.handler.handle(args).await;
            assert!(
                matches!(outcome, Err(HandlerError::Permanent { .. })),
                "{outcome:?}"
            );
            assert!(patch.borrow().is_empty());
        }
        // A refused edit can become the next diff-base. The retained digest
        // must still refuse it even when old/new now agree on the edited input.
        for status in [
            json!({"allocation":{"specSha256":SPEC_SHA}}),
            json!({"claimAdmission":{"reservation":{"specSha256":SPEC_SHA}}}),
        ] {
            let mut body = eval_body();
            body["spec"]["taskEnvironment"] = json!([{
                "environment":"TOKEN", "secretName":"other", "secretKey":"key"
            }]);
            body["status"] = status;
            let (args, _) = harness::args(
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                body.clone(),
                Some(body["spec"].clone()),
                Some(body["spec"].clone()),
                &events.sink,
                ctx.clock(),
                None,
            );
            assert!(matches!(
                registration.handler.handle(args).await,
                Err(HandlerError::Permanent { .. })
            ));
        }
        // Namespace ownership may finish an asynchronous read probe while the
        // native helper runs. Reads are not mutation effects.
        let requests = kube.requests();
        assert!(
            requests.iter().all(|request| request.method == "GET"),
            "update validation must not mutate cluster resources: {:?}",
            requests
                .iter()
                .map(|request| (&request.method, &request.path))
                .collect::<Vec<_>>()
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn reconcile_refuses_spec_rebinding_even_after_writer_termination() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["status"] = json!({
            "allocation": {"specSha256": SPEC_SHA},
            "writer": {"role":"controller", "epoch":1},
            "writerEpoch": 1, "writerTermination": {"epoch":1},
        });
        seed_eval(&kube, body.clone());
        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await
        .expect("unchanged completed writer is observed");
        body["spec"]["taskEnvironment"] = json!([{
            "environment":"TOKEN", "secretName":"other", "secretKey":"key"
        }]);
        seed_eval(&kube, body);
        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await;
        assert!(
            matches!(&outcome, Err(HandlerError::Unexpected { message }) if message.contains("spec") && message.contains("invalid")),
            "edited completed run must fail its native binding check: {outcome:?}"
        );
        assert!(
            kube.requests().is_empty(),
            "no new writer or acknowledged generation"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn unauthorized_slot_blocks_without_effects() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        // An empty registry admits no detached eval allocations.
        let (ctx, _stub) = stubbed_context_with(&kube, dir.path(), json!([]));
        let events = harness::Events::start(ctx.clock());
        seed_eval(&kube, eval_body());

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await
        .expect("denial is recorded, not retried");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("AdmissionBlocked"));
        assert_eq!(status["conditions"][0]["type"], json!("AdmissionBlocked"));
        assert_eq!(
            status["conditions"][0]["reason"],
            json!("eval allocation is not authorized for this submission")
        );
        // No cluster effects beyond the CR status write.
        assert!(
            kube.requests()
                .iter()
                .all(|request| request.path.contains("aiperfevals"))
        );
        let _ = events;
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn occupied_claim_blocks_without_touching_it() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        // A foreign owner holds the claim at epoch 3.
        kube.insert(
            "",
            "v1",
            "configmaps",
            "control",
            CLAIM_NAME,
            json!({
                "metadata": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
                "data": {"claim.json": serde_json::to_string(&json!({
                    "schema": "aiperf.eval.allocation-claim/1",
                    "slotSha256": SLOT_SHA,
                    "ownerUid": "foreign-uid",
                    "writerEpoch": 3,
                })).unwrap()},
            }),
        );
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        seed_eval(&kube, eval_body());

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await
        .expect("occupied claim blocks admission");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("AdmissionBlocked"));
        assert_eq!(
            status["conditions"][0]["reason"],
            json!("eval allocation is occupied; custody remains")
        );
        // The claim was never CAS'd.
        assert_eq!(request_count(&kube, "PATCH", CLAIM_NAME), 0);
        let claim = kube
            .get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap();
        assert!(
            claim["data"]["claim.json"]
                .as_str()
                .unwrap()
                .contains("foreign-uid")
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancel_before_any_effect_mints_no_execution_release() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["spec"]["cancel"] = json!(true);
        seed_eval(&kube, body);

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_cancel(c, a))
        })
        .await
        .expect("cancel settles");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("Cancelled"));
        assert_eq!(status["resourcesReleased"], json!(true));
        let receipt = &status["noExecutionReceipt"];
        assert_eq!(
            receipt["schema"],
            json!("aiperf.eval.no-execution-receipt/1")
        );
        assert_eq!(receipt["cause"], json!("cancelled"));
        assert_eq!(receipt["writerEpoch"], json!(0));
        // A never-reserved submission binds the submitted identity.
        assert!(receipt.get("specSha256").is_none());
        assert_eq!(receipt["submittedSpecSha256"].as_str().unwrap().len(), 64);
        assert_eq!(receipt["noExecution"], json!(true));
        // Admission is closed with the never-reserved settlement.
        assert_eq!(status["claimAdmission"]["closed"], json!(true));
        assert_eq!(
            status["claimAdmission"]["settlement"],
            json!({"disposition": "never-reserved"})
        );
        // The claim was never touched: no descriptor reads, no CAS.
        assert_eq!(request_count(&kube, "PATCH", CLAIM_NAME), 0);
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn reserved_cancellation_consumes_the_reserved_epoch_before_release() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        // A retained reservation without an allocation: the CR status carries
        // the open claim admission, the claim itself is still free.
        let mut body = eval_body();
        body["spec"]["cancel"] = json!(true);
        body["status"] = json!({
            "claimAdmission": {
                "schema": "aiperf.eval.claim-admission/1",
                "evalUid": "eval-uid",
                "closed": false,
                "reservation": {
                    "evalUid": "eval-uid",
                    "specSha256": SPEC_SHA,
                    "slotSha256": SLOT_SHA,
                    "claim": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
                    "resourceVersion": "5",
                    "writerEpoch": 1,
                },
            },
        });
        seed_eval(&kube, body);

        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_cancel(c, a))
        })
        .await;
        if let Err(error) = &outcome {
            panic!(
                "reserved cancel settles: {error:?}; trace: {:?}",
                kube.trace()
            );
        }

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("Cancelled"));
        assert_eq!(status["resourcesReleased"], json!(true));
        assert_eq!(status["noExecutionReceipt"]["writerEpoch"], json!(1));
        assert_eq!(status["noExecutionReceipt"]["cause"], json!("cancelled"));
        // The semantic identity binds because a reservation existed.
        assert_eq!(
            status["noExecutionReceipt"]["specSha256"]
                .as_str()
                .unwrap()
                .len(),
            64
        );
        // The reserved old-RV CAS was consumed: the claim's epoch advanced to
        // the reserved epoch without an owner ever being recorded.
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["writerEpoch"], json!(1));
        assert_eq!(claim["ownerUid"], json!(Value::Null));
    })
    .await;
}

/// A reserved unallocated release clears only THIS eval's owner and retains
/// the epoch; it never CASes a later owner's claim, and a repeat release is
/// idempotent. Ports the oracle's
/// `test_unallocated_release_requires_seal_and_never_touches_later_owner`.
#[tokio::test(flavor = "current_thread")]
async fn reserved_release_never_touches_a_later_or_released_owner() {
    harness::run_local(async {
        for (label, owner_uid, epoch) in [
            // A later eval took the claim: the release must leave it alone.
            ("later owner", Some("another-uid"), 2_u64),
            // The claim was already released by this eval: a repeat is a no-op.
            ("already released", None, 1_u64),
        ] {
            let kube = FakeKube::start().await;
            seed_slot(&kube);
            kube.insert(
                "",
                "v1",
                "configmaps",
                "control",
                CLAIM_NAME,
                json!({
                    "metadata": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
                    "data": {"claim.json": serde_json::to_string(&json!({
                        "schema": "aiperf.eval.allocation-claim/1",
                        "slotSha256": SLOT_SHA,
                        "ownerUid": owner_uid,
                        "writerEpoch": epoch,
                    })).unwrap()},
                }),
            );
            let dir = tempfile::tempdir().unwrap();
            let (ctx, _stub) = stubbed_context(&kube, dir.path());
            let events = harness::Events::start(ctx.clock());
            let mut body = eval_body();
            body["spec"]["cancel"] = json!(true);
            // The reservation is already closed, settled and sealed: the flow
            // goes straight to the claim handoff.
            body["status"] = json!({
                "claimAdmission": {
                    "schema": "aiperf.eval.claim-admission/1",
                    "evalUid": "eval-uid",
                    "closed": true,
                    "reservation": {
                        "evalUid": "eval-uid",
                        "specSha256": SPEC_SHA,
                        "slotSha256": SLOT_SHA,
                        "claim": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
                        "resourceVersion": "5",
                        "writerEpoch": 1,
                    },
                    "settlement": {"disposition": "owned", "resourceVersion": "2", "writerEpoch": 1},
                },
                "noExecutionReceipt": {
                    "schema": "aiperf.eval.no-execution-receipt/1",
                    "evalUid": "eval-uid",
                    "noExecution": true,
                    "unresolvedResources": 0,
                    "writerEpoch": 1,
                    "specSha256": SPEC_SHA,
                    "cause": "cancelled",
                },
                "resourcesReleased": true,
            });
            seed_eval(&kube, body);

            let outcome = call(&ctx, &events, &kube, |c, a| {
                Box::pin(eval_handlers::on_cancel(c, a))
            })
            .await;
            if let Err(error) = &outcome {
                panic!("{label}: the release settles: {error:?}; trace: {:?}", kube.trace());
            }

            assert_eq!(
                request_count(&kube, "PATCH", CLAIM_NAME),
                0,
                "{label}: a foreign or released owner is never CAS'd"
            );
            let claim: Value = serde_json::from_str(
                kube.get(&(
                    "".into(),
                    "v1".into(),
                    "configmaps".into(),
                    "control".into(),
                    CLAIM_NAME.into(),
                ))
                .unwrap()["data"]["claim.json"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                claim["ownerUid"],
                owner_uid.map_or(Value::Null, |uid| json!(uid)),
                "{label}: the owner is untouched"
            );
            assert_eq!(
                claim["writerEpoch"],
                json!(epoch),
                "{label}: the epoch is retained, never advanced"
            );
        }
    })
    .await;
}

/// Seed a fully admitted eval: allocation, custody, reservations, writer.
fn admitted_status(kube: &FakeKube, lease_holder: Option<&str>) -> Value {
    let custody_uids =
        |name: &str| json!({"name": name, "namespace": "control", "uid": format!("{name}-uid")});
    let mut status = json!({
        "phase": "Running",
        "writerEpoch": 1,
        "allocation": {
            "schema": "aiperf.eval.admission-status/1",
            "evalUid": "eval-uid",
            "specSha256": SPEC_SHA,
            "slotSha256": SLOT_SHA,
            "writerEpoch": 1,
            "claim": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
            "controlNamespace": {"name": "control", "uid": "control-uid"},
            "workloadNamespace": {"name": "workload", "uid": "workload-uid"},
            "pvc": {"name": "state", "uid": "state-uid"},
        },
        "controlCreatesDispatched": {
            "bootstrap": true, "workloadAnchor": true, "lease": true,
            "progress": true, "intent": true,
        },
        "controlCustody": {
            "bootstrap": custody_uids("bootstrap"),
            "workloadAnchor": {"name": "anchor", "namespace": "workload", "uid": "anchor-uid"},
            "lease": custody_uids("lease"),
            "progress": custody_uids("progress"),
            "intent": custody_uids("role-intent"),
            "pod": custody_uids("role"),
        },
        "writer": {
            "role": "controller",
            "epoch": 1,
            "podUid": "role-uid",
            "pod": {"name": "role", "namespace": "control", "uid": "role-uid"},
        },
    });
    // The live claim is owned by this eval at epoch 1.
    kube.insert(
        "",
        "v1",
        "configmaps",
        "control",
        CLAIM_NAME,
        json!({
            "metadata": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
            "data": {"claim.json": serde_json::to_string(&json!({
                "schema": "aiperf.eval.allocation-claim/1",
                "slotSha256": SLOT_SHA,
                "ownerUid": "eval-uid",
                "writerEpoch": 1,
            })).unwrap()},
        }),
    );
    // The retained control objects. The bootstrap CM carries the receipt
    // identity label the projection reads (the native materializer stamps it).
    for (name, namespace) in [
        ("bootstrap", "control"),
        ("anchor", "workload"),
        ("progress", "control"),
        ("role-intent", "control"),
    ] {
        let mut object = json!({
            "apiVersion": "v1", "kind": "ConfigMap",
            "metadata": {"name": name, "namespace": namespace, "uid": format!("{name}-uid")},
        });
        if name == "bootstrap" {
            object["metadata"]["labels"] =
                json!({"aiperf.nvidia.com/eval-identity": identity_digest()});
            object["immutable"] = json!(true);
            object["data"] = json!({"bootstrap.json": "{}"});
        }
        if name == "role-intent" {
            object["immutable"] = json!(true);
            object["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/eval-intent-custody"]);
        }
        if name == "anchor" {
            object["immutable"] = json!(true);
            object["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/eval-allocation-custody"]);
        }
        kube.insert("", "v1", "configmaps", namespace, name, object);
    }
    let mut lease = json!({
        "apiVersion": "coordination.k8s.io/v1", "kind": "Lease",
        "metadata": {"name": "lease", "namespace": "control", "uid": "lease-uid"},
        "spec": {},
    });
    if let Some(holder) = lease_holder {
        lease["spec"]["holderIdentity"] = json!(holder);
    }
    kube.insert(
        "coordination.k8s.io",
        "v1",
        "leases",
        "control",
        "lease",
        lease,
    );
    status["writerTermination"] = Value::Null;
    status
}

/// Missing and malformed Lease specs are unavailable evidence, never permission
/// to fence admission or retire the retained control objects.
async fn assert_malformed_lease_spec_retains_custody(spec: Option<Value>) {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["spec"]["cancel"] = json!(true);
        body["status"] = admitted_status(&kube, None);
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        let lease_key = (
            "coordination.k8s.io".into(),
            "v1".into(),
            "leases".into(),
            "control".into(),
            "lease".into(),
        );
        let mut lease = kube.get(&lease_key).unwrap();
        lease.as_object_mut().unwrap().remove("spec");
        if let Some(spec) = spec {
            lease["spec"] = spec;
        }
        kube.insert(
            "coordination.k8s.io",
            "v1",
            "leases",
            "control",
            "lease",
            lease,
        );
        let retained_lease = kube.get(&lease_key).unwrap();
        seed_eval(&kube, body);

        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_cancel(c, a))
        })
        .await;
        let Err(HandlerError::Unexpected { message, .. }) = outcome else {
            panic!("incomplete custody must retry without fencing: {outcome:?}");
        };
        assert_eq!(message, "eval custody observation is incomplete");
        assert_eq!(kube.get(&lease_key).unwrap(), retained_lease);
        assert_eq!(request_count(&kube, "PUT", "lease"), 0);
        assert!(
            kube.requests()
                .iter()
                .all(|request| request.method != "DELETE")
        );
        for (name, namespace) in [
            ("bootstrap", "control"),
            ("anchor", "workload"),
            ("progress", "control"),
            ("role-intent", "control"),
        ] {
            assert!(
                kube.get(&(
                    "".into(),
                    "v1".into(),
                    "configmaps".into(),
                    namespace.into(),
                    name.into()
                ))
                .is_some()
            );
        }
        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert!(status.get("admissionFence").is_none());
        assert!(status.get("noExecutionReceipt").is_none());
        assert!(status.get("resourcesReleased").is_none());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn custody_parity_missing_lease_spec_retries_without_fencing() {
    assert_malformed_lease_spec_retains_custody(None).await;
}

#[tokio::test(flavor = "current_thread")]
async fn custody_parity_nonobject_lease_spec_retries_without_panicking() {
    assert_malformed_lease_spec_retains_custody(Some(json!("corrupt"))).await;
}

#[tokio::test(flavor = "current_thread")]
async fn custody_parity_nonobject_writer_refuses_status_write() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        seed_eval(&kube, eval_body());
        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await
        .expect("initial admission succeeds");
        let mut body = kube.get(&eval_key()).unwrap();
        body["status"]["writer"] = json!("corrupt");
        seed_eval(&kube, body);
        let before = kube.requests().len();

        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await;
        let Err(HandlerError::Unexpected { message, .. }) = outcome else {
            panic!("malformed writer must conflict: {outcome:?}");
        };
        assert_eq!(message, "eval status observation is incomplete");
        assert_eq!(
            kube.get(&eval_key()).unwrap()["status"]["writer"],
            json!("corrupt")
        );
        assert!(
            kube.requests()[before..]
                .iter()
                .all(|request| request.method == "GET")
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn custody_parity_initialized_termination_uses_python_epoch_equality() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        for epoch in [json!(1.0), json!(true)] {
            let mut body = eval_body();
            body["status"] = admitted_status(&kube, None);
            body["status"]["writerTermination"] = json!({"epoch": epoch});
            seed_eval(&kube, body);
            let before = kube.requests().len();
            call(&ctx, &events, &kube, |c, a| {
                Box::pin(eval_handlers::reconcile(c, a))
            })
            .await
            .expect("a terminated current epoch needs no reinitialization");
            assert_eq!(kube.requests().len(), before);
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn custody_parity_missing_bootstrap_namespace_reports_key_error() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["status"] = admitted_status(&kube, None);
        body["status"]["controlCustody"]["bootstrap"]
            .as_object_mut()
            .unwrap()
            .remove("namespace");
        seed_eval(&kube, body);
        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::observe(c, a))
        })
        .await;
        let Err(HandlerError::Unexpected { message, .. }) = outcome else {
            panic!("missing bootstrap namespace must report KeyError: {outcome:?}");
        };
        assert_eq!(message, "'namespace'");
        assert_eq!(request_count(&kube, "GET", "bootstrap"), 0);
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancel_with_never_started_controller_seals_no_execution() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["spec"]["cancel"] = json!(true);
        // The Lease has no holder: the fence wins.
        body["status"] = admitted_status(&kube, None);
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        let pod = json!({
            "apiVersion": "v1", "kind": "Pod",
            "metadata": {"name": "role", "namespace": "control", "uid": "role-uid",
                         "finalizers": ["aiperf.nvidia.com/eval-role-custody"]},
            "spec": {"nodeName": "node-a", "containers": [{"name": "controller"}]},
            "status": {"phase": "Pending"},
        });
        kube.insert("", "v1", "pods", "control", "role", pod);
        seed_eval(&kube, body);

        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_cancel(c, a))
        })
        .await;
        if let Err(error) = &outcome {
            panic!(
                "fenced cancel seals: {error:?}; status: {:?}",
                kube.get(&eval_key()).unwrap()["status"]
            );
        }

        let stored = kube.get(&eval_key()).unwrap();
        let status = &stored["status"];
        assert_eq!(status["phase"], json!("Cancelled"));
        assert_eq!(status["resourcesReleased"], json!(true));
        assert_eq!(status["noExecutionReceipt"]["cause"], json!("cancelled"));
        assert_eq!(status["noExecutionReceipt"]["writerEpoch"], json!(1));
        // The fence was recorded and the claim handed off.
        let fence = &status["admissionFence"];
        assert_eq!(fence["epoch"], json!(1));
        assert!(
            fence["holderIdentity"]
                .as_str()
                .unwrap()
                .starts_with("ae-no-admission-")
        );
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!(Value::Null));
        // Every fenced control object was retired, including the writer Pod.
        for key in [
            (
                "".to_owned(),
                "v1".to_owned(),
                "configmaps".to_owned(),
                "control".to_owned(),
                "bootstrap".to_owned(),
            ),
            (
                "".to_owned(),
                "v1".to_owned(),
                "configmaps".to_owned(),
                "workload".to_owned(),
                "anchor".to_owned(),
            ),
            (
                "".to_owned(),
                "v1".to_owned(),
                "configmaps".to_owned(),
                "control".to_owned(),
                "progress".to_owned(),
            ),
            (
                "".to_owned(),
                "v1".to_owned(),
                "configmaps".to_owned(),
                "control".to_owned(),
                "role-intent".to_owned(),
            ),
            (
                "".to_owned(),
                "v1".to_owned(),
                "pods".to_owned(),
                "control".to_owned(),
                "role".to_owned(),
            ),
            (
                "coordination.k8s.io".to_owned(),
                "v1".to_owned(),
                "leases".to_owned(),
                "control".to_owned(),
                "lease".to_owned(),
            ),
        ] {
            assert!(kube.get(&key).is_none(), "{key:?} must be retired");
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancel_with_live_controller_drains_without_deleting() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["spec"]["cancel"] = json!(true);
        // A native holder is live: the fence can never clear it.
        body["status"] = admitted_status(&kube, Some("ae-nativeholder"));
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        kube.insert(
            "",
            "v1",
            "pods",
            "control",
            "role",
            json!({
                "apiVersion": "v1", "kind": "Pod",
                "metadata": {"name": "role", "namespace": "control", "uid": "role-uid",
                             "finalizers": ["aiperf.nvidia.com/eval-role-custody"]},
                "spec": {"nodeName": "node-a", "containers": [{"name": "controller"}]},
                "status": {"phase": "Running"},
            }),
        );
        seed_eval(&kube, body);

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_cancel(c, a))
        })
        .await
        .expect("cancel drains");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("Draining"));
        // The operator never deletes the writer Pod, and the claim stays held.
        assert!(
            kube.get(&(
                "".into(),
                "v1".into(),
                "pods".into(),
                "control".into(),
                "role".into()
            ))
            .is_some()
        );
        assert_eq!(request_count(&kube, "DELETE", "role"), 0);
        assert!(status.get("noExecutionReceipt").is_none());
        assert!(status.get("admissionFence").is_none());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn delete_waits_for_release_evidence() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["metadata"]["deletionTimestamp"] = json!("2026-10-20T00:00:00Z");
        // The engine installs the operator finalizer before delete handlers
        // run; without it the apiserver would collect the object immediately.
        body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        body["status"] = admitted_status(&kube, Some("ae-nativeholder"));
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        seed_eval(&kube, body);

        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_delete(c, a))
        })
        .await;
        let Err(HandlerError::Temporary { message, .. }) = outcome else {
            panic!(
                "deletion must await a validated release receipt: {outcome:?}; trace: {:?}",
                kube.trace()
            );
        };
        assert_eq!(message, "eval deletion awaits a validated release receipt");
        // The run drains; the claim is never cleared without a release receipt.
        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("Draining"));
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!("eval-uid"));
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminated_controller_without_seal_leaves_unresolved_custody() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["status"] = admitted_status(&kube, Some("ae-native-holder"));
        body["status"].as_object_mut().unwrap().remove("writerTermination");
        // The writer Pod terminated with its finalizer plus an unrelated one.
        kube.insert("", "v1", "pods", "control", "role", json!({
            "apiVersion": "v1", "kind": "Pod",
            "metadata": {"name": "role", "namespace": "control", "uid": "role-uid",
                         "finalizers": ["aiperf.nvidia.com/eval-role-custody", "other.example/owner"]},
            "spec": {"nodeName": "node-a"},
            "status": {
                "phase": "Failed",
                "containerStatuses": [{
                    "name": "controller",
                    "state": {"terminated": {"exitCode": 1, "reason": "Error",
                                             "startedAt": "2026-10-19T00:01:00Z",
                                             "finishedAt": "2026-10-19T00:02:00Z"}},
                }],
            },
        }));
        seed_eval(&kube, body);

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::observe(c, a))
        })
        .await
        .expect("termination is recorded");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        let termination = &status["writerTermination"];
        assert_eq!(termination["epoch"], json!(1));
        assert_eq!(termination["podUid"], json!("role-uid"));
        assert_eq!(termination["nodeName"], json!("node-a"));
        assert_eq!(termination["containers"][0]["exitCode"], json!(1));
        assert_eq!(termination["containers"][0]["state"], json!("terminated"));
        // MVP: no successor, visible unresolved custody.
        assert_eq!(status["phase"], json!("ResumeRequired"));
        assert!(status["resultsSealed"].is_null() || !status["resultsSealed"].as_bool().unwrap());
        assert!(
            status["conditions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["type"] == json!("CleanupUncertain")
                    && c["reason"].as_str().unwrap().starts_with("WriterTerminatedUnsealed:"))
        );
        // The operator's finalizer was released; the unrelated one preserved.
        let pod = kube
            .get(&("".into(), "v1".into(), "pods".into(), "control".into(), "role".into()))
            .expect("a terminating pod with a foreign finalizer remains");
        assert_eq!(
            pod["metadata"]["finalizers"],
            json!(["other.example/owner"])
        );
        // Idempotent: a second observe reuses the recorded termination.
        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::observe(c, a))
        })
        .await
        .expect("re-observation is stable");
        let again = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(again["writerTermination"], termination.clone());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn absent_writer_pod_is_never_termination() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["status"] = admitted_status(&kube, Some("ae-native-holder"));
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        // No Pod object at all.
        seed_eval(&kube, body);

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::observe(c, a))
        })
        .await
        .expect("absence is not evidence");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert!(status.get("writerTermination").is_none());
        assert_eq!(status["phase"], json!("Running"));
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn running_writer_marks_running() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["status"] = admitted_status(&kube, Some("ae-native-holder"));
        body["status"]["phase"] = json!("Initializing");
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        kube.insert(
            "",
            "v1",
            "pods",
            "control",
            "role",
            json!({
                "apiVersion": "v1", "kind": "Pod",
                "metadata": {"name": "role", "namespace": "control", "uid": "role-uid",
                             "finalizers": ["aiperf.nvidia.com/eval-role-custody"]},
                "spec": {"nodeName": "node-a", "containers": [{"name": "controller"}]},
                "status": {"phase": "Running"},
            }),
        );
        seed_eval(&kube, body);

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::observe(c, a))
        })
        .await
        .expect("running writer projects Running");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("Running"));
    })
    .await;
}

/// A validated result receipt for the seeded writer (`role-uid`, epoch 1).
fn result_receipt_cm(disposition: &str) -> Value {
    json!({
        "apiVersion": "v1", "kind": "ConfigMap",
        "metadata": {
            "name": "ae-result", "namespace": "control", "uid": "result-receipt-uid",
            "labels": {"aiperf.nvidia.com/eval-identity": identity_digest(),
                       "aiperf.nvidia.com/eval-receipt": "result"},
        },
        "immutable": true,
        "data": {"receipt.json": serde_json::to_string(&json!({
            "schema": "aiperf.eval.result-receipt/1",
            "binding": {
                "evalUid": "eval-uid",
                "specSha256": SPEC_SHA,
                "slotSha256": SLOT_SHA,
                "sealingWriter": {"epoch": 1, "podUid": "role-uid"},
                "publishingWriter": {"epoch": 1, "podUid": "role-uid"},
            },
            "sealSha256": "d".repeat(64),
            "report": {"schema": "aiperf.eval.report-pointer/1", "generation": 1,
                       "manifest_sha256": "e".repeat(64)},
            "journalPrefixes": [{"generation": 0, "content": {"sha256": "f".repeat(64), "bytes": 10}}],
            "custodySha256": "0".repeat(64),
            "coverage": {"requested": 5, "inflight": 0, "terminal": 4,
                         "scored": 4, "excluded": 1, "noTerminal": 0},
            "disposition": disposition,
            "cleanupUnresolved": 0,
            "cleanupManifestSha256": "1".repeat(64),
        })).unwrap()},
    })
}

fn release_receipt_cm() -> Value {
    json!({
        "apiVersion": "v1", "kind": "ConfigMap",
        "metadata": {
            "name": "ae-release", "namespace": "control", "uid": "release-receipt-uid",
            "labels": {"aiperf.nvidia.com/eval-identity": identity_digest(),
                       "aiperf.nvidia.com/eval-receipt": "release"},
        },
        "immutable": true,
        "data": {"receipt.json": serde_json::to_string(&json!({
            "schema": "aiperf.eval.release-receipt/1",
            "binding": {
                "evalUid": "eval-uid",
                "specSha256": SPEC_SHA,
                "slotSha256": SLOT_SHA,
                "sealingWriter": {"epoch": 1, "podUid": "role-uid"},
                "publishingWriter": {"epoch": 1, "podUid": "role-uid"},
            },
            "custodySha256": "0".repeat(64),
            "releaseManifestSha256": "1".repeat(64),
            "releasedResources": 6,
            "pendingCreates": 0,
            "unresolvedResources": 0,
        })).unwrap()},
    })
}

/// `sha256("eval-uid")[:32]` — the stub materializer's identity label.
fn identity_digest() -> &'static str {
    "c44d23b4857780e9c04393982361403d"
}

/// Seed the bootstrap CM the receipt projection reads its identity from.
fn seed_bootstrap(kube: &FakeKube) {
    kube.insert(
        "",
        "v1",
        "configmaps",
        "control",
        "bootstrap",
        json!({
            "apiVersion": "v1", "kind": "ConfigMap",
            "metadata": {"name": "bootstrap", "namespace": "control", "uid": "bootstrap-uid",
                         "labels": {"aiperf.nvidia.com/eval-identity": identity_digest()}},
            "immutable": true,
            "data": {"bootstrap.json": "{}"},
        }),
    );
}

#[tokio::test(flavor = "current_thread")]
async fn observe_projects_validated_receipts_and_releases_the_claim() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        // Seeded as if the writer sealed and released: custody holds the six
        // objects, the claim is ours at epoch 1, the Lease has the native
        // holder (the writer already exited and released its objects; the
        // operator only projects receipts and hands the slot off).
        body["status"] = admitted_status(&kube, Some("ae-native-holder"));
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        body["status"]["controlCustody"]
            .as_object_mut()
            .unwrap()
            .insert(
                "bootstrap".to_owned(),
                json!({"name": "bootstrap", "namespace": "control", "uid": "bootstrap-uid"}),
            );
        seed_bootstrap(&kube);
        seed_eval(&kube, body);
        kube.insert(
            "",
            "v1",
            "configmaps",
            "control",
            "ae-result",
            result_receipt_cm("completed"),
        );
        kube.insert(
            "",
            "v1",
            "configmaps",
            "control",
            "ae-release",
            release_receipt_cm(),
        );

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::observe(c, a))
        })
        .await
        .expect("receipts project");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["resultsSealed"], json!(true));
        assert_eq!(status["phase"], json!("Completed"));
        assert_eq!(status["disposition"], json!("completed"));
        assert_eq!(status["report"]["manifest_sha256"], json!("e".repeat(64)));
        assert!(status["report"].get("manifestSha256").is_none());
        assert_eq!(status["coverage"]["terminal"], json!(4));
        assert_eq!(
            status["resultReceipt"],
            json!({"name": "ae-result", "namespace": "control", "uid": "result-receipt-uid"})
        );
        assert_eq!(status["resourcesReleased"], json!(true));
        assert_eq!(
            status["releaseReceipt"],
            json!({"name": "ae-release", "namespace": "control", "uid": "release-receipt-uid"})
        );
        // The release receipt's handoff retired the claim custody objects and
        // freed the claim: result projected before release even co-listed.
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!(Value::Null));
        assert!(
            kube.get(&(
                "coordination.k8s.io".into(),
                "v1".into(),
                "leases".into(),
                "control".into(),
                "lease".into()
            ))
            .is_none(),
            "the old Lease custody was retired"
        );
        // Result was projected before the release: the status patch recording
        // `resultsSealed` precedes the one recording `resourcesReleased`.
        let all_requests = kube.requests();
        let patches: Vec<_> = all_requests
            .iter()
            .filter(|request| request.method == "PATCH" && bare_path(request).ends_with("/status"))
            .collect();
        let sealed_at = patches.iter().position(|request| {
            request.body.pointer("/status/resultsSealed") == Some(&json!(true))
        });
        let released_at = patches.iter().position(|request| {
            request.body.pointer("/status/resourcesReleased") == Some(&json!(true))
        });
        assert!(sealed_at.is_some() && sealed_at < released_at);
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn observe_rejects_a_forged_receipt_without_status_change() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["status"] = admitted_status(&kube, Some("ae-native-holder"));
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        seed_bootstrap(&kube);
        seed_eval(&kube, body);
        // A self-describing receipt whose binding belongs to another eval.
        let mut forged = result_receipt_cm("completed");
        let mut receipt: Value =
            serde_json::from_str(forged["data"]["receipt.json"].as_str().unwrap()).unwrap();
        receipt["binding"]["evalUid"] = json!("other-eval-uid");
        forged["data"]["receipt.json"] = json!(serde_json::to_string(&receipt).unwrap());
        kube.insert("", "v1", "configmaps", "control", "ae-result", forged);

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::observe(c, a))
        })
        .await
        .expect("a rejected receipt is skipped, not fatal");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert!(status.get("resultsSealed").is_none());
        assert!(status.get("resultReceipt").is_none());
        assert!(status.get("resourcesReleased").is_none());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn resume_request_is_explicitly_refused_without_dispatch() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["spec"]["resumeEpoch"] = json!(1);
        body["status"] = admitted_status(&kube, Some("ae-native-holder"));
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        seed_eval(&kube, body);
        let before = kube.requests().len();

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_resume(c, a))
        })
        .await
        .expect("resume refusal is recorded");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert!(status["conditions"].as_array().unwrap().iter().any(|c| {
            c["type"] == json!("CleanupUncertain")
                && c["reason"]
                    .as_str()
                    .unwrap()
                    .starts_with("ResumeUnsupported:")
        }));
        // A live writer is never disturbed: the refusal writes no phase and
        // no new Pod.
        assert_eq!(status["phase"], json!("Running"));
        assert!(
            kube.requests()[before..]
                .iter()
                .all(|request| !(request.method == "POST" && request.path.ends_with("/pods")))
        );
    })
    .await;
}

/// Seed the released status: resourcesReleased with a validated release
/// receipt behind full custody, ready for terminal handoff on delete.
fn released_eval(kube: &FakeKube, claim_owner: Option<&str>, claim_epoch: u64) {
    let mut status = admitted_status(kube, None);
    status.as_object_mut().unwrap().remove("writerTermination");
    status["resourcesReleased"] = json!(true);
    status["releaseReceipt"] =
        json!({"name": "ae-release", "namespace": "control", "uid": "release-receipt-uid"});
    // The live claim reflects the caller's chosen handoff state.
    kube.insert(
        "",
        "v1",
        "configmaps",
        "control",
        CLAIM_NAME,
        json!({
            "metadata": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
            "data": {"claim.json": serde_json::to_string(&json!({
                "schema": "aiperf.eval.allocation-claim/1",
                "slotSha256": SLOT_SHA,
                "ownerUid": claim_owner,
                "writerEpoch": claim_epoch,
            })).unwrap()},
        }),
    );
    let mut body = eval_body();
    body["metadata"]["deletionTimestamp"] = json!("2026-10-20T00:00:00Z");
    // The engine installs the operator finalizer before delete handlers run.
    body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
    body["status"] = status;
    seed_eval(kube, body);
}

#[tokio::test(flavor = "current_thread")]
async fn delete_retires_anchors_and_hands_off_in_exact_order() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        released_eval(&kube, Some("eval-uid"), 1);

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_delete(c, a))
        })
        .await
        .expect("terminal delete completes");

        // Anchors (per-run) retired; lease/progress (claim custody) retired;
        // claim freed.
        for key in [
            (
                "".to_owned(),
                "v1".to_owned(),
                "configmaps".to_owned(),
                "workload".to_owned(),
                "anchor".to_owned(),
            ),
            (
                "".to_owned(),
                "v1".to_owned(),
                "configmaps".to_owned(),
                "control".to_owned(),
                "role-intent".to_owned(),
            ),
            (
                "".to_owned(),
                "v1".to_owned(),
                "configmaps".to_owned(),
                "control".to_owned(),
                "progress".to_owned(),
            ),
            (
                "coordination.k8s.io".to_owned(),
                "v1".to_owned(),
                "leases".to_owned(),
                "control".to_owned(),
                "lease".to_owned(),
            ),
        ] {
            assert!(kube.get(&key).is_none(), "{key:?} must be retired");
        }
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!(Value::Null));
        assert_eq!(claim["writerEpoch"], json!(1));

        // Exact ordering: each object observed absent before the next effect,
        // the claim CAS strictly last.
        let order: Vec<(String, String)> = kube
            .requests()
            .iter()
            .filter(|request| {
                request.path.contains("/leases/")
                    || request.path.contains("/progress")
                    || bare_path(request).ends_with(CLAIM_NAME)
            })
            .map(|request| (request.method.clone(), request.path.clone()))
            .collect();
        let cas_index = order
            .iter()
            .position(|(method, path)| {
                method == "PATCH" && path.split('?').next().unwrap_or(path).ends_with(CLAIM_NAME)
            })
            .expect("claim CAS happened");
        let last_lease_delete = order
            .iter()
            .rposition(|(method, path)| method == "DELETE" && path.contains("/leases/"))
            .expect("lease deleted");
        assert!(last_lease_delete < cas_index);
        // The lease was re-observed after its delete and before the CAS.
        let lease_gets_after_delete = order
            .iter()
            .skip(last_lease_delete)
            .take(cas_index - last_lease_delete)
            .filter(|(method, path)| method == "GET" && path.contains("/leases/"))
            .count();
        assert!(
            lease_gets_after_delete >= 1,
            "exact disappearance precedes the CAS"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn historical_handoff_never_touches_the_next_incarnation() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        // The claim already belongs to the next eval at a later epoch.
        released_eval(&kube, Some("next-eval-uid"), 2);
        // And the Lease object is the next incarnation's.
        kube.insert(
            "coordination.k8s.io",
            "v1",
            "leases",
            "control",
            "lease",
            json!({
                "apiVersion": "coordination.k8s.io/v1", "kind": "Lease",
                "metadata": {"name": "lease", "namespace": "control", "uid": "next-lease-uid"},
                "spec": {"holderIdentity": "ae-native-next"},
            }),
        );

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_delete(c, a))
        })
        .await
        .expect("historical handoff is a no-op for custody");

        // The next incarnation's lease and claim survive untouched; per-run
        // anchors are still retired (they belong to this run).
        let lease = kube
            .get(&(
                "coordination.k8s.io".into(),
                "v1".into(),
                "leases".into(),
                "control".into(),
                "lease".into(),
            ))
            .expect("next lease survives");
        assert_eq!(lease["metadata"]["uid"], json!("next-lease-uid"));
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!("next-eval-uid"));
        assert_eq!(claim["writerEpoch"], json!(2));
        assert!(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "workload".into(),
                "anchor".into()
            ))
            .is_none(),
            "the per-run anchor is retired even after handoff"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn stale_observer_reclassifies_before_touching_a_new_owner() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        released_eval(&kube, Some("eval-uid"), 1);

        // Another observer finishes the handoff while this one holds the old
        // claim version: the CAS loses its resourceVersion race, the flow
        // reclassifies, and the new owner is never touched.
        let store = kube.handle();
        let swapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let swapped_in_hook = std::sync::Arc::clone(&swapped);
        kube.observe(move |request| {
            if request.method == "DELETE"
                && request.path.contains("/progress")
                && !swapped_in_hook.swap(true, std::sync::atomic::Ordering::SeqCst)
            {
                store.insert("", "v1", "configmaps", "control", CLAIM_NAME, json!({
                    "metadata": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
                    "data": {"claim.json": serde_json::to_string(&json!({
                        "schema": "aiperf.eval.allocation-claim/1",
                        "slotSha256": SLOT_SHA,
                        "ownerUid": "next-eval-uid",
                        "writerEpoch": 2,
                    })).unwrap()},
                }));
            }
        });

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_delete(c, a))
        })
        .await
        .expect("reclassified handoff completes");

        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!("next-eval-uid"));
        assert_eq!(claim["writerEpoch"], json!(2));
        let lease = kube.get(&(
            "coordination.k8s.io".into(),
            "v1".into(),
            "leases".into(),
            "control".into(),
            "lease".into(),
        ));
        // The old lease WAS deleted before the CAS lost the race (the race
        // fired on the progress delete, after the lease retirement).
        assert!(lease.is_none());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn lost_reservation_ack_never_grants_a_second_acquisition() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        seed_eval(&kube, eval_body());

        // The reservation write lands but its response is lost.
        kube.reply_applied(
            Some("PATCH"),
            Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/submission/aiperfevals/eval/status"),
            504,
            json!({"status": "Failure"}),
        );
        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await;
        assert!(
            matches!(outcome, Err(HandlerError::Unexpected { .. })),
            "a lost status response is unavailable, not assumed: {outcome:?}"
        );

        // The retry observes the retained reservation; without a proven
        // acquisition the claim state is honestly unresolved.
        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await;
        let Err(HandlerError::Temporary { message, .. }) = outcome else {
            panic!("unresolved acquisition retries: {outcome:?}");
        };
        assert_eq!(message, "eval claim acquisition outcome remains unresolved");
        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("AdmissionBlocked"));
        assert_eq!(
            status["conditions"][0]["reason"],
            json!("claim acquisition outcome unresolved; cancel or delete to settle")
        );
        // The claim was never CAS'd — no second grant under a new version.
        assert_eq!(request_count(&kube, "PATCH", CLAIM_NAME), 0);

        // The delayed acquisition then lands under the reserved version; the
        // next reconcile observes the owned claim and proceeds, clearing the
        // condition.
        kube.handle().insert(
            "",
            "v1",
            "configmaps",
            "control",
            CLAIM_NAME,
            json!({
                "metadata": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
                "data": {"claim.json": serde_json::to_string(&json!({
                    "schema": "aiperf.eval.allocation-claim/1",
                    "slotSha256": SLOT_SHA,
                    "ownerUid": "eval-uid",
                    "writerEpoch": 1,
                })).unwrap()},
            }),
        );

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await
        .expect("the late success completes admission");
        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert_eq!(status["phase"], json!("Initializing"));
        assert!(
            !status["conditions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["type"] == json!("AdmissionBlocked")),
            "the allocation acknowledgement clears the condition"
        );
        assert_eq!(request_count(&kube, "POST", "pods"), 1);
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn lost_pod_custody_ack_reobserves_without_a_second_post() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        seed_eval(&kube, eval_body());

        // The FINAL status write of initialize (the pod custody record) lands
        // but its response is lost.
        kube.reply_applied_when(
            Some("PATCH"),
            Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/submission/aiperfevals/eval/status"),
            "/status/controlCustody/pod",
            504,
            json!({"status": "Failure"}),
        );
        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await;
        assert!(
            matches!(outcome, Err(HandlerError::Unexpected { .. })),
            "the lost pod-custody ack is unavailable: {outcome:?}"
        );
        assert_eq!(request_count(&kube, "POST", "pods"), 1);

        // The retry re-observes the retained UID; no second POST, and the
        // writer record follows.
        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await
        .expect("the retry completes without a second POST");
        assert_eq!(request_count(&kube, "POST", "pods"), 1);
        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        let pod_uid = status["controlCustody"]["pod"]["uid"].as_str().unwrap();
        assert_eq!(status["writer"]["podUid"], json!(pod_uid));
        assert_eq!(status["phase"], json!("Initializing"));
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn null_conditions_reject_the_allocation_acknowledgement() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["status"] = json!({
            "phase": "Pending",
            "conditions": Value::Null,
            "claimAdmission": {
                "schema": "aiperf.eval.claim-admission/1",
                "evalUid": "eval-uid",
                "closed": false,
                "reservation": {
                    "evalUid": "eval-uid",
                    "specSha256": SPEC_SHA,
                    "slotSha256": SLOT_SHA,
                    "claim": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
                    "resourceVersion": "5",
                    "writerEpoch": 1,
                },
            },
        });
        seed_eval(&kube, body);
        // The reserved acquisition has landed, so admission reaches the
        // allocation acknowledgement — whose conditions list is null.
        kube.handle().insert(
            "",
            "v1",
            "configmaps",
            "control",
            CLAIM_NAME,
            json!({
                "metadata": {"name": CLAIM_NAME, "namespace": "control", "uid": "claim-uid"},
                "data": {"claim.json": serde_json::to_string(&json!({
                    "schema": "aiperf.eval.allocation-claim/1",
                    "slotSha256": SLOT_SHA,
                    "ownerUid": "eval-uid",
                    "writerEpoch": 1,
                })).unwrap()},
            }),
        );

        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::reconcile(c, a))
        })
        .await;
        // The conflict surfaces inside `initialize_eval_controller`, outside
        // `_fresh_admission`'s catch arms — kopf's default backoff for an
        // uncaught exception, i.e. `Unexpected`, not the reconcile retry.
        let Err(HandlerError::Unexpected { message, .. }) = outcome else {
            panic!("a null conditions list conflicts: {outcome:?}");
        };
        assert!(
            message.contains("eval status conditions are malformed"),
            "{message}"
        );
        // No resource was created behind the malformed status.
        assert!(
            kube.requests()
                .iter()
                .all(|request| request.method != "POST")
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn null_container_terminated_state_is_not_termination() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["status"] = admitted_status(&kube, Some("ae-native-holder"));
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        kube.insert(
            "",
            "v1",
            "pods",
            "control",
            "role",
            json!({
                "apiVersion": "v1", "kind": "Pod",
                "metadata": {"name": "role", "namespace": "control", "uid": "role-uid"},
                "spec": {"nodeName": "node-a", "containers": [{"name": "controller"}]},
                "status": {
                    "phase": "Failed",
                    "containerStatuses": [{"name": "controller", "state": {"terminated": null}}],
                },
            }),
        );
        seed_eval(&kube, body);

        call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::observe(c, a))
        })
        .await
        .expect("a null terminated state is not termination");

        let status = kube.get(&eval_key()).unwrap()["status"].clone();
        assert!(status.get("writerTermination").is_none());
        assert_eq!(status["phase"], json!("Running"));
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn null_lease_custody_skips_the_slot_check_and_reports_unacknowledged() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = eval_body();
        body["spec"]["cancel"] = json!(true);
        body["status"] = admitted_status(&kube, Some("ae-nativeholder"));
        body["status"]
            .as_object_mut()
            .unwrap()
            .remove("writerTermination");
        // A present-null lease custody entry: Python's `lease is not None`
        // skips the slot binding check, and the fence block then reports the
        // unacknowledged Lease creation — never a binding conflict.
        body["status"]["controlCustody"]["lease"] = Value::Null;
        seed_eval(&kube, body);

        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_cancel(c, a))
        })
        .await;
        let Err(HandlerError::Unexpected { message, .. }) = outcome else {
            panic!("null lease custody is unacknowledged, not a conflict: {outcome:?}");
        };
        assert_eq!(
            message,
            "eval admission Lease creation remains unacknowledged"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn delete_ack_without_observed_deletion_retries_independently() {
    harness::run_local(async {
        let kube = FakeKube::start().await;
        seed_slot(&kube);
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _stub) = stubbed_context(&kube, dir.path());
        let events = harness::Events::start(ctx.clock());
        released_eval(&kube, Some("eval-uid"), 1);

        // The first lease DELETE acknowledges but the object stays: a lost
        // response is never disappearance.
        kube.reply(
            Some("DELETE"),
            Some("/apis/coordination.k8s.io/v1/namespaces/control/leases/lease"),
            200,
            json!({"status": "Success"}),
        );
        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_delete(c, a))
        })
        .await;
        // The anchors were retired first; the lease retirement reports
        // unconfirmed and the claim stays held.
        let Err(HandlerError::Unexpected { .. }) = outcome else {
            panic!("an unobserved deletion is unconfirmed, not success: {outcome:?}");
        };
        assert!(
            kube.get(&(
                "coordination.k8s.io".into(),
                "v1".into(),
                "leases".into(),
                "control".into(),
                "lease".into()
            ))
            .is_some(),
            "the acknowledged-but-retained lease survives"
        );
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!("eval-uid"));

        // The retry observes real absence after a genuine delete.
        let outcome = call(&ctx, &events, &kube, |c, a| {
            Box::pin(eval_handlers::on_delete(c, a))
        })
        .await;
        outcome.expect("the retry completes the handoff");
        let claim: Value = serde_json::from_str(
            kube.get(&(
                "".into(),
                "v1".into(),
                "configmaps".into(),
                "control".into(),
                CLAIM_NAME.into(),
            ))
            .unwrap()["data"]["claim.json"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(claim["ownerUid"], json!(Value::Null));
    })
    .await;
}
