// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executable checks for the shared fake's actual HTTP/patch boundary.

use kube::{
    Api,
    api::{
        ApiResource, DeleteParams, DynamicObject, ListParams, Patch, PatchParams, PostParams,
        Preconditions,
    },
    core::GroupVersionKind,
};
use serde_json::{Value, json};

use crate::operator_handlers_integration::fake_kube::FakeKube;

fn api(fake: &FakeKube) -> Api<DynamicObject> {
    let resource = ApiResource::from_gvk_with_plural(
        &GroupVersionKind::gvk("aiperf.nvidia.com", "v1alpha1", "AIPerfJob"),
        "aiperfjobs",
    );
    Api::namespaced_with(fake.client(), "bench", &resource)
}

fn seed(fake: &FakeKube) {
    fake.insert("aiperf.nvidia.com","v1alpha1","aiperfjobs","bench","job",json!({
        "apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob","metadata":{"name":"job","uid":"uid-1","resourceVersion":"1","labels":{"app":"aiperf"}},
        "status":{"phase":"Running","error":"stale","startupIssue":{"reason":"old"}}}));
}

fn code(error: kube::Error) -> u16 {
    match error {
        kube::Error::Api(status) => status.code,
        other => panic!("unexpected client error: {other}"),
    }
}

#[tokio::test]
async fn merge_patch_checks_version_and_null_deletes_the_key() {
    let fake = FakeKube::start().await;
    seed(&fake);
    let api = api(&fake);
    let stale = json!({"metadata":{"resourceVersion":"0"},"status":{"error":null}});
    assert_eq!(
        code(
            api.patch_status("job", &PatchParams::default(), &Patch::Merge(&stale))
                .await
                .unwrap_err()
        ),
        409
    );
    let patch =
        json!({"metadata":{"resourceVersion":"1"},"status":{"error":null,"phase":"Cancelled"}});
    let patched = serde_json::to_value(
        api.patch_status("job", &PatchParams::default(), &Patch::Merge(&patch))
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(patched["status"].get("error").is_none());
    assert_eq!(patched["status"]["phase"], "Cancelled");
    assert_ne!(patched["metadata"]["resourceVersion"], "1");
    let calls = fake.requests();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].method, "PATCH");
    assert_eq!(calls[1].body, patch);
    assert_eq!(calls[1].resource_version_precondition(), Some(&json!("1")));
    assert!(
        calls[1].path.ends_with("/aiperfjobs/job/status?")
            || calls[1]
                .path
                .split('?')
                .next()
                .unwrap()
                .ends_with("/aiperfjobs/job/status")
    );
}

#[tokio::test]
async fn json_patch_has_real_test_operations_and_uid_delete_preconditions() {
    let fake = FakeKube::start().await;
    seed(&fake);
    let api = api(&fake);
    let bad: json_patch::Patch = serde_json::from_value(json!([
        {"op":"test","path":"/metadata/uid","value":"replacement"},
        {"op":"add","path":"/status/phase","value":"Failed"}]))
    .unwrap();
    assert_eq!(
        code(
            api.patch("job", &PatchParams::default(), &Patch::<Value>::Json(bad))
                .await
                .unwrap_err()
        ),
        422
    );
    let good: json_patch::Patch = serde_json::from_value(json!([
        {"op":"test","path":"/metadata/uid","value":"uid-1"},
        {"op":"test","path":"/metadata/resourceVersion","value":"1"},
        {"op":"add","path":"/status/phase","value":"Completed"}]))
    .unwrap();
    api.patch("job", &PatchParams::default(), &Patch::<Value>::Json(good))
        .await
        .unwrap();
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some("replacement".into()),
            resource_version: None,
        }),
        ..DeleteParams::default()
    };
    assert_eq!(code(api.delete("job", &params).await.unwrap_err()), 409);
    assert_eq!(
        api.get("job").await.unwrap().data["status"]["phase"],
        "Completed"
    );
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some("uid-1".into()),
            resource_version: None,
        }),
        ..DeleteParams::default()
    };
    api.delete("job", &params).await.unwrap();
    assert_eq!(code(api.get("job").await.unwrap_err()), 404);
    assert_eq!(
        fake.requests()[2].body["preconditions"]["uid"],
        "replacement"
    );
}

#[tokio::test]
async fn observer_snapshots_effects_before_the_client_receives_a_response() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let fake = FakeKube::start().await;
    seed(&fake);
    let observed = Arc::new(AtomicBool::new(false));
    let destination = Arc::clone(&observed);
    fake.observe(move |request| {
        if request.method == "GET" {
            destination.store(true, Ordering::SeqCst);
        }
    });
    api(&fake).get("job").await.unwrap();
    assert!(observed.load(Ordering::SeqCst));
}

#[tokio::test]
async fn scripted_read_failure_is_consumed_once_then_store_serves_success() {
    let fake = FakeKube::start().await;
    seed(&fake);
    let path = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs/job";
    fake.reply(Some("GET"),Some(path),500,json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":500,"reason":"InternalError","message":"one failure"}));
    let api = api(&fake);
    assert_eq!(code(api.get("job").await.unwrap_err()), 500);
    assert_eq!(
        api.get("job").await.unwrap().metadata.uid.as_deref(),
        Some("uid-1")
    );
    assert_eq!(
        api.list(&ListParams::default().labels("app=aiperf"))
            .await
            .unwrap()
            .items
            .len(),
        1
    );
    assert!(
        api.list(&ListParams::default().labels("app=foreign"))
            .await
            .unwrap()
            .items
            .is_empty()
    );
    assert_eq!(fake.requests().len(), 4);
}

#[tokio::test]
async fn creates_are_recorded_and_conflicts_do_not_replace_objects() {
    let fake = FakeKube::start().await;
    let api = api(&fake);
    let desired: DynamicObject = serde_json::from_value(json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob","metadata":{"name":"job"},"spec":{"cancel":false}})).unwrap();
    api.create(&PostParams::default(), &desired).await.unwrap();
    assert_eq!(
        code(
            api.create(&PostParams::default(), &desired)
                .await
                .unwrap_err()
        ),
        409
    );
    assert_eq!(fake.requests()[0].method, "POST");
    assert_eq!(fake.requests()[0].body["spec"]["cancel"], false);
    assert!(
        fake.get(&(
            "aiperf.nvidia.com".into(),
            "v1alpha1".into(),
            "aiperfjobs".into(),
            "bench".into(),
            "job".into()
        ))
        .is_some()
    );
}
