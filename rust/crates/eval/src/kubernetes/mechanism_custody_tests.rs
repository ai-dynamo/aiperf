// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image-independent custody uses the same retained journal as prepared workers.

use super::*;
use crate::model::wire::image::ImagePlatform;
use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
use crate::model::wire::image::RegistryImageIdentity;
use bytes::Bytes;
use http::{Request, Response};
use http_body_util::Full;
use kube::client::Body;
use serde_json::json;
use std::convert::Infallible;
use tower::service_fn;

fn owner() -> (Arc<KubernetesRunCustody>, Arc<Mutex<String>>) {
    let uid = Arc::new(Mutex::new("namespace-uid".to_owned()));
    let observed = uid.clone();
    let client = Client::new(
        service_fn(move |request: Request<Body>| {
            let uid = observed.lock().unwrap().clone();
            async move {
                assert_eq!(request.method(), "GET");
                assert_eq!(request.uri().path(), "/api/v1/namespaces/user-eval");
                Ok::<_, Infallible>(Response::new(Full::new(Bytes::from(
                    serde_json::to_vec(&json!({
                        "apiVersion": "v1", "kind": "Namespace",
                        "metadata": {"name": "user-eval", "uid": uid}
                    }))
                    .unwrap(),
                ))))
            }
        }),
        "user-eval",
    );
    (
        Arc::new(
            KubernetesRunCustody::for_fresh_client(
                client,
                "explicit-context",
                "user-eval".into(),
                "namespace-uid".into(),
            )
            .unwrap(),
        ),
        uid,
    )
}

fn clock() -> Rc<dyn Clock> {
    crate::kubernetes::frozen_clock::FrozenClock::new()
}

#[tokio::test]
async fn fresh_custody_initializes_before_any_image_metadata_exists() {
    let (owner, _) = owner();
    let root = tempfile::tempdir().unwrap();
    assert!(owner.snapshot().await.is_err());
    owner
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock(),
        )
        .await
        .unwrap();
    let first = owner.snapshot().await.unwrap();
    owner
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock(),
        )
        .await
        .unwrap();
    assert_eq!(first, owner.snapshot().await.unwrap());
    assert!(first.resources.is_empty());
    assert!(!root.path().join("plan.json").exists());
}

#[tokio::test]
async fn fresh_custody_checks_pinned_namespace_before_creating_evidence() {
    let (owner, uid) = owner();
    *uid.lock().unwrap() = "replacement-uid".into();
    let root = tempfile::tempdir().unwrap();
    assert!(matches!(
        owner
            .initialize_run(
                &std::fs::File::open(root.path()).unwrap(),
                root.path(),
                &clock()
            )
            .await,
        Err(TaskRuntimeError::Identity)
    ));
    assert!(!root.path().join("task-custody.jsonl").exists());
}

#[tokio::test]
async fn fresh_custody_never_replays_existing_empty_or_committed_evidence() {
    let (original, _) = owner();
    let original_root = tempfile::tempdir().unwrap();
    original
        .initialize_run(
            &std::fs::File::open(original_root.path()).unwrap(),
            original_root.path(),
            &clock(),
        )
        .await
        .unwrap();
    let committed = std::fs::read(original_root.path().join("task-custody.jsonl")).unwrap();
    for bytes in [Vec::new(), committed] {
        let (owner, _) = owner();
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("task-custody.jsonl");
        std::fs::write(&path, &bytes).unwrap();
        for _ in 0..2 {
            assert!(
                owner
                    .initialize_run(
                        &std::fs::File::open(root.path()).unwrap(),
                        root.path(),
                        &clock()
                    )
                    .await
                    .is_err()
            );
            assert!(owner.snapshot().await.is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }
}

#[tokio::test]
async fn retained_custody_rejects_another_root_or_namespace_incarnation() {
    let (owner, uid) = owner();
    let root = tempfile::tempdir().unwrap();
    owner
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock(),
        )
        .await
        .unwrap();
    let other = tempfile::tempdir().unwrap();
    assert!(matches!(
        owner
            .initialize_run(
                &std::fs::File::open(other.path()).unwrap(),
                other.path(),
                &clock()
            )
            .await,
        Err(TaskRuntimeError::Identity)
    ));
    assert!(!other.path().join("task-custody.jsonl").exists());
    *uid.lock().unwrap() = "replacement-uid".into();
    assert!(matches!(
        owner.snapshot().await,
        Err(TaskRuntimeError::Identity)
    ));
    assert!(matches!(
        owner
            .initialize_run(
                &std::fs::File::open(root.path()).unwrap(),
                root.path(),
                &clock()
            )
            .await,
        Err(TaskRuntimeError::Identity)
    ));
}

fn helper() -> HelperImageIdentity {
    HelperImageIdentity {
        image: RegistryImageIdentity {
            schema: REGISTRY_IMAGE_SCHEMA.into(),
            repository: "registry.example/helper".into(),
            manifest_digest: format!("sha256:{}", "b".repeat(64)),
            config_digest: format!("sha256:{}", "c".repeat(64)),
            platform: ImagePlatform {
                os: "linux".into(),
                architecture: "amd64".into(),
                variant: None,
            },
        },
        binary_sha256: "d".repeat(64),
    }
}

#[tokio::test]
async fn prepared_source_and_outer_snapshot_retain_the_same_actual_intent() {
    let (owner, _) = owner();
    let root = tempfile::tempdir().unwrap();
    owner
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock(),
        )
        .await
        .unwrap();
    let helper_identity = helper();
    let source = KubernetesTaskMechanismSource::for_run(
        owner.clone(),
        "explicit-context".into(),
        helper_identity.clone(),
        vec![KubernetesPreparedImage {
            identity: helper_identity.image,
            user: String::new(),
            working_directory: String::new(),
            environment: BTreeMap::new(),
        }],
        None,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&source.custody, &owner));
    TaskMechanismSource::initialize_run(
        &source,
        &std::fs::File::open(root.path()).unwrap(),
        root.path(),
        &clock(),
    )
    .await
    .unwrap();
    custody::with(&source.custody.state, |state| {
        state.intent(Intent {
            execution: crate::model::wire::task::runtime::TrialExecutionContext {
                profile: "model".into(),
                task: "fixture".into(),
                repetition_index: 0,
                trial: 0,
                generation: 0,
            },
            writer_epoch: state.writer_epoch,
            task_id: "fixture".into(),
            run_label: "run".into(),
            role: "agent".into(),
            name: "aiperf-agent-test".into(),
            nonce: "a".repeat(32),
            intent: "a".repeat(64),
            spec_sha256: "b".repeat(64),
            execution_sha256: "c".repeat(64),
        })
    })
    .unwrap();
    drop(source);
    let snapshot = owner.snapshot().await.unwrap();
    assert_eq!(snapshot.resources.len(), 1);
    assert_eq!(snapshot.resources[0].intent_name, "aiperf-agent-test");
    assert!(!snapshot.resources[0].released);
    assert!(snapshot.resources[0].uid.is_none());
    assert!(
        KubernetesTaskMechanismSource::for_run(
            owner,
            "explicit-context".into(),
            helper(),
            Vec::new(),
            None,
        )
        .is_err()
    );
}

#[tokio::test]
async fn missing_retained_journal_never_becomes_empty_release_evidence() {
    let (owner, _) = owner();
    let root = tempfile::tempdir().unwrap();
    owner
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock(),
        )
        .await
        .unwrap();
    std::fs::remove_file(root.path().join("task-custody.jsonl")).unwrap();
    assert!(owner.snapshot().await.is_err());
    assert!(
        owner
            .initialize_run(
                &std::fs::File::open(root.path()).unwrap(),
                root.path(),
                &clock()
            )
            .await
            .is_err()
    );
    assert!(owner.snapshot().await.is_err());
    assert!(!root.path().join("task-custody.jsonl").exists());
}

#[cfg(unix)]
#[tokio::test]
async fn fresh_custody_retains_directory_before_initialization_and_checks_ready_identity() {
    for use_alias in [false, true] {
        let (owner, _) = owner();
        let root = tempfile::tempdir().unwrap();
        let selected = root.path().join("selected");
        std::fs::create_dir(&selected).unwrap();
        let alias = root.path().join("alias");
        std::os::unix::fs::symlink(&selected, &alias).unwrap();
        let label = if use_alias { &alias } else { &selected };
        let directory = std::fs::File::open(label).unwrap();
        let moved = root.path().join("moved");
        std::fs::rename(&selected, &moved).unwrap();
        std::fs::create_dir(&selected).unwrap();
        assert!(owner.snapshot().await.is_err());
        owner
            .initialize_run(&directory, label, &clock())
            .await
            .unwrap();
        let first = owner.snapshot().await.unwrap();
        owner
            .initialize_run(&directory.try_clone().unwrap(), label, &clock())
            .await
            .unwrap();
        assert_eq!(first, owner.snapshot().await.unwrap());
        assert!(first.resources.is_empty());
        assert!(!moved.join("plan.json").exists());
        assert!(moved.join("task-custody.jsonl").is_file());
        let before = std::fs::read(moved.join("task-custody.jsonl")).unwrap();
        let replacement = std::fs::File::open(label).unwrap();
        assert!(matches!(
            owner.initialize_run(&replacement, label, &clock()).await,
            Err(TaskRuntimeError::Identity)
        ));
        assert!(!selected.join("task-custody.jsonl").exists());
        assert_eq!(
            std::fs::read(moved.join("task-custody.jsonl")).unwrap(),
            before
        );
        assert_eq!(
            custody::with(&owner.state, |state| Ok(state.root.clone())).unwrap(),
            *label
        );
    }
}
