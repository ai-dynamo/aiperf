// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared original Pod API state and immutable lifecycle input fixtures.

use super::*;

pub(super) fn image(repository: &str, digest: char) -> RegistryImageIdentity {
    RegistryImageIdentity {
        schema: REGISTRY_IMAGE_SCHEMA.into(),
        repository: repository.into(),
        manifest_digest: format!("sha256:{}", digest.to_string().repeat(64)),
        config_digest: format!("sha256:{}", "c".repeat(64)),
        platform: ImagePlatform {
            os: "linux".into(),
            architecture: "amd64".into(),
            variant: None,
        },
    }
}

pub(super) fn helper() -> HelperImageIdentity {
    HelperImageIdentity {
        image: image("registry.example/helper", 'b'),
        binary_sha256: "d".repeat(64),
    }
}

pub(super) fn status(code: u16) -> Value {
    let reason = match code {
        403 => "Forbidden",
        404 => "NotFound",
        409 => "AlreadyExists",
        422 => "Invalid",
        _ => "InternalError",
    };
    json!({"apiVersion":"v1", "kind":"Status", "status":"Failure", "message":"fixture", "reason":reason, "code": code})
}

pub(super) fn namespace_response() -> Response<Full<Bytes>> {
    Response::builder().status(200).header("content-type", "application/json")
        .body(Full::new(Bytes::from_static(br#"{"apiVersion":"v1","kind":"Namespace","metadata":{"name":"user-eval","uid":"namespace-uid"}}"#))).unwrap()
}

pub(super) fn quota_response(items: Value) -> Response<Full<Bytes>> {
    Response::builder()
        .status(200)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(
            serde_json::to_vec(
                &json!({"apiVersion":"v1","kind":"ResourceQuotaList","metadata":{},"items":items}),
            )
            .unwrap(),
        )))
        .unwrap()
}

pub(super) fn execution() -> crate::model::wire::task::runtime::TrialExecutionContext {
    crate::model::wire::task::runtime::TrialExecutionContext {
        profile: "model".into(),
        task: "fixture".into(),
        repetition_index: 0,
        trial: 0,
        generation: 0,
    }
}

pub(super) fn spec() -> ResolvedEnvironmentSpec {
    ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: image("registry.example/task", 'a').image_reference(),
        workdir: "/workspace".into(),
        environment: BTreeMap::new(),
        secret_environment: BTreeMap::new(),
        network_lease: "unrestricted".into(),
        user: Some("named-user:named-group".into()),
        cpus: Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(1.5).unwrap()),
        memory_bytes: Some(1024 * 1024),
        workspace: None,
    }
}

pub(super) struct TestProvider {
    pub(super) inner: KubernetesTaskMechanism,
    #[allow(
        dead_code,
        reason = "Some suites retain this root only for RAII custody."
    )]
    pub(super) root: tempfile::TempDir,
}
impl std::ops::Deref for TestProvider {
    type Target = KubernetesTaskMechanism;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

pub(super) fn ready_status(
    helper_name: &str,
    helper_image: String,
    container_name: &str,
    image: String,
) -> PodStatus {
    PodStatus {
        phase: Some("Running".into()),
        conditions: Some(vec![PodCondition {
            type_: "PodScheduled".into(),
            status: "True".into(),
            ..Default::default()
        }]),
        init_container_statuses: Some(vec![ContainerStatus {
            name: helper_name.into(),
            image: helper_image.clone(),
            image_id: helper_image.clone(),
            ready: false,
            restart_count: 0,
            state: Some(ContainerState {
                terminated: Some(ContainerStateTerminated {
                    exit_code: 0,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }]),
        container_statuses: Some(vec![ContainerStatus {
            name: container_name.into(),
            image: image.clone(),
            image_id: image.clone(),
            ready: true,
            restart_count: 0,
            container_id: Some("containerd://task-generation".into()),
            state: Some(ContainerState {
                running: Some(ContainerStateRunning::default()),
                ..Default::default()
            }),
            ..Default::default()
        }]),
        ..Default::default()
    }
}

#[derive(Clone, Copy)]
#[allow(
    dead_code,
    reason = "Shared fault variants are exercised by the recovery unit suites."
)]
pub(super) enum RecoveryFault {
    Transport,
    Timeout,
    Hung,
    AmbiguousPatch,
    ConflictPatch,
}

#[derive(Default)]
pub(super) struct ExecPause {
    pub(super) entered: tokio::sync::Notify,
    pub(super) release: tokio::sync::Notify,
}

#[derive(Default)]
pub(super) struct ApiState {
    pub(super) stored: Option<Pod>,
    pub(super) requests: Vec<(String, Value)>,
    pub(super) ambiguous_create: bool,
    pub(super) mutate_admission: bool,
    pub(super) reject_create: bool,
    pub(super) create_rejection: Option<u16>,
    pub(super) create_rejections: VecDeque<u16>,
    pub(super) namespace_fault_after_create: Option<u16>,
    pub(super) quota_full: bool,
    pub(super) recovery_faults: VecDeque<RecoveryFault>,
    pub(super) pod_reads: usize,
    pub(super) namespace_reads: usize,
    pub(super) namespace_faults: VecDeque<u16>,
    pub(super) namespace_reads_before_fault: usize,
    pub(super) namespace_read_delay: Option<std::time::Duration>,
    pub(super) exec_pause: Option<Arc<ExecPause>>,
}

pub(super) fn stateful_client(ambiguous_create: bool) -> (Client, Arc<Mutex<ApiState>>) {
    let state = Arc::new(Mutex::new(ApiState {
        ambiguous_create,
        ..Default::default()
    }));
    let server = state.clone();
    let service = service_fn(move |request: Request<Body>| {
        let server = server.clone();
        async move {
            let method = request.method().to_string();
            if request.uri().path().ends_with("/exec") {
                let pause = { server.lock().unwrap().exec_pause.clone() };
                if let Some(pause) = pause {
                    pause.entered.notify_one();
                    pause.release.notified().await;
                    return Ok::<_, Infallible>(
                        Response::builder()
                            .status(503)
                            .header("content-type", "application/json")
                            .body(Full::new(Bytes::from(
                                serde_json::to_vec(&status(503)).unwrap(),
                            )))
                            .unwrap(),
                    );
                }
            }
            if method == "GET" && request.uri().path() == "/api/v1/namespaces/user-eval" {
                let (fault, delay) = {
                    let mut state = server.lock().unwrap();
                    state.namespace_reads += 1;
                    let fault = if state.namespace_reads_before_fault > 0 {
                        state.namespace_reads_before_fault -= 1;
                        None
                    } else {
                        state.namespace_faults.pop_front()
                    };
                    (fault, state.namespace_read_delay)
                };
                if let Some(delay) = delay {
                    // Service latency shares recovery's paused Tokio timeline.
                    aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(delay)
                        .await;
                }
                let response = match fault {
                    Some(code) => {
                        let mut body = status(code);
                        body["message"] = json!("DO_NOT_LOG_NAMESPACE_BODY");
                        Response::builder()
                            .status(code)
                            .header("content-type", "application/json")
                            .body(Full::new(Bytes::from(serde_json::to_vec(&body).unwrap())))
                            .unwrap()
                    }
                    None => namespace_response(),
                };
                return Ok::<_, Infallible>(response);
            }
            if method == "GET"
                && request.uri().path() == "/api/v1/namespaces/user-eval/resourcequotas"
            {
                let items = if server.lock().unwrap().quota_full {
                    json!([{"metadata":{"name":"capacity","uid":"quota-uid","resourceVersion":"1"},"spec":{"hard":{"pods":"1"}},"status":{"hard":{"pods":"1"},"used":{"pods":"1"}}}])
                } else {
                    json!([])
                };
                return Ok::<_, Infallible>(quota_response(items));
            }
            assert!(
                request
                    .uri()
                    .path()
                    .starts_with("/api/v1/namespaces/user-eval/pods")
            );
            if method == "GET" {
                let fault = {
                    let mut state = server.lock().unwrap();
                    state.pod_reads += 1;
                    if matches!(
                        state.recovery_faults.front(),
                        Some(
                            RecoveryFault::Transport | RecoveryFault::Timeout | RecoveryFault::Hung
                        )
                    ) {
                        state.recovery_faults.pop_front()
                    } else {
                        None
                    }
                };
                match fault {
                    Some(RecoveryFault::Hung) => std::future::pending::<()>().await,
                    Some(RecoveryFault::Timeout) => {
                        // Expire a polling slice while this same response remains live.
                        aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                            std::time::Duration::from_millis(1100),
                        )
                        .await;
                    }
                    Some(RecoveryFault::Transport) => {
                        return Ok(Response::builder()
                            .status(503)
                            .header("content-type", "application/json")
                            .body(Full::new(Bytes::from(
                                serde_json::to_vec(&status(503)).unwrap(),
                            )))
                            .unwrap());
                    }
                    _ => {}
                }
            }
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let body: Value = if bytes.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&bytes).unwrap()
            };
            let mut state = server.lock().unwrap();
            state.requests.push((method.clone(), body.clone()));
            let (code, response) = match method.as_str() {
                "POST" if !state.create_rejections.is_empty() => {
                    let code = state.create_rejections.pop_front().unwrap();
                    (code, status(code))
                }
                "POST" if state.create_rejection.is_some() => {
                    let code = state.create_rejection.unwrap();
                    (code, status(code))
                }
                "POST" if state.reject_create => (403, status(403)),
                "POST" => {
                    let mut pod: Pod = serde_json::from_value(body).unwrap();
                    pod.metadata.uid = Some("exact-uid".into());
                    pod.metadata.resource_version = Some("1".into());
                    if state.mutate_admission {
                        pod.spec.as_mut().unwrap().containers[0]
                            .resources
                            .as_mut()
                            .unwrap()
                            .limits
                            .as_mut()
                            .unwrap()
                            .insert(
                                "memory".into(),
                                k8s_openapi::apimachinery::pkg::api::resource::Quantity(
                                    "2Mi".into(),
                                ),
                            );
                    }
                    state.stored = Some(pod.clone());
                    if let Some(code) = state.namespace_fault_after_create.take() {
                        state.namespace_faults.push_back(code);
                    }
                    if state.ambiguous_create {
                        (500, status(500))
                    } else {
                        (201, serde_json::to_value(pod).unwrap())
                    }
                }
                "GET" => state.stored.as_ref().map_or_else(
                    || (404, status(404)),
                    |pod| (200, serde_json::to_value(pod).unwrap()),
                ),
                "DELETE" => {
                    assert_eq!(
                        body["preconditions"]["uid"],
                        state
                            .stored
                            .as_ref()
                            .unwrap()
                            .metadata
                            .uid
                            .as_ref()
                            .unwrap()
                            .as_str()
                    );
                    state.stored.as_mut().unwrap().metadata.deletion_timestamp =
                        Some(serde_json::from_value(json!("2026-10-18T00:00:00Z")).unwrap());
                    (
                        200,
                        json!({"apiVersion":"v1", "kind":"Status", "status":"Success"}),
                    )
                }
                "PATCH"
                    if matches!(
                        state.recovery_faults.front(),
                        Some(RecoveryFault::ConflictPatch)
                    ) =>
                {
                    state.recovery_faults.pop_front();
                    let pod = state.stored.as_mut().unwrap();
                    assert_eq!(body["metadata"]["resourceVersion"], "1");
                    pod.metadata.resource_version = Some("2".into());
                    (409, status(409))
                }
                "PATCH" => {
                    let pod = state.stored.as_mut().unwrap();
                    assert_eq!(
                        body["metadata"]["uid"],
                        pod.metadata.uid.as_deref().unwrap()
                    );
                    assert_eq!(
                        body["metadata"]["resourceVersion"],
                        pod.metadata.resource_version.as_deref().unwrap()
                    );
                    pod.metadata.finalizers = Some(
                        serde_json::from_value(body["metadata"]["finalizers"].clone()).unwrap(),
                    );
                    let response = serde_json::to_value(&*pod).unwrap();
                    if pod.metadata.finalizers.as_ref().unwrap().is_empty() {
                        state.stored = None;
                    }
                    if matches!(
                        state.recovery_faults.front(),
                        Some(RecoveryFault::AmbiguousPatch)
                    ) {
                        state.recovery_faults.pop_front();
                        (500, status(500))
                    } else {
                        (200, response)
                    }
                }
                _ => panic!("unexpected fixture method"),
            };
            Ok::<_, Infallible>(
                Response::builder()
                    .status(code)
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(
                        serde_json::to_vec(&response).unwrap(),
                    )))
                    .unwrap(),
            )
        }
    });
    (Client::new(service, "not-used"), state)
}

pub(super) fn mark_ready(state: &Arc<Mutex<ApiState>>) {
    let mut state = state.lock().unwrap();
    let pod = state.stored.as_mut().unwrap();
    let spec = pod.spec.as_ref().unwrap();
    // Report the containers actually submitted by this provider: a DinD pod
    // runs the pinned dind image, not the ordinary fixture's task image. Keep
    // the original Pod UID/spec and the production generation checks intact.
    assert_eq!(spec.containers.len(), 1);
    let workload = &spec.containers[0];
    let helper = spec
        .init_containers
        .as_ref()
        .unwrap()
        .iter()
        .find(|container| container.name == HELPER_CONTAINER)
        .expect("created Pod has its pinned helper installer");
    let mut status = ready_status(
        &helper.name,
        helper.image.clone().unwrap(),
        &workload.name,
        workload.image.clone().unwrap(),
    );
    let workload_status = &mut status.container_statuses.as_mut().unwrap()[0];
    workload_status.name = workload.name.clone();
    workload_status.image = workload.image.clone().unwrap();
    workload_status.image_id = workload.image.clone().unwrap();
    workload_status.container_id = Some(format!("containerd://{}-generation", workload.name));

    let helper_status = &mut status.init_container_statuses.as_mut().unwrap()[0];
    helper_status.name = helper.name.clone();
    helper_status.image = helper.image.clone().unwrap();
    helper_status.image_id = helper.image.clone().unwrap();
    pod.status = Some(status);
}

pub(super) fn mark_ready_with_cleanup_identity(state: &Arc<Mutex<ApiState>>) {
    mark_ready(state);
    let mut state = state.lock().unwrap();
    let status = state.stored.as_mut().unwrap().status.as_mut().unwrap();
    for containers in [
        status.container_statuses.as_mut().unwrap(),
        status.init_container_statuses.as_mut().unwrap(),
    ] {
        for container in containers {
            let id = container
                .container_id
                .clone()
                .unwrap_or_else(|| format!("containerd://{}-generation", container.name));
            container.container_id = Some(id.clone());
            if let Some(terminated) = container
                .state
                .as_mut()
                .and_then(|state| state.terminated.as_mut())
            {
                terminated.container_id = Some(id);
                terminated.finished_at =
                    Some(serde_json::from_value(json!("2026-10-19T00:00:00Z")).unwrap());
            }
        }
    }
}

pub(super) async fn complete_observed_pod_cleanup(
    provider: &KubernetesTaskMechanism,
    target: &crate::model::wire::task::runtime::OwnedTaskIdentity,
    state: &Arc<Mutex<ApiState>>,
) {
    assert!(!provider.delete(target).await.unwrap().is_absent);
    {
        let mut state = state.lock().unwrap();
        let pod = state.stored.as_mut().unwrap();
        assert_eq!(
            pod.metadata.uid.as_deref(),
            Some(target.generation.as_str())
        );
        assert!(pod.metadata.deletion_timestamp.is_some());
        let status = pod.status.as_mut().unwrap();
        status.phase = Some("Succeeded".into());
        for containers in [
            status.container_statuses.as_mut().unwrap(),
            status.init_container_statuses.as_mut().unwrap(),
        ] {
            for container in containers {
                let id = container
                    .container_id
                    .clone()
                    .expect("original ready incarnation");
                container.ready = false;
                container.state = Some(ContainerState {
                    terminated: Some(ContainerStateTerminated {
                        container_id: Some(id),
                        exit_code: 0,
                        finished_at: Some(
                            serde_json::from_value(json!("2026-10-19T03:00:00Z")).unwrap(),
                        ),
                        ..Default::default()
                    }),
                    ..Default::default()
                });
            }
        }
    }
    assert!(!provider.delete(target).await.unwrap().is_absent);
    assert!(provider.delete(target).await.unwrap().is_absent);
    assert!(state.lock().unwrap().stored.is_none());
}

pub(super) fn dind_image() -> KubernetesPreparedImage {
    KubernetesPreparedImage::from_fixture_parts_for_probe(
        image("registry.example/dind", 'e'),
        "0:0".into(),
        "/".into(),
        BTreeMap::from([("DOCKER_HOST".into(), "tcp://localhost:2375".into())]),
    )
}

pub(super) fn compose_topology() -> crate::model::wire::task::topology::HarborComposeTopology {
    crate::model::wire::task::topology::HarborComposeTopology {
        project: crate::model::wire::plan::ComposeProjectPlan {
            definition_path: "environment/docker-compose.yaml".into(),
            services: std::collections::BTreeSet::from([
                crate::model::wire::plan::ComposeServiceName::parse("main").unwrap(),
                crate::model::wire::plan::ComposeServiceName::parse("db").unwrap(),
            ]),
            build_timeout: std::time::Duration::from_secs(600),
            startup_timeout: Some(std::time::Duration::from_secs(120)),
        },
        compose_file: Some(b"services:\n  db:\n    image: registry.example/db\n".to_vec()),
        extra_overlays: vec![],
        main_source: crate::model::wire::task::topology::ComposeMainSource::Build,
        storage_mb: Some(64),
        environment_archive_digest:
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"environment archive"),
        writable_mount_targets: vec!["/logs".into()],
        network: crate::model::wire::task::topology::ComposeNetworkPolicy::Public,
    }
}

pub(super) fn topology_request() -> crate::execution::task_runtime::TaskTopologyRequest {
    crate::execution::task_runtime::TaskTopologyRequest {
        topology: compose_topology(),
        environment_archive: b"environment archive".as_slice().into(),
    }
}

pub(super) async fn dind_provider(client: Client) -> TestProvider {
    let inner = KubernetesTaskMechanism::new(
        client,
        "explicit-context".into(),
        "user-eval".into(),
        helper(),
        vec![KubernetesPreparedImage::from_fixture_parts_for_probe(
            image("registry.example/task", 'a'),
            "image-user".into(),
            "/image-workdir".into(),
            BTreeMap::from([("IMAGE_VARIABLE".into(), "inherited".into())]),
        )],
        Some(dind_image()),
    )
    .unwrap();
    let root = tempfile::tempdir().unwrap();
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    inner
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock,
        )
        .await
        .unwrap();
    TestProvider { inner, root }
}

pub(super) fn service_activation() -> crate::model::wire::task::topology::ServiceActivation {
    crate::model::wire::task::topology::ServiceActivation {
        service: "main".into(),
        container_id: "f".repeat(64),
        image: "registry.example/main:latest".into(),
        image_id: format!("sha256:{}", "9".repeat(64)),
        user: "1000".into(),
        environment: vec!["PATH=/usr/bin".into()],
        working_directory: "/app".into(),
        started_at: "2026-10-19T00:00:00Z".into(),
        restart_count: 0,
        // The helper mount overlay as the nested daemon reports it.
        mounts: vec![crate::model::wire::task::topology::ServiceMount {
            source: "/__aiperf_helper".into(),
            destination: "/__aiperf_helper".into(),
            is_writable: false,
        }],
    }
}
