// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic native-client fixtures: no cluster, kubeconfig or kubectl.

use std::{
    collections::{BTreeMap, VecDeque},
    convert::Infallible,
    sync::{Arc, Mutex},
};

use crate::execution::task_runtime::{TaskAdmissionRequest, TaskMechanism};
use crate::model::wire::image::HelperImageIdentity;
use crate::model::wire::image::ImagePlatform;
use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
use crate::model::wire::image::RegistryImageIdentity;
use crate::model::wire::task::runtime::TaskRole;
use crate::model::wire::task::runtime::TaskRuntimeError;
use aiperf_workloads::agent::api::environment::{EnvLabel, ResolvedEnvironmentSpec, SecretValue};
use bytes::Bytes;
use http::{Request, Response};
use http_body_util::{BodyExt, Full};
use k8s_openapi::api::core::v1::{
    ContainerState, ContainerStateRunning, ContainerStateTerminated, ContainerStatus, Pod,
    PodCondition, PodStatus, ResourceRequirements,
};
use kube::{Api, Client, client::Body};
use serde_json::{Value, json};
use tower::service_fn;

#[path = "../../tests/kubernetes/support/lifecycle_fixture.rs"]
mod lifecycle_fixture;
use crate::kubernetes::pod::HELPER_CONTAINER;
use lifecycle_fixture::*;

#[path = "tests_lifecycle.rs"]
mod lifecycle;

use crate::kubernetes::{
    KubernetesPreparedImage, KubernetesTaskError, KubernetesTaskMechanism,
    pod::{self, PodPlan, PodRequest},
};

fn plan() -> PodPlan {
    plan_with_pull_secrets(Vec::new())
}
fn plan_with_pull_secrets(image_pull_secrets: Vec<String>) -> PodPlan {
    PodPlan::new(PodRequest {
        namespace: "user-eval".into(),
        name: "aiperf-agent-test".into(),
        intent: "run:trial:agent".into(),
        nonce: "a".repeat(32),
        image: image("registry.example/task", 'a'),
        helper: helper(),
        image_pull_secrets,
        resources: ResourceRequirements::default(),
        accelerators: Default::default(),
        environment: BTreeMap::new(),
        working_directory: "/workspace".into(),
        profile: pod::PodProfile::Ordinary,
        topology_digest: None,
    })
    .unwrap()
}
#[test]
fn explicit_pull_secrets_are_rendered_and_bound_to_custody() {
    let plan = plan_with_pull_secrets(vec!["nvcr-pull".into()]);
    let expected = plan.pod.spec.as_ref().unwrap();
    let pulls = expected.image_pull_secrets.as_ref().unwrap();
    assert_eq!(pulls.len(), 1);
    assert_eq!(pulls[0].name, "nvcr-pull");
    assert_eq!(expected.automount_service_account_token, Some(false));
    assert!(expected.service_account_name.is_none());
    let mut observed = ready(&plan);
    assert!(plan.matches(&observed));
    let digest = pod::execution_spec_digest(expected, true).unwrap();
    observed
        .spec
        .as_mut()
        .unwrap()
        .image_pull_secrets
        .as_mut()
        .unwrap()[0]
        .name = "foreign-pull".into();
    assert!(!plan.matches(&observed));
    assert_ne!(
        digest,
        pod::execution_spec_digest(observed.spec.as_ref().unwrap(), true).unwrap()
    );
    let mut appended = ready(&plan);
    appended
        .spec
        .as_mut()
        .unwrap()
        .image_pull_secrets
        .as_mut()
        .unwrap()
        .push(k8s_openapi::api::core::v1::LocalObjectReference {
            name: "foreign-pull".into(),
        });
    assert!(!plan.matches(&appended));
    assert_ne!(digest, pod::execution_spec_digest(expected, false).unwrap());
}

#[test]
fn unspecified_pull_secrets_allow_service_account_defaults() {
    let plan = plan();
    let mut observed = ready(&plan);
    observed.spec.as_mut().unwrap().image_pull_secrets =
        Some(vec![k8s_openapi::api::core::v1::LocalObjectReference {
            name: "namespace-default".into(),
        }]);
    assert!(plan.matches(&observed));
    assert_eq!(
        pod::execution_spec_digest(plan.pod.spec.as_ref().unwrap(), false).unwrap(),
        pod::execution_spec_digest(observed.spec.as_ref().unwrap(), false).unwrap()
    );
}

fn ready(plan: &PodPlan) -> Pod {
    let mut pod = plan.pod.clone();
    pod.metadata.uid = Some("pod-uid".into());
    pod.status = Some(ready_status(
        pod::HELPER_CONTAINER,
        plan.helper.image.image_reference(),
        pod::CONTAINER,
        plan.image.image_reference(),
    ));
    pod
}

#[test]
fn pod_preserves_entrypoint_and_filesystem_without_credentials() {
    let plan = plan();
    let spec = plan.pod.spec.as_ref().unwrap();
    let task = &spec.containers[0];
    assert_eq!(task.command, None);
    assert_eq!(task.args.as_ref().unwrap(), &["sleep", "infinity"]);
    assert_eq!(spec.restart_policy.as_deref(), Some("Never"));
    assert_eq!(spec.automount_service_account_token, Some(false));
    assert_eq!(spec.share_process_namespace, Some(false));
    assert_eq!(spec.volumes.as_ref().unwrap().len(), 1);
    assert!(spec.volumes.as_ref().unwrap()[0].host_path.is_none());
    assert!(spec.volumes.as_ref().unwrap()[0].secret.is_none());
    assert_eq!(
        task.volume_mounts.as_ref().unwrap()[0].read_only,
        Some(true)
    );
    assert_eq!(
        task.security_context
            .as_ref()
            .unwrap()
            .allow_privilege_escalation,
        None
    );
    assert_eq!(
        task.security_context
            .as_ref()
            .unwrap()
            .read_only_root_filesystem,
        None
    );
    assert!(task.env.as_ref().is_none_or(Vec::is_empty));
    let installer = &spec.init_containers.as_ref().unwrap()[0];
    assert_eq!(installer.command.as_ref().unwrap(), &["/command-authority"]);
    assert_eq!(
        installer.args.as_ref().unwrap(),
        &[
            "install-helper",
            pod::HELPER_PATH,
            &plan.helper.binary_sha256
        ]
    );
    assert_eq!(
        installer
            .resources
            .as_ref()
            .unwrap()
            .limits
            .as_ref()
            .unwrap()["cpu"]
            .0,
        "100m"
    );
}

#[test]
fn readiness_requires_both_pinned_images_and_exact_container_generation() {
    let plan = plan();
    assert_eq!(pod::generation(&plan.pod, &plan).unwrap(), None);
    let mut pod = ready(&plan);
    assert_eq!(
        pod::generation(&pod, &plan).unwrap().as_deref(),
        Some("containerd://task-generation")
    );
    pod.status
        .as_mut()
        .unwrap()
        .container_statuses
        .as_mut()
        .unwrap()[0]
        .restart_count = 1;
    assert!(pod::generation(&pod, &plan).is_err());
    let mut pod = ready(&plan);
    pod.status
        .as_mut()
        .unwrap()
        .container_statuses
        .as_mut()
        .unwrap()[0]
        .image_id = format!("docker://{}", plan.image.config_digest);
    assert!(pod::generation(&pod, &plan).is_err());
    let mut pod = ready(&plan);
    pod.status
        .as_mut()
        .unwrap()
        .init_container_statuses
        .as_mut()
        .unwrap()[0]
        .image_id = plan.image.image_reference();
    assert!(pod::generation(&pod, &plan).is_err());
}

#[test]
fn ownership_rejects_mutated_nonce_and_injected_sidecar_or_mount() {
    let plan = plan();
    let mut pod = ready(&plan);
    assert!(plan.matches(&pod));
    pod.metadata.annotations.as_mut().unwrap().insert(
        "eval.aiperf.nvidia.com/create-nonce".into(),
        "foreign".into(),
    );
    assert!(!plan.matches(&pod));
    let mut pod = ready(&plan);
    let sidecar = pod.spec.as_ref().unwrap().containers[0].clone();
    pod.spec.as_mut().unwrap().containers.push(sidecar);
    assert!(!plan.matches(&pod));
    let mut pod = ready(&plan);
    pod.spec.as_mut().unwrap().automount_service_account_token = Some(true);
    assert!(!plan.matches(&pod));
}

struct Reply {
    method: &'static str,
    status: u16,
    body: Value,
}
fn reply(method: &'static str, status: u16, body: Value) -> Reply {
    Reply {
        method,
        status,
        body,
    }
}

type Requests = Arc<Mutex<Vec<(String, String, Value)>>>;
fn client(replies: Vec<Reply>) -> (Client, Requests, Arc<Mutex<VecDeque<Reply>>>) {
    let replies = Arc::new(Mutex::new(VecDeque::from(replies)));
    let requests: Requests = Arc::default();
    let captured = requests.clone();
    let responses = replies.clone();
    let service = service_fn(move |request: Request<Body>| {
        let captured = captured.clone();
        let responses = responses.clone();
        async move {
            let method = request.method().to_string();
            let path = request.uri().to_string();
            if method == "GET" && path == "/api/v1/namespaces/user-eval" {
                return Ok::<_, Infallible>(namespace_response());
            }
            if method == "GET"
                && request.uri().path() == "/api/v1/namespaces/user-eval/resourcequotas"
            {
                return Ok::<_, Infallible>(quota_response(json!([])));
            }
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let body = if bytes.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&bytes).unwrap()
            };
            captured
                .lock()
                .unwrap()
                .push((method.clone(), path.clone(), body));
            assert!(path.starts_with("/api/v1/namespaces/user-eval/pods"));
            let response = responses
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected request");
            assert_eq!(method, response.method);
            Ok::<_, Infallible>(
                Response::builder()
                    .status(response.status)
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(
                        serde_json::to_vec(&response.body).unwrap(),
                    )))
                    .unwrap(),
            )
        }
    });
    (Client::new(service, "ignored-default"), requests, replies)
}

#[tokio::test]
async fn native_create_conflict_adopts_only_exact_intent_and_uid() {
    let plan = plan();
    let owned = ready(&plan);
    let (client, requests, remaining) = client(vec![
        reply("POST", 409, status(409)),
        reply("GET", 200, serde_json::to_value(&owned).unwrap()),
    ]);
    let api = Api::namespaced(client, "user-eval");
    let pod::CreatedPod::Existing(observed) = pod::create(&api, &plan).await.unwrap() else {
        panic!("conflict must reconcile an existing Pod");
    };
    assert_eq!(observed.metadata.uid, Some("pod-uid".into()));
    assert!(remaining.lock().unwrap().is_empty());
    assert_eq!(requests.lock().unwrap().len(), 2);
    let mut foreign = owned;
    foreign.metadata.annotations = None;
    let (client, _, _) = self::client(vec![
        reply("POST", 409, status(409)),
        reply("GET", 200, serde_json::to_value(foreign).unwrap()),
    ]);
    assert!(matches!(
        pod::create(&Api::namespaced(client, "user-eval"), &plan).await,
        Err(KubernetesTaskError::Ownership)
    ));
}

#[tokio::test]
async fn delete_always_sends_uid_precondition_not_a_name_only_delete() {
    let (client, requests, _) = client(vec![reply(
        "DELETE",
        200,
        json!({"apiVersion":"v1","kind":"Status","status":"Success"}),
    )]);
    pod::delete(
        &Api::namespaced(client, "user-eval"),
        "aiperf-agent-test",
        "pod-uid",
    )
    .await
    .unwrap();
    let requests = requests.lock().unwrap();
    assert_eq!(requests[0].2["preconditions"]["uid"], "pod-uid");
    assert!(requests[0].2.get("gracePeriodSeconds").is_none());
}

fn uninitialized_provider(client: Client) -> KubernetesTaskMechanism {
    KubernetesTaskMechanism::new(
        client,
        "explicit-context".into(),
        "user-eval".into(),
        helper(),
        vec![KubernetesPreparedImage {
            identity: image("registry.example/task", 'a'),
            user: "image-user".into(),
            working_directory: "/image-workdir".into(),
            environment: BTreeMap::from([("IMAGE_VARIABLE".into(), "inherited".into())]),
        }],
        None,
    )
    .unwrap()
}

async fn provider(client: Client) -> TestProvider {
    let inner = uninitialized_provider(client);
    let root = tempfile::tempdir().unwrap();
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
        crate::kubernetes::frozen_clock::FrozenClock::new();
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

#[tokio::test]
async fn admission_has_no_effects_and_never_silently_weakens_network_or_resources() {
    let (client, requests, _) = client(vec![]);
    let TestProvider { inner, root: _root } = provider(client).await;
    let provider = std::rc::Rc::new(inner);
    let factory = crate::execution::task_runtime::EvalTaskFactory::new(provider.clone());
    let label = EnvLabel::new("run").unwrap();
    let mut spec = spec();
    for unsupported in [
        "none",
        "bridge",
        "aiperf-eval-public",
        "container:sidecar-id",
    ] {
        spec.network_lease = unsupported.into();
        assert!(
            matches!(
                provider.admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "task-1",
                    execution: Some(&execution()),
                    role: TaskRole::Agent
                }),
                Err(TaskRuntimeError::Admission)
            ),
            "unsupported network policy {unsupported}"
        );
    }
    spec.network_lease = "unrestricted".into();
    for value in [0.0001, u64::MAX as f64] {
        spec.cpus = Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(value).unwrap());
        assert!(
            matches!(
                provider.admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "unrepresentable-cpu",
                    execution: Some(&execution()),
                    role: TaskRole::Agent,
                }),
                Err(TaskRuntimeError::Admission)
            ),
            "Kubernetes CPU precision/range must not be silently rounded or dropped"
        );
    }
    spec.cpus = Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(1.5).unwrap());
    let open = factory
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "task-1",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    assert_eq!(open.inputs.user.as_deref(), Some("named-user:named-group"));
    assert_eq!(open.inputs.cwd.as_deref(), Some("/workspace"));
    assert_eq!(open.inputs.environment, spec.environment);
    assert!(open.identity.generation.is_empty());
    assert_eq!(
        open.identity.site,
        "explicit-context/user-eval@namespace-uid"
    );
    assert!(
        provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "task-1",
                execution: Some(&execution()),
                role: TaskRole::Agent
            })
            .is_err()
    );
    assert!(requests.lock().unwrap().is_empty());
}

/// The intent digest binds the run label, task id and role, but the Pod
/// name's uniqueness is the admission's independent OS-random nonce: two
/// controllers admitting the identical task never share a Pod name, so
/// neither can adopt or delete the other's Pod.
#[tokio::test]
async fn identical_admissions_mint_independent_pod_names() {
    let label = EnvLabel::new("run").unwrap();
    let mut spec = spec();
    spec.network_lease = "unrestricted".into();
    spec.cpus = Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(1.5).unwrap());
    let mut names = std::collections::BTreeSet::new();
    for _ in 0..2 {
        let (client, requests, _) = client(vec![]);
        let TestProvider { inner, root: _root } = provider(client).await;
        let open = inner
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "task-1",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        let digest = open
            .identity
            .resource
            .strip_prefix("aiperf-agent-")
            .unwrap();
        assert!(
            digest.len() == 32 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "{:?}",
            open.identity.resource
        );
        assert!(requests.lock().unwrap().is_empty());
        names.insert(open.identity.resource);
    }
    assert_eq!(names.len(), 2);
}

/// Provider credentials are admitted and travel only inside the Agent
/// framed-stdin overlay: the rendered Pod — the exact bytes sent to the API
/// server — never carries the credential or its variable name in env, argv,
/// annotations or labels; the public window overlay stays clean and the
/// retained-output redaction set covers the value.
#[tokio::test]
async fn secret_environment_is_admitted_but_never_rendered_into_api_surfaces() {
    const SECRET_NAME: &str = "AIPERF_GATEWAY_TOKEN";
    const SECRET_VALUE: &str = "canary-gateway-token";
    let (client, requests, _) = client(vec![
        reply("POST", 422, status(422)),
        reply("GET", 404, status(404)),
    ]);
    let TestProvider { inner, root: _root } = provider(client).await;
    let provider = std::rc::Rc::new(inner);
    let factory = crate::execution::task_runtime::EvalTaskFactory::new(provider.clone());
    let label = EnvLabel::new("run").unwrap();
    let mut spec = spec();
    spec.secret_environment
        .insert(SECRET_NAME.into(), SecretValue::new(SECRET_VALUE));
    let open = factory
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "secret-task",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .expect("the credential rides the Agent framed-stdin overlay");
    assert_eq!(
        open.inputs.agent_secret_environment[SECRET_NAME].exposed(),
        SECRET_VALUE
    );
    assert!(
        open.inputs
            .control_redactions
            .iter()
            .any(|value| value.exposed() == SECRET_VALUE),
        "retained-output redaction must cover the admitted credential"
    );
    assert!(
        !open.inputs.environment.contains_key(SECRET_NAME),
        "the public window overlay never merges provider credentials"
    );
    assert!(provider.create(&open).await.is_err());
    let requests = requests.lock().unwrap();
    assert!(!requests.is_empty(), "create must render the Pod");
    for (method, path, body) in requests.iter() {
        let rendered = serde_json::to_string(body).unwrap();
        assert!(
            !rendered.contains(SECRET_VALUE),
            "{method} {path} must never carry the credential"
        );
        assert!(
            !rendered.contains(SECRET_NAME),
            "{method} {path} must never carry the credential variable name"
        );
    }
}

/// The DinD profile admits provider credentials under the same rule: the Pod
/// and the compose startup plan stage only the public startup environment, so
/// the credential appears in no rendered container spec, staged compose
/// document, or startup-step argv/environment.
#[tokio::test]
async fn dind_secret_environment_never_reaches_the_pod_or_startup_plan() {
    use crate::model::wire::task::topology::TaskStartupStep;
    const SECRET_NAME: &str = "AIPERF_GATEWAY_TOKEN";
    const SECRET_VALUE: &str = "canary-gateway-token";
    let (client, requests, _) = client(vec![
        reply("POST", 422, status(422)),
        reply("GET", 404, status(404)),
    ]);
    let TestProvider { inner, root: _root } = dind_provider(client).await;
    let provider = std::rc::Rc::new(inner);
    let factory = crate::execution::task_runtime::EvalTaskFactory::new(provider.clone());
    let label = EnvLabel::new("run").unwrap();
    let mut spec = spec();
    spec.secret_environment
        .insert(SECRET_NAME.into(), SecretValue::new(SECRET_VALUE));
    let topology = topology_request();
    let open = factory
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "dind-secret-task",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .expect("the DinD profile admits the framed-stdin credential overlay");
    let plan = provider
        .startup_plan(&open)
        .unwrap()
        .expect("the DinD profile stages a startup plan");
    for step in &plan.steps {
        match step {
            TaskStartupStep::Run {
                argv, environment, ..
            }
            | TaskStartupStep::Poll {
                argv, environment, ..
            } => {
                assert!(
                    !environment.contains_key(SECRET_NAME)
                        && !environment
                            .values()
                            .any(|value| value.contains(SECRET_VALUE)),
                    "startup step environments stage only the public startup environment"
                );
                assert!(
                    !argv.iter().any(|argument| argument.contains(SECRET_NAME)
                        || argument.contains(SECRET_VALUE)),
                    "startup step argv never carries the credential"
                );
            }
            TaskStartupStep::InstallFile {
                destination, bytes, ..
            } => {
                assert!(
                    !destination.contains(SECRET_NAME)
                        && !bytes
                            .windows(SECRET_NAME.len())
                            .any(|window| window == SECRET_NAME.as_bytes())
                        && !bytes
                            .windows(SECRET_VALUE.len())
                            .any(|window| window == SECRET_VALUE.as_bytes()),
                    "staged compose documents never carry the credential"
                );
            }
            TaskStartupStep::InstallEnvironment { destination } => {
                assert!(!destination.contains(SECRET_NAME));
            }
            TaskStartupStep::BeginReadiness { .. } | TaskStartupStep::ObserveService { .. } => {}
        }
    }
    assert!(provider.create(&open).await.is_err());
    let requests = requests.lock().unwrap();
    assert!(!requests.is_empty(), "create must render the Pod");
    for (method, path, body) in requests.iter() {
        let rendered = serde_json::to_string(body).unwrap();
        assert!(
            !rendered.contains(SECRET_VALUE),
            "{method} {path} must never carry the credential"
        );
        assert!(
            !rendered.contains(SECRET_NAME),
            "{method} {path} must never carry the credential variable name"
        );
    }
}

/// The helper exec argv is profile-owned and fixed: it carries only the
/// helper path and the framed mode (or the pinned DinD container id), never an
/// environment entry or a credential. This is the fourth surface, beside the
/// Pod body, the startup plan and the Compose bytes, that the credential
/// canaries must cover. The test exercises production's own builder
/// (`mechanism::helper_exec_argv`), whose signature admits no credential.
#[test]
fn helper_exec_argv_carries_no_environment_or_credential() {
    use crate::model::wire::task::runtime::HelperMode;
    const SECRET_NAME: &str = "AIPERF_GATEWAY_TOKEN";
    const SECRET_VALUE: &str = "canary-gateway-token";
    let ordinary = crate::kubernetes::mechanism::helper_exec_argv(HelperMode::CommandV2, None);
    assert_eq!(
        ordinary,
        vec![
            pod::HELPER_PATH.to_owned(),
            HelperMode::CommandV2.argv().to_owned()
        ],
        "the ordinary helper argv is exactly the fixed path and framed mode"
    );
    let dind = crate::kubernetes::mechanism::helper_exec_argv(
        HelperMode::CommandV2,
        Some(&"a".repeat(64)),
    );
    for argv in [ordinary, dind] {
        assert!(
            !argv
                .iter()
                .any(|argument| argument.contains(SECRET_NAME) || argument.contains(SECRET_VALUE)),
            "helper exec argv carries no credential: {argv:?}"
        );
    }
}

#[tokio::test]
async fn authored_accelerators_reach_actual_pod_requests_and_placement() {
    use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
    for (authored, resource, count, selector, accelerator) in [
        (
            "gpus = 2\ngpu_types = [' H100 ', 'T4']",
            "nvidia.com/gpu",
            "2",
            "cloud.google.com/gke-accelerator",
            "nvidia-h100-80gb",
        ),
        (
            "tpu = { type = 'trillium', topology = '2x2x1' }",
            "google.com/tpu",
            "4",
            "cloud.google.com/gke-tpu-accelerator",
            "tpu-v6e-slice",
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("environment")).unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(
            root.path().join("task.toml"),
            format!("[environment]\n{authored}\n"),
        )
        .unwrap();
        std::fs::write(root.path().join("instruction.md"), "accelerator fixture").unwrap();
        std::fs::write(root.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let source = HarborSource::local(root.path().to_string_lossy().into_owned()).unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&source)
            .unwrap();
        let mut spec = spec();
        spec.accelerators = imported
            .package
            .execution_plan()
            .environment()
            .accelerators
            .clone();
        let (client, requests, _) = client(vec![
            reply("POST", 422, status(422)),
            reply("GET", 404, status(404)),
        ]);
        let provider = provider(client).await;
        let label = EnvLabel::new("run").unwrap();
        let open = provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "accelerator",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        assert!(
            requests.lock().unwrap().is_empty(),
            "admission must stay effect-free"
        );
        assert!(provider.create(&open).await.is_err());
        let requests = requests.lock().unwrap();
        let pod = &requests[0].2;
        assert_eq!(
            pod["spec"]["containers"][0]["resources"]["requests"][resource],
            count
        );
        assert_eq!(
            pod["spec"]["containers"][0]["resources"]["limits"][resource],
            count
        );
        assert_eq!(pod["spec"]["nodeSelector"][selector], accelerator);
        assert!(
            pod["spec"]["tolerations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["key"] == resource
                    && t["operator"] == "Exists"
                    && t["effect"] == "NoSchedule")
        );
        if resource == "google.com/tpu" {
            assert_eq!(
                pod["spec"]["nodeSelector"]["cloud.google.com/gke-tpu-topology"],
                "2x2x1"
            );
        }
    }
}

#[test]
fn authored_storage_mib_quantity_arithmetic_preserves_the_full_signed_range() {
    for mb in [i64::MIN, -1, 0, 1, 64, i64::MAX] {
        let quantity = format!("{mb}Mi");
        // Capacity observations use checked i128 fixed-point arithmetic, not
        // a narrowed u64 byte conversion. Full authored MiB fits exactly.
        let expected = i128::from(mb) * (1_i128 << 20) * 1_000_000_000;
        assert_eq!(
            aiperf_core::kubernetes_contracts::quantity::nanounits(&quantity),
            Some(expected)
        );
        if mb > 0 {
            let byte_capacity = i128::from(u64::MAX) * 1_000_000_000;
            assert_eq!(expected > byte_capacity, mb == i64::MAX);
        }
    }
}

#[test]
fn gke_accelerator_profiles_match_harbor_support_boundaries() {
    use aiperf_core::model::agent::accelerator::{AcceleratorRequest, TpuRequest};
    let render = |accelerators, profile| {
        PodPlan::new(PodRequest {
            namespace: "user-eval".into(),
            name: "accelerator-test".into(),
            intent: "accelerator".into(),
            nonce: "a".repeat(32),
            image: image("registry.example/task", 'a'),
            helper: helper(),
            image_pull_secrets: Vec::new(),
            resources: ResourceRequirements::default(),
            accelerators,
            environment: BTreeMap::new(),
            working_directory: "/workspace".into(),
            profile,
            topology_digest: None,
        })
    };
    let gpu = AcceleratorRequest {
        gpus: Some(1),
        gpu_types: Some(vec!["nvidia-tesla-t4".into()]),
        tpu: None,
    };
    assert!(render(gpu.clone(), pod::PodProfile::Ordinary).is_ok());
    assert!(
        render(
            gpu.clone(),
            pod::PodProfile::HarborDind { storage_mb: None }
        )
        .is_err()
    );
    let tpu = AcceleratorRequest {
        tpu: Some(TpuRequest {
            accelerator_type: "tpu7x".into(),
            topology: "2x4".into(),
        }),
        ..Default::default()
    };
    assert!(render(tpu.clone(), pod::PodProfile::Ordinary).is_ok());
    assert!(
        render(
            tpu.clone(),
            pod::PodProfile::HarborDind { storage_mb: None }
        )
        .is_err()
    );
    assert!(
        render(
            AcceleratorRequest {
                tpu: tpu.tpu,
                ..gpu
            },
            pod::PodProfile::Ordinary
        )
        .is_err()
    );
    assert!(
        render(
            AcceleratorRequest {
                gpus: Some(1),
                gpu_types: Some(vec!["unknown".into()]),
                ..Default::default()
            },
            pod::PodProfile::Ordinary
        )
        .is_err()
    );
    for count in [None, Some(0), Some(-1)] {
        let plan = render(
            AcceleratorRequest {
                gpus: count,
                gpu_types: Some(vec!["unknown".into()]),
                ..Default::default()
            },
            pod::PodProfile::Ordinary,
        )
        .unwrap();
        let spec = plan.pod.spec.unwrap();
        assert!(
            !spec
                .node_selector
                .unwrap()
                .contains_key("cloud.google.com/gke-accelerator")
        );
        assert!(spec.tolerations.is_none());
    }
}

#[test]
fn pure_accelerator_preflight_and_pod_lowering_share_python_strip_policy() {
    use aiperf_core::model::agent::accelerator::{AcceleratorRequest, TpuRequest};
    let render = |accelerators| {
        PodPlan::new(PodRequest {
            namespace: "user-eval".into(),
            name: "strip-test".into(),
            intent: "strip".into(),
            nonce: "a".repeat(32),
            image: image("registry.example/task", 'a'),
            helper: helper(),
            image_pull_secrets: Vec::new(),
            resources: ResourceRequirements::default(),
            accelerators,
            environment: BTreeMap::new(),
            working_directory: "/workspace".into(),
            profile: pod::PodProfile::Ordinary,
            topology_digest: None,
        })
    };
    for separator in ['\u{1c}', '\u{1d}', '\u{1e}', '\u{1f}'] {
        for alias in ["A100", "nvidia-tesla-a100"] {
            let request = AcceleratorRequest {
                gpus: Some(1),
                gpu_types: Some(vec![format!("{separator}{alias}{separator}")]),
                tpu: None,
            };
            crate::kubernetes::validate_accelerators(&request, false).unwrap();
            assert!(crate::kubernetes::validate_accelerators(&request, true).is_err());
            let pod = render(request).unwrap().pod;
            assert_eq!(
                pod.spec.unwrap().node_selector.unwrap()["cloud.google.com/gke-accelerator"],
                "nvidia-tesla-a100"
            );
        }
        let request = AcceleratorRequest {
            tpu: Some(TpuRequest {
                accelerator_type: format!("{separator}v6e{separator}"),
                topology: format!("{separator}2x2{separator}"),
            }),
            ..Default::default()
        };
        crate::kubernetes::validate_accelerators(&request, false).unwrap();
        let pod = render(request).unwrap().pod;
        let spec = pod.spec.unwrap();
        assert_eq!(
            spec.node_selector.as_ref().unwrap()["cloud.google.com/gke-tpu-topology"],
            "2x2"
        );
        assert_eq!(
            spec.node_selector.as_ref().unwrap()["cloud.google.com/gke-tpu-accelerator"],
            "tpu-v6e-slice"
        );
        assert_eq!(
            spec.containers[0]
                .resources
                .as_ref()
                .unwrap()
                .requests
                .as_ref()
                .unwrap()["google.com/tpu"]
                .0,
            "4"
        );
    }
    let request = AcceleratorRequest {
        gpus: Some(1),
        gpu_types: Some(vec!["private-invalid-type".into()]),
        ..Default::default()
    };
    let error = crate::kubernetes::validate_accelerators(&request, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("supported types: a100, a100-40gb, a100-80gb"));
    assert!(!error.contains("private-invalid-type"));
    assert!(
        crate::kubernetes::validate_accelerators(
            &AcceleratorRequest {
                gpus: Some(1),
                gpu_types: Some(vec!["A100".into(), "ignored-invalid-second".into()]),
                ..Default::default()
            },
            false
        )
        .is_ok()
    );
    assert!(
        crate::kubernetes::validate_accelerators(
            &AcceleratorRequest {
                tpu: Some(TpuRequest {
                    accelerator_type: "v6e".into(),
                    topology: "2\u{1c}x2".into()
                }),
                ..Default::default()
            },
            false
        )
        .is_err()
    );
}

#[tokio::test]
async fn forbidden_and_invalid_are_permanent_not_guessed_quota() {
    for code in [403, 422] {
        let (client, requests, _) = client(vec![
            reply("POST", code, status(code)),
            reply("GET", 404, status(404)),
        ]);
        let provider = provider(client).await;
        let spec = spec();
        let label = EnvLabel::new("run").unwrap();
        let open = provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "rejected",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        assert_eq!(
            provider.create(&open).await.unwrap_err(),
            TaskRuntimeError::PermanentCreateRejection
        );
        assert_eq!(
            provider.create(&open).await.unwrap_err(),
            TaskRuntimeError::Uncertain
        );
        assert!(provider.delete(&open.identity).await.unwrap().is_absent);
        assert_eq!(requests.lock().unwrap().len(), 2);
    }
}

#[tokio::test]
async fn ambiguous_create_absence_never_releases_create_fence() {
    let (client, requests, _) = client(vec![
        reply("POST", 500, status(500)),
        reply("GET", 404, status(404)),
    ]);
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "unknown",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    assert_eq!(
        provider.create(&open).await.unwrap_err(),
        TaskRuntimeError::Transport
    );
    assert_eq!(
        provider.create(&open).await.unwrap_err(),
        TaskRuntimeError::Uncertain
    );
    assert_eq!(
        provider.delete(&open.identity).await,
        Err(TaskRuntimeError::Uncertain)
    );
    assert_eq!(requests.lock().unwrap().len(), 2);
}

#[test]
fn mixed_image_corpus_keeps_platform_validation_for_selected_task_profile() {
    let prepared = KubernetesPreparedImage {
        identity: image("registry.example/task", 'a'),
        user: "0:0".into(),
        working_directory: "/workspace".into(),
        environment: BTreeMap::new(),
    };
    let mut incompatible = prepared.clone();
    incompatible.identity.repository = "registry.example/later-task".into();
    incompatible.identity.platform.architecture = "arm64".into();
    let source = crate::kubernetes::KubernetesTaskMechanismSource::from_config(
        kube::Config::new("http://127.0.0.1:1".parse().unwrap()),
        "explicit-context".into(),
        "user-eval".into(),
        helper(),
        vec![prepared, incompatible],
        None,
    );
    assert!(
        source.is_ok(),
        "verified metadata for an inner service need not share the outer helper platform"
    );
}

#[test]
fn config_source_is_prepared_without_a_client_runtime() {
    use crate::execution::task_runtime::TaskMechanismSource;
    use aiperf_core::clock::Clock;
    use std::rc::Rc;
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let source = crate::kubernetes::KubernetesTaskMechanismSource::from_config(
        kube::Config::new("http://127.0.0.1:1".parse().unwrap()),
        "explicit-context".into(),
        "user-eval".into(),
        helper(),
        vec![KubernetesPreparedImage {
            identity: image("registry.example/task", 'a'),
            user: "0:0".into(),
            working_directory: "/workspace".into(),
            environment: BTreeMap::new(),
        }],
        None,
    )
    .unwrap();
    fn assert_thread_safe<T: Send + Sync>(_: &T) {}
    assert_thread_safe(&source);
    let clock: Rc<dyn Clock> = crate::kubernetes::frozen_clock::FrozenClock::new();
    assert!(matches!(
        source.build("worker", &clock),
        Err(TaskRuntimeError::Admission)
    ));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        assert!(matches!(
            source.build("worker", &clock),
            Err(TaskRuntimeError::Admission)
        ));
    });
}

#[test]
fn client_factory_is_deferred_until_the_owning_runtime() {
    use crate::execution::task_runtime::TaskMechanismSource;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = std::sync::Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let source = crate::kubernetes::KubernetesTaskMechanismSource::from_client_factory(
        "http://127.0.0.1:1/".into(),
        move || {
            assert!(tokio::runtime::Handle::try_current().is_ok());
            observed.fetch_add(1, Ordering::SeqCst);
            Err(TaskRuntimeError::Admission)
        },
        "explicit-context".into(),
        "user-eval".into(),
        helper(),
        vec![KubernetesPreparedImage {
            identity: image("registry.example/task", 'a'),
            user: "0:0".into(),
            working_directory: "/workspace".into(),
            environment: BTreeMap::new(),
        }],
        None,
    )
    .unwrap();
    fn assert_thread_safe<T: Send + Sync>(_: &T) {}
    assert_thread_safe(&source);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let root = tempfile::tempdir().unwrap();
    let directory = std::fs::File::open(root.path()).unwrap();
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
        crate::kubernetes::frozen_clock::FrozenClock::new();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            assert!(matches!(
                source.initialize_run(&directory, root.path(), &clock).await,
                Err(TaskRuntimeError::Admission)
            ));
        });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

/// A source that does not disclose facts gets the trait's default typed
/// refusal; facts are never inferred for an unknown source.
#[derive(Debug)]
struct SourceWithoutFacts;
impl crate::execution::task_runtime::TaskMechanismSource for SourceWithoutFacts {
    fn build(
        &self,
        _worker_id: &str,
        _clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<std::rc::Rc<dyn TaskMechanism>, TaskRuntimeError> {
        Err(TaskRuntimeError::Unsupported)
    }
}

#[tokio::test]
async fn agent_protocol_capability_stays_unqualified_pending_live_provider_proof() {
    use crate::execution::task_runtime::TaskMechanismSource;
    use crate::model::wire::task::runtime::{
        TaskBackendClass, TaskMechanismBackend, TaskMechanismFacts,
    };
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    // The shared trait default refuses facts for a source that does not
    // disclose them; no caller-side fallback may invent capabilities.
    assert!(matches!(
        SourceWithoutFacts.ordinary_runtime_facts(),
        Err(TaskRuntimeError::Unsupported)
    ));
    // This provider's disclosed facts pin the Kubernetes container backend and
    // keep the interactive Agent protocol explicitly unqualified.
    let source = crate::kubernetes::KubernetesTaskMechanismSource::from_config(
        kube::Config::new("http://127.0.0.1:1".parse().unwrap()),
        "explicit-context".into(),
        "user-eval".into(),
        helper(),
        vec![KubernetesPreparedImage {
            identity: image("registry.example/task", 'a'),
            user: "0:0".into(),
            working_directory: "/workspace".into(),
            environment: BTreeMap::new(),
        }],
        None,
    )
    .unwrap();
    let facts: TaskMechanismFacts = source.ordinary_runtime_facts().unwrap();
    assert!(matches!(
        facts.backend,
        TaskMechanismBackend::Container(TaskBackendClass::Kubernetes)
    ));
    assert!(!facts.supports_agent_protocol);
    assert_eq!(
        facts.helper_protocol_version,
        crate::model::wire::task::protocol::VERSION
    );
    assert!(facts.startup.is_some());
    // The built mechanism carries no supports_agent_protocol override: the
    // shared trait default (false) applies until a real provider qualification
    // gate passes. Mock-transport fixtures prove transport mechanics only.
    let (client, _, _) = client(vec![]);
    let provider = provider(client).await;
    assert!(!provider.supports_agent_protocol());
}

// Tungstenite fixes the header callback's error type to an HTTP response.
#[allow(clippy::result_large_err)]
async fn exec_fixture(has_status: bool) -> (Api<Pod>, tokio::task::JoinHandle<()>) {
    use futures::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::{
        Message,
        handshake::server::{Request, Response},
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_hdr_async(
            socket,
            |request: &Request, mut response: Response| {
                let uri = request.uri().to_string();
                assert!(uri.contains("container=task"));
                assert!(uri.contains("stdin=true"));
                assert!(uri.contains("stderr=true"));
                assert!(!uri.contains("tty=true"));
                assert!(uri.contains("framed-v2"));
                assert!(!uri.contains("/bin/sh"));
                response.headers_mut().insert(
                    "sec-websocket-protocol",
                    "v4.channel.k8s.io".parse().unwrap(),
                );
                Ok(response)
            },
        )
        .await
        .unwrap();
        let request = socket.next().await.unwrap().unwrap();
        assert!(
            matches!(request, Message::Binary(ref bytes) if bytes[0] == 0 && bytes[1..] == [3,0,0,0,0])
        );
        // Exceed kube's 1 KiB pipes so both streams must be drained while the
        // terminal status future is pending. Binary NUL/high bytes stay intact.
        for channel in [1_u8, 2] {
            let mut payload = vec![channel];
            payload.extend((0..131072).map(|index| (index % 256) as u8));
            socket.send(Message::Binary(payload.into())).await.unwrap();
        }
        if has_status {
            let mut payload = vec![3];
            payload.extend_from_slice(br#"{"status":"Success"}"#);
            socket.send(Message::Binary(payload.into())).await.unwrap();
        } else {
            socket.close(None).await.unwrap();
        }
    });
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let config = kube::Config::new(format!("http://{address}").parse().unwrap());
    let client = Client::try_from(config).unwrap();
    (Api::namespaced(client, "user-eval"), server)
}

#[tokio::test]
async fn exec_drains_binary_streams_and_retains_stdin_through_status() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (api, server) = exec_fixture(true).await;
    let mut stream = crate::kubernetes::transport::open(
        &api,
        "task",
        pod::CONTAINER,
        vec![pod::HELPER_PATH.into(), "framed-v2".into()],
    )
    .await
    .unwrap();
    stream.input.write_all(&[3, 0, 0, 0, 0]).await.unwrap();
    stream.input.shutdown().await.unwrap();
    drop(stream.input);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let (out, err, completion) = tokio::join!(
        stream.output.read_to_end(&mut stdout),
        stream.stderr.read_to_end(&mut stderr),
        stream.completion
    );
    out.unwrap();
    err.unwrap();
    assert!(completion.unwrap().is_success);
    let expected: Vec<u8> = (0..131072).map(|index| (index % 256) as u8).collect();
    assert_eq!(stdout, expected);
    assert_eq!(stderr, expected);
    server.await.unwrap();
}

#[tokio::test]
async fn exec_eof_without_status_never_becomes_success() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (api, server) = exec_fixture(false).await;
    let mut stream = crate::kubernetes::transport::open(
        &api,
        "task",
        pod::CONTAINER,
        vec![pod::HELPER_PATH.into(), "framed-v2".into()],
    )
    .await
    .unwrap();
    stream.input.write_all(&[3, 0, 0, 0, 0]).await.unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let (_, _, completion) = tokio::join!(
        stream.output.read_to_end(&mut stdout),
        stream.stderr.read_to_end(&mut stderr),
        stream.completion
    );
    assert_eq!(completion, Err(TaskRuntimeError::Transport));
    server.await.unwrap();
}

#[test]
fn protected_namespaces_and_local_image_ids_are_refused() {
    for name in ["", "default", "kube-system", "Upper", "user/name"] {
        assert!(pod::validate_namespace(name).is_err());
    }
    assert!(pod::validate_namespace("user-eval").is_ok());
    let image = image("registry.example/task", 'a');
    assert!(!pod::image_matches(&image.config_digest, &image));
    assert!(!pod::image_matches(
        &format!("docker://{}", image.config_digest),
        &image
    ));
    assert!(pod::image_matches(
        &format!("docker-pullable://{}", image.image_reference()),
        &image
    ));
}

#[tokio::test]
async fn path_protections_cover_only_the_readonly_helper_mount() {
    let (client, _, _) = client(vec![]);
    let provider = provider(client).await;
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec(),
            label: &label,
            task_id: "protections",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let protections = provider.path_protections(&open.identity).unwrap();
    assert_eq!(
        protections.protected_subtrees,
        [std::path::PathBuf::from(pod::HELPER_DIRECTORY)]
    );
    assert!(protections.protected_leaves.is_empty());
    assert_eq!(
        protections.command_authority.as_deref(),
        Some(std::path::Path::new(pod::HELPER_PATH))
    );
    // The ordinary profile admits no workspace or volume bindings at all.
    assert!(protections.task_owned_mounts.is_empty());
    // A foreign backend or unknown task is never answered for — never a
    // false-empty inventory.
    let mut foreign = open.identity.clone();
    foreign.backend = "docker-cli".into();
    assert!(matches!(
        provider.path_protections(&foreign),
        Err(TaskRuntimeError::Identity)
    ));
    let mut unknown = open.identity.clone();
    unknown.task_id = "never-admitted".into();
    assert!(matches!(
        provider.path_protections(&unknown),
        Err(TaskRuntimeError::Identity)
    ));
}
