// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stateful API fixtures exercise the real mechanism, not a second lifecycle.

use super::*;
use tracing::instrument::WithSubscriber;

// Recovery keeps nonvirtual dispatch semantics on the paused Tokio timeline.
struct RecoveryClock(std::rc::Rc<crate::kubernetes::paused_clock::PausedClock>);

impl RecoveryClock {
    fn new() -> std::rc::Rc<Self> {
        std::rc::Rc::new(Self(crate::kubernetes::paused_clock::PausedClock::new()))
    }
}

impl aiperf_core::clock::Clock for RecoveryClock {
    fn now_ns(&self) -> i64 {
        self.0.elapsed().as_nanos() as i64
    }

    fn sleep(
        self: std::rc::Rc<Self>,
        duration_ns: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        aiperf_core::clock::Clock::sleep(self.0.clone(), duration_ns)
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

// Tests using this subscriber run in a child so parallel tracing registration
// cannot replace the process-wide callsite interest while warnings are captured.
#[derive(Clone, Default)]
struct RecoveryWarnings(Arc<Mutex<Vec<String>>>);

impl tracing::Subscriber for RecoveryWarnings {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.is_event()
            && metadata.level() == &tracing::Level::WARN
            && metadata.target() == "aiperf_eval::kubernetes::custody"
    }

    fn register_callsite(
        &self,
        _: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        // Concurrent fixtures replace dispatchers around each future poll.
        // Recheck interest against that poll's subscriber instead of caching it.
        tracing::subscriber::Interest::sometimes()
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if !self.enabled(event.metadata()) {
            return;
        }
        struct Fields(String);
        impl tracing::field::Visit for Fields {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                use std::fmt::Write;
                write!(&mut self.0, "{}={value:?};", field.name()).unwrap();
            }
        }
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        self.0.lock().unwrap().push(fields.0);
    }
}

#[derive(Default)]
struct SiblingRecoveryState {
    pods: BTreeMap<String, Pod>,
    hung: Option<String>,
    requests: Vec<(String, String)>,
    began: Option<tokio::time::Instant>,
    released_at: BTreeMap<String, std::time::Duration>,
}

fn sibling_recovery_client() -> (Client, Arc<Mutex<SiblingRecoveryState>>) {
    let state = Arc::new(Mutex::new(SiblingRecoveryState::default()));
    let server = state.clone();
    let service = service_fn(move |request: Request<Body>| {
        let server = server.clone();
        async move {
            let method = request.method().to_string();
            let path = request.uri().path().to_string();
            if path == "/api/v1/namespaces/user-eval" {
                return Ok::<_, Infallible>(namespace_response());
            }
            if path == "/api/v1/namespaces/user-eval/resourcequotas" {
                return Ok(quota_response(json!([])));
            }
            assert!(path.starts_with("/api/v1/namespaces/user-eval/pods"));
            let name = path.rsplit('/').next().unwrap().to_string();
            let is_hung = {
                let mut state = server.lock().unwrap();
                state.requests.push((method.clone(), name.clone()));
                method == "GET" && state.hung.as_ref() == Some(&name)
            };
            if is_hung {
                std::future::pending::<()>().await;
            }
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let body: Value = if bytes.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&bytes).unwrap()
            };
            let mut state = server.lock().unwrap();
            let (code, response) = match method.as_str() {
                "POST" => {
                    let mut pod: Pod = serde_json::from_value(body).unwrap();
                    let name = pod.metadata.name.clone().unwrap();
                    pod.metadata.uid = Some(format!("uid-{name}"));
                    pod.metadata.resource_version = Some("1".into());
                    state.pods.insert(name, pod.clone());
                    (201, serde_json::to_value(pod).unwrap())
                }
                "GET" => {
                    if let Some(pod) = state.pods.get(&name) {
                        (200, serde_json::to_value(pod).unwrap())
                    } else {
                        let elapsed = state.began.unwrap().elapsed();
                        state.released_at.insert(name.clone(), elapsed);
                        (404, status(404))
                    }
                }
                "DELETE" => {
                    let pod = state.pods.get_mut(&name).unwrap();
                    assert_eq!(
                        body["preconditions"]["uid"],
                        pod.metadata.uid.as_deref().unwrap()
                    );
                    pod.metadata.deletion_timestamp =
                        Some(serde_json::from_value(json!("2026-10-19T00:00:00Z")).unwrap());
                    (
                        200,
                        json!({"apiVersion":"v1", "kind":"Status", "status":"Success"}),
                    )
                }
                "PATCH" => {
                    let pod = state.pods.get_mut(&name).unwrap();
                    assert_eq!(
                        body["metadata"]["uid"],
                        pod.metadata.uid.as_deref().unwrap()
                    );
                    assert_eq!(body["metadata"]["resourceVersion"], "1");
                    pod.metadata.finalizers = Some(
                        serde_json::from_value(body["metadata"]["finalizers"].clone()).unwrap(),
                    );
                    let is_absent = pod.metadata.finalizers.as_ref().unwrap().is_empty();
                    let response = serde_json::to_value(&*pod).unwrap();
                    if is_absent {
                        state.pods.remove(&name);
                    }
                    (200, response)
                }
                _ => panic!("unexpected sibling fixture method"),
            };
            Ok(Response::builder()
                .status(code)
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&response).unwrap(),
                )))
                .unwrap())
        }
    });
    (Client::new(service, "not-used"), state)
}

#[tokio::test]
async fn admission_separates_image_startup_directory_from_authored_command_cwd() {
    let (client, state) = stateful_client(false);
    let TestProvider { inner, root: _root } = provider(client).await;
    let provider = std::rc::Rc::new(inner);
    let factory = crate::execution::task_runtime::EvalTaskFactory::new(provider.clone());
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = factory
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "startup-cwd",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    // The authored workdir resolves into the per-command context only.
    assert_eq!(open.inputs.cwd.as_deref(), Some("/workspace"));
    provider.create(&open).await.unwrap();
    let state = state.lock().unwrap();
    let post = state
        .requests
        .iter()
        .find(|(method, _)| method == "POST")
        .expect("create posts the Pod");
    // The pod keeps the image's startup WORKDIR; pinned Harbor never sets
    // container workingDir from the authored command cwd.
    assert_eq!(
        post.1["spec"]["containers"][0]["workingDir"],
        json!("/image-workdir")
    );
}

#[tokio::test]
async fn baseline_context_returns_exact_ready_image_startup_identity() {
    let (client, state) = stateful_client(false);
    let provider = provider(client).await;
    let mut spec = spec();
    spec.environment
        .insert("AUTHORED_OVERLAY".into(), "authored".into());
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "baseline",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let created = provider.create(&open).await.unwrap();
    mark_ready(&state);
    let ready = provider.inspect(&created.identity).await.unwrap();
    assert!(ready.is_ready);
    let baseline = provider.baseline_context(&ready.identity).await.unwrap();
    // Known root startup identity, never the image or authored phase user.
    assert_eq!(
        baseline.user,
        crate::execution::task_runtime::TaskUserResolution::Lookup("0:0".into())
    );
    // Image WORKDIR/Env without authored or Agent overlays.
    assert_eq!(baseline.cwd, "/image-workdir");
    assert_eq!(
        baseline
            .environment
            .get("IMAGE_VARIABLE")
            .map(String::as_str),
        Some("inherited")
    );
    assert!(!baseline.environment.contains_key("AUTHORED_OVERLAY"));
    assert_eq!(
        baseline.home_policy,
        crate::execution::task_runtime::TaskHomePolicy::Preserve
    );
    let command = provider
        .command_context_base(&ready.identity)
        .await
        .unwrap();
    assert_eq!(
        command.user,
        crate::execution::task_runtime::TaskUserResolution::Lookup("image-user".into())
    );
    assert_eq!(command.cwd, "/image-workdir");
    assert_eq!(command.environment, baseline.environment);
    assert!(!command.environment.contains_key("AUTHORED_OVERLAY"));
    assert!(matches!(
        provider.command_context_base(&created.identity).await,
        Err(TaskRuntimeError::Identity)
    ));
    // A stale pre-readiness identity is not the exact ready target.
    assert!(matches!(
        provider.baseline_context(&created.identity).await,
        Err(TaskRuntimeError::Identity)
    ));
}

#[tokio::test]
async fn dind_admission_requires_the_admitted_dind_image() {
    let (client, _, _) = client(vec![]);
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let topology = topology_request();
    // Without the admitted dind image the topology is refused, never
    // silently flattened onto the ordinary single-container profile.
    assert!(matches!(
        provider.admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "dind-refused",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        }),
        Err(TaskRuntimeError::Admission)
    ));
}

#[tokio::test]
async fn dind_admission_renders_privileged_pod_and_binds_topology() {
    let (client, state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let mut spec = spec();
    spec.environment
        .insert("AUTHORED_OVERLAY".into(), "authored".into());
    let label = EnvLabel::new("run").unwrap();
    let topology = topology_request();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "dind",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    // The final context resolves only after activation.
    assert!(matches!(
        provider.command_context_base(&open.identity).await,
        Err(TaskRuntimeError::Identity)
    ));
    assert_eq!(open.identity.container, "dind");
    assert_eq!(
        open.identity.image,
        image("registry.example/dind", 'e').image_reference()
    );
    provider.create(&open).await.unwrap();
    let state = state.lock().unwrap();
    let post = state
        .requests
        .iter()
        .find(|(method, _)| method == "POST")
        .expect("create posts the Pod");
    let container = &post.1["spec"]["containers"][0];
    assert_eq!(container["name"], json!("dind"));
    assert_eq!(container["command"], json!(["dockerd-entrypoint.sh"]));
    assert_eq!(container["args"], json!(["dockerd"]));
    assert_eq!(container["securityContext"]["privileged"], json!(true));
    assert_eq!(container["workingDir"], json!("/"));
    // Pinned Harbor AUTO mode: requests carry the budget; no limits.
    assert_eq!(
        post.1["spec"]["containers"][0]["resources"]["requests"]["memory"],
        json!("1048576")
    );
    assert_eq!(
        post.1["spec"]["containers"][0]["resources"]["requests"]["ephemeral-storage"],
        json!("64Mi")
    );
    assert!(
        post.1["spec"]["containers"][0]["resources"]
            .get("limits")
            .is_none()
    );
    let volumes = post.1["spec"]["volumes"].as_array().unwrap();
    let dind_storage = volumes
        .iter()
        .find(|volume| volume["name"] == "dind-storage")
        .unwrap();
    assert_eq!(dind_storage["emptyDir"]["sizeLimit"], json!("64Mi"));
    assert_eq!(
        post.1["metadata"]["annotations"]["eval.aiperf.nvidia.com/topology-sha256"],
        json!(topology.topology.custody_digest())
    );
}

#[tokio::test]
async fn dind_authored_signed_storage_reaches_the_pod_api_in_mib() {
    for storage in [
        None,
        Some(i64::MIN),
        Some(-1),
        Some(0),
        Some(64),
        Some(i64::MAX),
    ] {
        let (client, state) = stateful_client(false);
        let provider = dind_provider(client).await;
        let spec = spec();
        let label = EnvLabel::new("run").unwrap();
        let mut topology = topology_request();
        topology.topology.storage_mb = storage;
        let open = provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: Some(&topology),
                spec: &spec,
                label: &label,
                task_id: "dind-storage",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        // This fixture accepts every request; real quantity rejection belongs
        // to the Kubernetes API, not a source-binding positivity/byte conversion.
        provider.create(&open).await.unwrap();
        let state = state.lock().unwrap();
        let (_, pod) = state
            .requests
            .iter()
            .find(|(method, _)| method == "POST")
            .unwrap();
        let request = &pod["spec"]["containers"][0]["resources"]["requests"]["ephemeral-storage"];
        let volume = pod["spec"]["volumes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|volume| volume["name"] == "dind-storage")
            .unwrap();
        match storage {
            Some(mb) => {
                assert_eq!(*request, json!(format!("{mb}Mi")));
                assert_eq!(volume["emptyDir"]["sizeLimit"], json!(format!("{mb}Mi")));
            }
            None => {
                assert!(request.is_null());
                assert!(volume["emptyDir"].get("sizeLimit").is_none());
            }
        }
        assert!(
            pod["spec"]["containers"][0]["resources"]
                .get("limits")
                .is_none()
        );
        assert_eq!(
            pod["metadata"]["annotations"]["eval.aiperf.nvidia.com/topology-sha256"],
            json!(topology.topology.custody_digest())
        );
    }
}

#[tokio::test]
async fn dind_startup_plan_stages_pinned_documents_and_probes() {
    use crate::model::wire::task::topology::TaskStartupStep;
    let (client, _state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let topology = topology_request();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "dind-plan",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let plan = provider.startup_plan(&open).unwrap().unwrap();
    let kinds: Vec<&str> = plan
        .steps
        .iter()
        .map(|step| match step {
            TaskStartupStep::Poll { .. } => "poll",
            TaskStartupStep::Run { .. } => "run",
            TaskStartupStep::BeginReadiness { .. } => "readiness",
            TaskStartupStep::InstallFile { .. } => "install",
            TaskStartupStep::InstallEnvironment { .. } => "environment",
            TaskStartupStep::ObserveService { .. } => "observe",
        })
        .collect();
    assert_eq!(kinds.first(), Some(&"poll"), "daemon readiness first");
    assert_eq!(kinds.last(), Some(&"observe"), "service observation last");
    assert!(kinds.contains(&"environment"));
    let names: Vec<String> = plan
        .steps
        .iter()
        .filter_map(|step| match step {
            TaskStartupStep::InstallFile { destination, .. } => Some(destination.clone()),
            _ => None,
        })
        .collect();
    // The helper mount overlay is applied last so authored overlays cannot
    // shadow the read-only helper mount.
    assert_eq!(
        names.last().map(String::as_str),
        Some("/harbor/compose/docker-compose-helper.json")
    );
    assert!(
        names
            .iter()
            .any(|name| name.ends_with("docker-compose-build.yaml"))
    );
    let timeout = plan.checked_timeout_sum().unwrap();
    // Infrastructure stage maxima, not cumulative task allowance: daemon60 +
    // build600 + up120 + main600 + observe600. Inner task start shares600s.
    assert_eq!(timeout, std::time::Duration::from_secs(1980));
}

fn topology_request_with(
    network: crate::model::wire::task::topology::ComposeNetworkPolicy,
) -> crate::execution::task_runtime::TaskTopologyRequest {
    let mut request = topology_request();
    request.topology.network = network;
    request
}

#[tokio::test]
async fn dind_no_network_admission_stages_the_pinned_overlay_last() {
    use crate::model::wire::task::topology::{
        ComposeNetworkPolicy, NO_NETWORK_COMPOSE_TEMPLATE, TaskStartupStep,
    };
    let (client, _state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let mut spec = spec();
    spec.network_lease = "none".into();
    let label = EnvLabel::new("run").unwrap();
    let topology = topology_request_with(ComposeNetworkPolicy::NoNetwork);
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "dind-no-network",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let plan = provider.startup_plan(&open).unwrap().unwrap();
    // The overlay is staged with the pinned bytes: the actual
    // `network_mode: none` cut on the main service, not a label or waiver.
    let installs: Vec<(&str, &[u8])> = plan
        .steps
        .iter()
        .filter_map(|step| match step {
            TaskStartupStep::InstallFile {
                destination, bytes, ..
            } => Some((destination.as_str(), bytes.as_slice())),
            _ => None,
        })
        .collect();
    let (_, overlay) = installs
        .iter()
        .find(|(destination, _)| *destination == "/harbor/compose/docker-compose-no-network.yaml")
        .expect("the no-network overlay is staged");
    assert_eq!(*overlay, NO_NETWORK_COMPOSE_TEMPLATE.as_bytes());
    // The pinned overlay is YAML; aiperf-eval-execution's compose policy owns
    // its parser (serde_yaml), so here the byte-exact text carries the
    // semantic check.
    let text = std::str::from_utf8(overlay).unwrap();
    assert_eq!(text, NO_NETWORK_COMPOSE_TEMPLATE);
    assert!(text.contains("services:\n  main:\n    network_mode: none\n"));
    // Pinned Harbor `_compose_file_flags` order: the no-network
    // overlay follows the environment override so it wins over every authored
    // document; only the native helper mount overlay (volume mounts, no
    // network keys) comes after it.
    let build = plan
        .steps
        .iter()
        .find_map(|step| match step {
            TaskStartupStep::Run { argv, .. } if argv.iter().any(|a| a == "build") => Some(argv),
            _ => None,
        })
        .expect("build step runs docker compose build");
    let mut flags = Vec::new();
    let mut iter = build.iter();
    while let Some(argument) = iter.next() {
        if argument == "-f" {
            flags.push(iter.next().unwrap().as_str());
        }
    }
    assert_eq!(
        flags,
        [
            "/harbor/compose/docker-compose-resources.json",
            "/harbor/compose/docker-compose-build.yaml",
            "/harbor/environment/docker-compose.yaml",
            "/harbor/compose/docker-compose-environment.json",
            "/harbor/compose/docker-compose-no-network.yaml",
            "/harbor/compose/docker-compose-helper.json",
        ]
    );
}

#[tokio::test]
async fn dind_admission_refuses_a_lease_the_topology_does_not_enforce() {
    use crate::model::wire::task::topology::ComposeNetworkPolicy;
    let (client, _state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let label = EnvLabel::new("run").unwrap();
    // A no-network topology enforces `none` through the overlay: an
    // unrestricted lease would silently run wider than enforced, and an
    // allowlist has no DinD representation (pinned Harbor's GKE advertises no
    // allowlist capability in either mode).
    let no_network = topology_request_with(ComposeNetworkPolicy::NoNetwork);
    for unsupported in ["unrestricted", "allowlist:pypi.org", "bridge"] {
        let mut spec = spec();
        spec.network_lease = unsupported.into();
        assert!(
            matches!(
                provider.admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: Some(&no_network),
                    spec: &spec,
                    label: &label,
                    task_id: "dind-lease-mismatch",
                    execution: Some(&execution()),
                    role: TaskRole::Agent,
                }),
                Err(TaskRuntimeError::Admission)
            ),
            "no-network topology must refuse lease {unsupported}"
        );
    }
    // A public topology stages no overlay: a no-network lease would run
    // without the requested isolation and is refused, never silently
    // narrowed onto the public network.
    let public = topology_request_with(ComposeNetworkPolicy::Public);
    let mut public_spec = spec();
    public_spec.network_lease = "none".into();
    assert!(matches!(
        provider.admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&public),
            spec: &public_spec,
            label: &label,
            task_id: "dind-lease-mismatch",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        }),
        Err(TaskRuntimeError::Admission)
    ));
    // The matching leases still admit (baseline public and enforced
    // no-network both run).
    let mut spec = spec();
    spec.network_lease = "none".into();
    provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&no_network),
            spec: &spec,
            label: &label,
            task_id: "dind-lease-none",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
}

#[tokio::test]
async fn dind_pending_inspect_releases_borrows_and_rejects_changed_activation_binding() {
    for change_generation in [false, true] {
        let (client, state) = stateful_client(false);
        let provider = dind_provider(client).await;
        let spec = spec();
        let label = EnvLabel::new("run").unwrap();
        let topology = topology_request();
        let open = provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: Some(&topology),
                spec: &spec,
                label: &label,
                task_id: "dind-inspect-rebind",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        let created = provider.create(&open).await.unwrap();
        mark_ready(&state);
        let outer = provider.inspect(&created.identity).await.unwrap();
        let activation = service_activation();
        let activated = provider
            .activate_service(&open, &outer.identity, &activation)
            .await
            .unwrap();
        let pause = Arc::new(ExecPause::default());
        state.lock().unwrap().exec_pause = Some(pause.clone());
        let mut replacement = activation.clone();
        replacement
            .environment
            .push("SNAPSHOT_VERSION=rebound".into());
        if change_generation {
            replacement.container_id = "e".repeat(64);
            replacement.started_at = "2026-10-19T00:00:01Z".into();
        }
        let mut inspecting = provider.inspect(&activated.identity);
        tokio::select! {
            _ = pause.entered.notified() => {},
            _ = &mut inspecting => panic!("inspect must reach the paused exec API"),
        }
        // Keep actual inspect suspended in the mocked exec API. Updating the
        // activation must not encounter an outstanding RefCell read guard.
        let rebound = provider
            .activate_service(&open, &outer.identity, &replacement)
            .await
            .unwrap();
        pause.release.notify_one();
        let inspected = inspecting.await;
        assert!(
            matches!(inspected, Err(TaskRuntimeError::Identity)),
            "a changed full binding wins over the released probe's transport error"
        );
        if change_generation {
            assert_ne!(activated.identity, rebound.identity);
            assert!(matches!(
                provider.command_context_base(&activated.identity).await,
                Err(TaskRuntimeError::Identity)
            ));
        } else {
            assert_eq!(
                activated.identity, rebound.identity,
                "full activation data must be rechecked even without an identity change"
            );
        }
        let context = provider
            .command_context_base(&rebound.identity)
            .await
            .unwrap();
        assert_eq!(
            context
                .environment
                .get("SNAPSHOT_VERSION")
                .map(String::as_str),
            Some("rebound")
        );
    }
}

#[tokio::test]
async fn dind_activation_pins_observed_generation_and_command_defaults() {
    let (client, state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let topology = topology_request();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "dind-activate",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let created = provider.create(&open).await.unwrap();
    mark_ready(&state);
    let ready = provider.inspect(&created.identity).await.unwrap();
    assert!(ready.is_ready);
    let startup = provider.baseline_context(&ready.identity).await.unwrap();
    assert_eq!(
        startup.user,
        crate::execution::task_runtime::TaskUserResolution::Lookup("0:0".into())
    );
    assert_eq!(startup.cwd, "/");
    assert_eq!(
        startup.environment.get("DOCKER_HOST").map(String::as_str),
        Some("tcp://localhost:2375")
    );
    assert!(matches!(
        provider.command_context_base(&ready.identity).await,
        Err(TaskRuntimeError::Identity)
    ));
    let activation = service_activation();
    let activated = provider
        .activate_service(&open, &ready.identity, &activation)
        .await
        .unwrap();
    // The final identity keeps the exact outer pod owner; only the
    // container/image/generation switch to the observed main service.
    assert_eq!(activated.identity.resource, ready.identity.resource);
    assert_eq!(activated.identity.generation, ready.identity.generation);
    assert_eq!(activated.identity.container, "main");
    assert_eq!(
        activated.identity.container_generation.as_deref(),
        Some("f".repeat(64).as_str())
    );
    assert_eq!(
        activated.identity.image,
        format!("sha256:{}", "9".repeat(64))
    );
    assert!(activated.is_ready);
    // Defaults come from the activated inner service, not the outer image
    // or first authored exec overlays. A foreign service is never adopted.
    let context = provider
        .command_context_base(&activated.identity)
        .await
        .unwrap();
    assert_eq!(
        context.user,
        crate::execution::task_runtime::TaskUserResolution::Lookup("1000".into())
    );
    assert_eq!(context.cwd, "/app");
    assert_eq!(
        context.environment.get("PATH").map(String::as_str),
        Some("/usr/bin")
    );
    let mut stale = activated.identity.clone();
    stale.container = "db".into();
    assert!(matches!(
        provider.command_context_base(&stale).await,
        Err(TaskRuntimeError::Identity)
    ));
}

#[tokio::test]
async fn cross_platform_prepared_main_uses_native_outer_dind_not_ordinary_pod() {
    let (client, state) = stateful_client(false);
    let mut checker = KubernetesPreparedImage {
        identity: image("registry.example/checker", 'a'),
        user: "image-user".into(),
        working_directory: "/checker-workdir".into(),
        environment: BTreeMap::new(),
    };
    checker.identity.platform.architecture = "arm64".into();
    checker.identity.platform.variant = Some("v8".into());
    let pinned = checker.identity.clone();
    let provider = KubernetesTaskMechanism::new(
        client.clone(),
        "explicit-context".into(),
        "user-eval".into(),
        helper(),
        vec![checker.clone()],
        Some(dind_image()),
    )
    .unwrap();
    let root = tempfile::tempdir().unwrap();
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
        crate::kubernetes::frozen_clock::FrozenClock::new();
    provider
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock,
        )
        .await
        .unwrap();
    let before = state.lock().unwrap().requests.len();
    let mut spec = spec();
    spec.image = pinned.image_reference();
    spec.workdir = "/checker-workdir".into();
    let label = EnvLabel::new("run").unwrap();
    assert!(
        matches!(
            provider.admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "ordinary-cross-platform",
                execution: Some(&execution()),
                role: TaskRole::Verifier,
            }),
            Err(TaskRuntimeError::Admission)
        ),
        "ordinary PodPlan must retain exact native helper compatibility"
    );
    let mut topology = topology_request();
    topology.topology.main_source =
        crate::model::wire::task::topology::ComposeMainSource::PrebuiltPrepared(pinned.clone());
    topology.topology.compose_file = Some(
        b"services:\n  main:\n    image: stale:tag\n    platform: linux/amd64\n    build: .\n"
            .to_vec(),
    );
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "inner-cross-platform",
            execution: Some(&execution()),
            role: TaskRole::Verifier,
        })
        .unwrap();
    assert_eq!(open.identity.image, dind_image().identity.image_reference());
    let startup = provider.startup_plan(&open).unwrap().unwrap();
    let pin = startup
        .steps
        .iter()
        .find_map(|step| match step {
            crate::model::wire::task::topology::TaskStartupStep::InstallFile {
                destination,
                bytes,
                ..
            } if destination
                .ends_with(crate::model::wire::task::topology::PREPARED_COMPOSE_NAME) =>
            {
                Some(bytes)
            }
            _ => None,
        })
        .unwrap();
    let pin = std::str::from_utf8(pin).unwrap();
    assert!(pin.contains(&format!(
        "image: {}",
        serde_json::to_string(&pinned.image_reference()).unwrap()
    )));
    assert!(pin.contains("platform: \"linux/arm64/v8\""));
    assert_eq!(
        state.lock().unwrap().requests.len(),
        before,
        "profile admission must send no task create"
    );
    let mut incompatible_outer = dind_image();
    incompatible_outer.identity.platform.architecture = "arm64".into();
    assert!(
        matches!(
            KubernetesTaskMechanism::new(
                client,
                "explicit-context".into(),
                "user-eval".into(),
                helper(),
                vec![checker],
                Some(incompatible_outer)
            ),
            Err(KubernetesTaskError::Admission(_))
        ),
        "outer DinD/helper equality is unchanged"
    );
}

#[tokio::test]
async fn dind_activation_rejects_unpinned_image_drift() {
    let (client, state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let mut request = topology_request();
    let pinned = image("registry.example/task", 'a');
    request.topology.main_source =
        crate::model::wire::task::topology::ComposeMainSource::PrebuiltPrepared(pinned.clone());
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&request),
            spec: &spec,
            label: &label,
            task_id: "dind-drift",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let created = provider.create(&open).await.unwrap();
    mark_ready(&state);
    let ready = provider.inspect(&created.identity).await.unwrap();
    // The observed daemon evidence must match the admitted image identity
    // exactly; a different config digest is an identity failure.
    let drifted = service_activation();
    assert!(matches!(
        provider
            .activate_service(&open, &ready.identity, &drifted)
            .await,
        Err(TaskRuntimeError::Identity)
    ));
    let mut matching = service_activation();
    matching.image = pinned.image_reference();
    // A matching Config.Image cannot launder an unrelated index, manifest or
    // config digest from a different selected platform into this identity.
    for unrelated in ['7', '8', '9'] {
        matching.image_id = format!("sha256:{}", unrelated.to_string().repeat(64));
        assert!(matches!(
            provider
                .activate_service(&open, &ready.identity, &matching)
                .await,
            Err(TaskRuntimeError::Identity)
        ));
    }
    // The same verified single-platform image has different opaque daemon IDs
    // in classic and containerd stores; neither is inferred from the other.
    for image_id in [&pinned.config_digest, &pinned.manifest_digest] {
        matching.image_id = image_id.clone();
        let activated = provider
            .activate_service(&open, &ready.identity, &matching)
            .await
            .unwrap();
        assert_eq!(&activated.identity.image, image_id);
    }
    matching.image = "registry.example/task:mutable".into();
    assert!(matches!(
        provider
            .activate_service(&open, &ready.identity, &matching)
            .await,
        Err(TaskRuntimeError::Identity)
    ));
}

#[tokio::test]
async fn dind_prepared_pin_requires_exact_verified_catalog_membership() {
    let (client, state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let verified = image("registry.example/task", 'a');
    let before = state.lock().unwrap().requests.len();
    for field in ["manifest", "config", "platform", "repository"] {
        let mut injected = verified.clone();
        match field {
            "manifest" => injected.manifest_digest = format!("sha256:{}", "7".repeat(64)),
            "config" => injected.config_digest = format!("sha256:{}", "8".repeat(64)),
            "platform" => injected.platform.architecture = "arm64".into(),
            "repository" => injected.repository = "registry.example/unproved".into(),
            _ => unreachable!(),
        }
        injected.validate().unwrap();
        let mut request = topology_request();
        request.topology.main_source =
            crate::model::wire::task::topology::ComposeMainSource::PrebuiltPrepared(injected);
        assert!(
            matches!(
                provider.admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: Some(&request),
                    spec: &spec,
                    label: &label,
                    task_id: "dind-injected-pin",
                    execution: Some(&execution()),
                    role: TaskRole::Verifier,
                }),
                Err(TaskRuntimeError::Admission)
            ),
            "shape-valid {field} injection must not replace verified metadata"
        );
    }
    assert_eq!(state.lock().unwrap().requests.len(), before);
}

#[tokio::test]
async fn evidenced_quota_wait_reuses_no_create_state_without_post_or_ledger_churn() {
    let (client, state) = stateful_client(false);
    {
        let mut state = state.lock().unwrap();
        state.reject_create = true;
        state.quota_full = true;
    }
    let provider = provider(client).await;
    let mut spec = spec();
    spec.environment
        .insert("PUBLIC_CANARY".into(), "DO_NOT_PERSIST_ENV_VALUE".into());
    let label = EnvLabel::new("run").unwrap();
    let identity = execution();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "quota",
            execution: Some(&identity),
            role: TaskRole::Agent,
        })
        .unwrap();
    assert_eq!(
        provider.create(&open).await,
        Err(TaskRuntimeError::DefiniteCreateRejection)
    );
    let ledger = provider.root.path().join("task-custody.jsonl");
    let length = std::fs::metadata(&ledger).unwrap().len();
    assert_eq!(
        provider.create(&open).await,
        Err(TaskRuntimeError::DefiniteCreateRejection)
    );
    assert_eq!(std::fs::metadata(&ledger).unwrap().len(), length);
    {
        let mut state = state.lock().unwrap();
        state.reject_create = false;
        state.quota_full = false;
    }
    let created = provider.create(&open).await.unwrap();
    assert!(!provider.delete(&created.identity).await.unwrap().is_absent);
    assert!(!provider.delete(&created.identity).await.unwrap().is_absent);
    assert!(provider.delete(&created.identity).await.unwrap().is_absent);
    let state = state.lock().unwrap();
    let posts: Vec<_> = state
        .requests
        .iter()
        .filter(|(method, _)| method == "POST")
        .collect();
    assert_eq!(posts.len(), 2);
    assert_eq!(posts[0].1, posts[1].1);
    let contents = std::fs::read_to_string(ledger).unwrap();
    assert!(contents.contains("CapacityRejected"));
    assert!(!contents.contains("DO_NOT_PERSIST_ENV_VALUE"));
}

async fn recovery_fixture() -> (Client, Arc<Mutex<ApiState>>, tempfile::TempDir) {
    let (client, state) = stateful_client(false);
    let TestProvider { inner, root } = provider(client.clone()).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = inner
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "recovery",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    inner.create(&open).await.unwrap();
    drop(inner);
    (client, state, root)
}

#[tokio::test(start_paused = true)]
async fn recovery_retries_transport_timeout_and_ambiguous_patch_without_new_intent() {
    let (client, state, root) = recovery_fixture().await;
    {
        let mut state = state.lock().unwrap();
        state.recovery_faults = VecDeque::from([
            RecoveryFault::Transport,
            RecoveryFault::Timeout,
            RecoveryFault::AmbiguousPatch,
        ]);
        let pod = state.stored.as_mut().unwrap();
        pod.spec.as_mut().unwrap().node_name = Some("original-node".into());
        let mut status = ready(&plan()).status.unwrap();
        status.phase = Some("Failed".into());
        for containers in [
            status.init_container_statuses.as_mut().unwrap(),
            status.container_statuses.as_mut().unwrap(),
        ] {
            for container in containers {
                let id = format!("containerd://{}-original", container.name);
                container.container_id = Some(id.clone());
                container.ready = false;
                container.state = Some(ContainerState {
                    terminated: Some(ContainerStateTerminated {
                        container_id: Some(id),
                        exit_code: 0,
                        finished_at: Some(
                            serde_json::from_value(json!("2026-10-19T00:00:00Z")).unwrap(),
                        ),
                        ..Default::default()
                    }),
                    ..Default::default()
                });
            }
        }
        pod.status = Some(status);
    }
    let clock = RecoveryClock::new();
    let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
    let recovered = uninitialized_provider(client);
    recovered
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &injected,
        )
        .await
        .unwrap();
    assert!(recovered.quarantined_executions().is_empty());
    assert!(clock.0.elapsed() >= std::time::Duration::from_secs(1));
    assert!(clock.0.elapsed() < std::time::Duration::from_secs(60));
    let state = state.lock().unwrap();
    assert!(state.stored.is_none());
    assert!(state.recovery_faults.is_empty());
    assert_eq!(
        state.requests.iter().filter(|(m, _)| m == "POST").count(),
        1
    );
    let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
    assert_eq!(ledger.matches("\"kind\":\"Intent\"").count(), 1);
    assert!(ledger.contains("Terminated"));
    assert!(ledger.contains("Released"));
}

#[tokio::test(start_paused = true)]
async fn recovery_retries_transient_namespace_reads_without_recreating_the_task() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::recovery_retries_transient_namespace_reads_without_recreating_the_task"
        ),
        &[],
    ) {
        return;
    }
    for code in [429, 500, 503, 504] {
        let (client, state, root) = recovery_fixture().await;
        {
            let mut state = state.lock().unwrap();
            state.namespace_reads_before_fault = 1;
            state.namespace_faults.push_back(code);
        }
        let warnings = RecoveryWarnings::default();
        let clock = RecoveryClock::new();
        let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
        let recovered = uninitialized_provider(client);
        recovered
            .initialize_run(
                &std::fs::File::open(root.path()).unwrap(),
                root.path(),
                &injected,
            )
            .with_subscriber(warnings.clone())
            .await
            .unwrap();
        assert!(recovered.quarantined_executions().is_empty(), "HTTP {code}");
        assert!(clock.0.elapsed() < std::time::Duration::from_secs(60));
        assert!(warnings.0.lock().unwrap().is_empty());
        let state = state.lock().unwrap();
        assert!(state.namespace_faults.is_empty());
        assert!(state.stored.is_none());
        assert_eq!(
            state.requests.iter().filter(|(m, _)| m == "POST").count(),
            1
        );
    }
}

#[tokio::test(start_paused = true)]
async fn recovery_preserves_progress_of_consistently_slow_namespace_reads() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::recovery_preserves_progress_of_consistently_slow_namespace_reads"
        ),
        &[],
    ) {
        return;
    }
    let (client, state, root) = recovery_fixture().await;
    {
        let mut state = state.lock().unwrap();
        state.namespace_reads = 0;
        state.namespace_read_delay = Some(std::time::Duration::from_millis(1100));
    }
    let warnings = RecoveryWarnings::default();
    let clock = RecoveryClock::new();
    let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
    let recovered = uninitialized_provider(client);
    recovered
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &injected,
        )
        .with_subscriber(warnings.clone())
        .await
        .unwrap();
    assert!(recovered.quarantined_executions().is_empty());
    assert!(clock.0.elapsed() < std::time::Duration::from_secs(10));
    assert!(warnings.0.lock().unwrap().is_empty());
    let state = state.lock().unwrap();
    assert_eq!(state.namespace_reads, 5);
    assert!(state.stored.is_none());
    assert_eq!(
        state.requests.iter().filter(|(m, _)| m == "POST").count(),
        1
    );
    let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
    assert_eq!(ledger.matches("\"kind\":\"Intent\"").count(), 1);
    assert!(ledger.contains("Released"));
}

#[tokio::test]
async fn recovery_hung_observation_is_not_restarted_and_expires_at_the_shared_budget() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::recovery_hung_observation_is_not_restarted_and_expires_at_the_shared_budget"
        ),
        &[],
    ) {
        return;
    }
    let (client, state, root) = recovery_fixture().await;
    state
        .lock()
        .unwrap()
        .recovery_faults
        .push_back(RecoveryFault::Hung);
    let warnings = RecoveryWarnings::default();
    let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
    let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
    let recovered = uninitialized_provider(client);
    let directory = std::fs::File::open(root.path()).unwrap();
    let recovery = recovered
        .initialize_run(&directory, root.path(), &injected)
        .with_subscriber(warnings.clone());
    tokio::pin!(recovery);
    // The client has a buffered service task. Let the hung pod observation
    // actually start before advancing recovery's clock, rather than allowing
    // paused Tokio time to exhaust the budget while that task is unpolled.
    assert_eq!(state.lock().unwrap().pod_reads, 0);
    std::future::poll_fn(|context| {
        let polled = std::future::Future::poll(recovery.as_mut(), context);
        if polled.is_pending()
            && state.lock().unwrap().pod_reads > 0
            && let Some(next) = clock.next_event_time()
        {
            clock.advance_to(next);
            context.waker().wake_by_ref();
        }
        polled
    })
    .await
    .unwrap();
    assert_eq!(recovered.quarantined_executions(), vec![execution()]);
    assert_eq!(clock.now_ns(), 60_000_000_000);
    let state = state.lock().unwrap();
    assert_eq!(state.pod_reads, 1);
    assert!(state.recovery_faults.is_empty(), "the hung observation ran");
    assert!(
        state
            .requests
            .iter()
            .all(|(m, _)| m != "DELETE" && m != "PATCH")
    );
    let warnings = warnings.0.lock().unwrap();
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("OperationTimeout"));
    assert!(warnings[0].contains("trials=1"));
    assert!(warnings[0].contains("elapsed_ns=60000000000"));
    let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
    assert!(!ledger.contains("Released"));
}

#[tokio::test(start_paused = true)]
async fn recovery_hung_intent_does_not_starve_a_healthy_sibling_in_either_order() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::recovery_hung_intent_does_not_starve_a_healthy_sibling_in_either_order"
        ),
        &[],
    ) {
        return;
    }
    for hung_first in [true, false] {
        let (client, state) = sibling_recovery_client();
        let TestProvider { inner, root } = provider(client.clone()).await;
        let spec = spec();
        let label = EnvLabel::new("run").unwrap();
        let mut executions = BTreeMap::new();
        for task in ["one", "two"] {
            let mut identity = execution();
            identity.task = task.into();
            let open = inner
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: task,
                    execution: Some(&identity),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let created = inner.create(&open).await.unwrap();
            executions.insert(created.identity.resource, identity);
        }
        drop(inner);
        let names: Vec<_> = executions.keys().cloned().collect();
        let hung = &names[if hung_first { 0 } else { 1 }];
        let healthy = &names[if hung_first { 1 } else { 0 }];
        let clock = RecoveryClock::new();
        {
            let mut state = state.lock().unwrap();
            state.hung = Some(hung.clone());
            state.began = Some(clock.0.epoch());
        }
        let warnings = RecoveryWarnings::default();
        let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
        let recovered = uninitialized_provider(client);
        recovered
            .initialize_run(
                &std::fs::File::open(root.path()).unwrap(),
                root.path(),
                &injected,
            )
            .with_subscriber(warnings.clone())
            .await
            .unwrap();
        assert_eq!(
            recovered.quarantined_executions(),
            vec![executions[hung].clone()]
        );
        assert_eq!(clock.0.elapsed(), std::time::Duration::from_secs(60));
        let state = state.lock().unwrap();
        assert_eq!(
            state.pods.keys().cloned().collect::<Vec<_>>(),
            vec![hung.clone()]
        );
        assert_eq!(state.released_at.len(), 1);
        assert!(state.released_at[healthy] < std::time::Duration::from_secs(10));
        assert_eq!(
            state.requests.iter().filter(|(m, _)| m == "POST").count(),
            2
        );
        let first_reads: Vec<_> = state
            .requests
            .iter()
            .filter(|(m, _)| m == "GET")
            .take(2)
            .map(|(_, name)| name.clone())
            .collect();
        assert_eq!(first_reads, names);
        assert_eq!(
            state
                .requests
                .iter()
                .filter(|(m, n)| m == "GET" && n == hung)
                .count(),
            1
        );
        assert!(
            state
                .requests
                .iter()
                .all(|(m, n)| n != hung || (m != "DELETE" && m != "PATCH"))
        );
        let warnings = warnings.0.lock().unwrap();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains(hung));
        assert!(warnings[0].contains("OperationTimeout"));
        let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
        let released: Vec<_> = ledger
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|row| row["event"]["kind"] == "Released")
            .collect();
        assert_eq!(released.len(), 1);
        assert_eq!(released[0]["event"]["name"], healthy.as_str());
        assert_eq!(released[0]["event"]["uid"], format!("uid-{healthy}"));
        assert_eq!(ledger.matches("\"kind\":\"Intent\"").count(), 2);
    }
}

#[tokio::test(start_paused = true)]
async fn recovery_namespace_identity_and_authority_refusals_are_not_retried() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::recovery_namespace_identity_and_authority_refusals_are_not_retried"
        ),
        &[],
    ) {
        return;
    }
    for code in [401, 403, 404, 422] {
        let (client, state, root) = recovery_fixture().await;
        {
            let mut state = state.lock().unwrap();
            state.namespace_reads_before_fault = 1;
            state.namespace_faults.push_back(code);
        }
        let warnings = RecoveryWarnings::default();
        let clock = RecoveryClock::new();
        let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
        let recovered = uninitialized_provider(client);
        recovered
            .initialize_run(
                &std::fs::File::open(root.path()).unwrap(),
                root.path(),
                &injected,
            )
            .with_subscriber(warnings.clone())
            .await
            .unwrap();
        assert_eq!(recovered.quarantined_executions(), vec![execution()]);
        assert_eq!(clock.0.elapsed(), std::time::Duration::ZERO);
        let state = state.lock().unwrap();
        assert_eq!(state.pod_reads, 0);
        assert!(
            state
                .requests
                .iter()
                .all(|(m, _)| m != "DELETE" && m != "PATCH")
        );
        let warnings = warnings.0.lock().unwrap();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("phase=\"task_custody_reconciliation\""));
        assert!(warnings[0].contains("trials=1"));
        assert!(warnings[0].contains("unresolved_count=1"));
        assert!(warnings[0].contains("elapsed_ns=0"));
        assert!(warnings[0].contains("budget_ns=60000000000"));
        let expected = if code == 404 { "Identity" } else { "Admission" };
        assert!(warnings[0].contains(expected));
        assert!(!warnings[0].contains("DO_NOT_LOG_NAMESPACE_BODY"));
        let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
        assert!(!ledger.contains("Released"));
    }
}

#[tokio::test(start_paused = true)]
async fn recovery_identity_refusal_is_not_retried_or_released() {
    let (client, state, root) = recovery_fixture().await;
    state.lock().unwrap().stored.as_mut().unwrap().metadata.uid = Some("foreign-uid".into());
    let clock = RecoveryClock::new();
    let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
    let recovered = uninitialized_provider(client);
    recovered
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &injected,
        )
        .await
        .unwrap();
    assert_eq!(recovered.quarantined_executions(), vec![execution()]);
    assert_eq!(clock.0.elapsed(), std::time::Duration::ZERO);
    let state = state.lock().unwrap();
    assert_eq!(state.pod_reads, 1);
    assert!(
        state
            .requests
            .iter()
            .all(|(m, _)| m != "DELETE" && m != "PATCH")
    );
    let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
    assert!(!ledger.contains("Released"));
}

#[tokio::test(start_paused = true)]
async fn recovery_without_terminal_proof_exhausts_only_the_shared_budget() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::recovery_without_terminal_proof_exhausts_only_the_shared_budget"
        ),
        &[],
    ) {
        return;
    }
    let (client, state, root) = recovery_fixture().await;
    let warnings = RecoveryWarnings::default();
    state
        .lock()
        .unwrap()
        .stored
        .as_mut()
        .unwrap()
        .spec
        .as_mut()
        .unwrap()
        .node_name = Some("unproven-node".into());
    let clock = RecoveryClock::new();
    let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
    let recovered = uninitialized_provider(client);
    recovered
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &injected,
        )
        .with_subscriber(warnings.clone())
        .await
        .unwrap();
    assert_eq!(recovered.quarantined_executions(), vec![execution()]);
    assert_eq!(clock.0.elapsed(), std::time::Duration::from_secs(60));
    let warnings = warnings.0.lock().unwrap();
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("AwaitingProof"));
    assert!(warnings[0].contains("elapsed_ns=60000000000"));
    assert!(warnings[0].contains("unresolved_count=1"));
    let state = state.lock().unwrap();
    assert!(state.pod_reads > 1);
    assert_eq!(
        state.requests.iter().filter(|(m, _)| m == "DELETE").count(),
        1
    );
    assert!(state.requests.iter().all(|(m, _)| m != "PATCH"));
    let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
    assert!(!ledger.contains("TerminationObserved"));
    assert!(!ledger.contains("Released"));
}

#[tokio::test(start_paused = true)]
async fn recovery_quarantines_only_the_exact_trial_and_reconciles_late_create() {
    let (client, state) = stateful_client(true);
    let TestProvider { inner, root } = provider(client.clone()).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let identity = execution();
    let open = inner
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "late",
            execution: Some(&identity),
            role: TaskRole::Agent,
        })
        .unwrap();
    assert_eq!(inner.create(&open).await, Err(TaskRuntimeError::Transport));
    let late = state.lock().unwrap().stored.take();
    drop(inner);
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = RecoveryClock::new();
    let recovered = uninitialized_provider(client.clone());
    recovered
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock,
        )
        .await
        .unwrap();
    assert_eq!(recovered.quarantined_executions(), vec![identity.clone()]);
    let mut retry = identity.clone();
    retry.trial += 1;
    assert!(matches!(
        recovered.admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "retry",
            execution: Some(&retry),
            role: TaskRole::Agent
        }),
        Err(TaskRuntimeError::Uncertain)
    ));
    let mut unrelated = identity.clone();
    unrelated.task = "unrelated".into();
    assert!(
        recovered
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "safe",
                execution: Some(&unrelated),
                role: TaskRole::Agent
            })
            .is_ok()
    );
    drop(recovered);
    state.lock().unwrap().stored = late;
    let recovered = uninitialized_provider(client);
    recovered
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock,
        )
        .await
        .unwrap();
    assert!(recovered.quarantined_executions().is_empty());
    assert!(state.lock().unwrap().stored.is_none());
    assert_eq!(
        state
            .lock()
            .unwrap()
            .requests
            .iter()
            .filter(|(method, _)| method == "POST")
            .count(),
        1
    );
    let contents = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
    assert!(contents.contains("FinalizerRemovalRequested"));
    assert!(contents.contains("\"writer_epoch\":1"));
    assert!(contents.contains("\"task\":\"fixture\""));
}

#[tokio::test(start_paused = true)]
async fn sustained_create_throttling_bounds_journal_growth_and_leaves_recovery_headroom() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (client, state) = stateful_client(false);
            state.lock().unwrap().create_rejection = Some(429);
            let TestProvider { inner, root } = provider(client.clone()).await;
            let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = RecoveryClock::new();
            let reaper = aiperf_workloads::agent::api::environment::EnvironmentReaper::new(
                clock.clone(),
                4,
                60_000_000_000,
            );
            let factory =
                crate::execution::task_runtime::EvalTaskFactory::new(std::rc::Rc::new(inner));
            let spec = spec();
            let label = EnvLabel::new("sustained-throttle").unwrap();
            let open = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "sustained-throttle",
                    execution: Some(&execution()),
                    role: TaskRole::Verifier,
                })
                .unwrap();
            let result = factory
                .open_task(
                    &open,
                    aiperf_workloads::agent::api::environment::EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    crate::execution::task_runtime::OpenTaskBudget::ReadyV2 {
                        admission_wait: crate::execution::Deadline::from_timeout(
                            clock.clone(),
                            std::time::Duration::from_secs(600),
                        ),
                        provision_timeout: std::time::Duration::from_secs(5),
                    },
                )
                .await;
            assert!(matches!(result, Err(TaskRuntimeError::CreateThrottled)));
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0);
            let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
            assert_eq!(ledger.matches("\"kind\":\"Intent\"").count(), 1);
            assert_eq!(ledger.matches("\"kind\":\"CreateRetried\"").count(), 31);
            assert_eq!(ledger.matches("\"kind\":\"CreateRefused\"").count(), 32);
            assert_eq!(ledger.matches("\"kind\":\"Rejected\"").count(), 32);
            assert!(ledger.lines().count() <= 100);
            assert_eq!(
                state
                    .lock()
                    .unwrap()
                    .requests
                    .iter()
                    .filter(|(method, _)| method == "POST")
                    .count(),
                32
            );
            assert!(state.lock().unwrap().stored.is_none());
            drop(factory);
            let recovered = uninitialized_provider(client);
            recovered
                .initialize_run(
                    &std::fs::File::open(root.path()).unwrap(),
                    root.path(),
                    &clock,
                )
                .await
                .unwrap();
            assert!(recovered.quarantined_executions().is_empty());
            let replayed = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
            assert!(
                replayed.lines().count() <= 101,
                "restart still appends its writer epoch"
            );
        })
        .await;
}

#[tokio::test(start_paused = true)]
async fn foreground_close_reobserves_namespace_throttle_and_patch_version_conflict() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (client, state) = stateful_client(false);
            {
                let mut state = state.lock().unwrap();
                state.mutate_admission = true;
                state.namespace_fault_after_create = Some(429);
                state
                    .recovery_faults
                    .push_back(RecoveryFault::ConflictPatch);
            }
            let TestProvider { inner, root } = provider(client).await;
            let clock = RecoveryClock::new();
            let injected: std::rc::Rc<dyn aiperf_core::clock::Clock> = clock.clone();
            let reaper = aiperf_workloads::agent::api::environment::EnvironmentReaper::new(
                injected.clone(),
                4,
                60_000_000_000,
            );
            let factory =
                crate::execution::task_runtime::EvalTaskFactory::new(std::rc::Rc::new(inner));
            let spec = spec();
            let label = EnvLabel::new("foreground-close").unwrap();
            let open = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "foreground",
                    execution: Some(&execution()),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let result = factory
                .open_task(
                    &open,
                    aiperf_workloads::agent::api::environment::EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &injected,
                        label: &label,
                        agent_deadline: None,
                    },
                    crate::execution::task_runtime::OpenTaskBudget::ReadyV2 {
                        admission_wait: crate::execution::Deadline::from_timeout(
                            injected.clone(),
                            std::time::Duration::from_secs(5),
                        ),
                        provision_timeout: std::time::Duration::from_secs(5),
                    },
                )
                .await;
            assert!(matches!(result, Err(TaskRuntimeError::Identity)));
            reaper.drain().await;
            let state = state.lock().unwrap();
            assert!(state.stored.is_none());
            assert!(state.namespace_faults.is_empty());
            assert!(state.recovery_faults.is_empty());
            let patches: Vec<_> = state
                .requests
                .iter()
                .filter(|(method, _)| method == "PATCH")
                .collect();
            assert_eq!(patches.len(), 2);
            assert_eq!(patches[0].1["metadata"]["resourceVersion"], "1");
            assert_eq!(patches[1].1["metadata"]["resourceVersion"], "2");
            assert_eq!(
                state
                    .requests
                    .iter()
                    .filter(|(method, _)| method == "POST")
                    .count(),
                1
            );
            assert!(clock.0.elapsed() >= std::time::Duration::from_millis(700));
            assert!(clock.0.elapsed() < std::time::Duration::from_secs(60));
            let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
            assert_eq!(ledger.matches("\"kind\":\"Intent\"").count(), 1);
            assert!(ledger.contains("Released"));
        })
        .await;
}

#[tokio::test]
async fn confirmed_throttle_retries_same_intent_and_replays_custody() {
    let (client, state) = stateful_client(false);
    state.lock().unwrap().create_rejections.push_back(429);
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("throttled").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "throttled",
            execution: Some(&execution()),
            role: TaskRole::Verifier,
        })
        .unwrap();
    assert_eq!(
        provider.create(&open).await,
        Err(TaskRuntimeError::CreateThrottled)
    );
    assert!(provider.quarantined_executions().is_empty());
    let created = provider.create(&open).await.unwrap();
    assert_eq!(created.identity.generation, "exact-uid");
    let requests = state.lock().unwrap().requests.clone();
    let posts: Vec<_> = requests
        .iter()
        .filter(|(method, _)| method == "POST")
        .collect();
    assert_eq!(posts.len(), 2);
    assert_eq!(
        posts[0].1, posts[1].1,
        "same deterministic name, nonce and immutable manifest"
    );
    // No node or container ever started: cleanup must prove NeverScheduled.
    for _ in 0..3 {
        if provider.delete(&created.identity).await.unwrap().is_absent {
            break;
        }
    }
    assert!(state.lock().unwrap().stored.is_none());
    assert!(provider.quarantined_executions().is_empty());
    let root = provider.root.path().to_path_buf();
    let ledger = std::fs::read_to_string(root.join("task-custody.jsonl")).unwrap();
    assert_eq!(ledger.matches("\"kind\":\"Intent\"").count(), 1);
    assert_eq!(ledger.matches("\"kind\":\"CreateRetried\"").count(), 1);
    let TestProvider { inner, root } = provider;
    drop(inner);
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
        crate::kubernetes::frozen_clock::FrozenClock::new();
    let recovered = uninitialized_provider(stateful_client(false).0);
    recovered
        .initialize_run(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            &clock,
        )
        .await
        .unwrap();
    assert!(recovered.quarantined_executions().is_empty());
}

#[tokio::test(start_paused = true)]
async fn refused_create_with_failed_absence_read_is_recoverable() {
    for code in [400, 429] {
        let (client, state) = stateful_client(false);
        {
            let mut state = state.lock().unwrap();
            state.create_rejection = Some(code);
            state.recovery_faults.push_back(RecoveryFault::Transport);
        }
        let provider = provider(client.clone()).await;
        let spec = spec();
        let label = EnvLabel::new("refusal-recovery").unwrap();
        let open = provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "refusal-recovery",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        assert_eq!(
            provider.create(&open).await,
            Err(TaskRuntimeError::Uncertain)
        );
        let pending =
            std::fs::read_to_string(provider.root.path().join("task-custody.jsonl")).unwrap();
        assert!(pending.contains("CreateRefused"));
        assert!(
            !pending.contains("\"kind\":\"Rejected\""),
            "failed read cannot release custody"
        );
        let root = if code == 429 {
            let TestProvider { inner, root } = provider;
            drop(inner);
            let recovered = uninitialized_provider(client);
            let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = RecoveryClock::new();
            recovered
                .initialize_run(
                    &std::fs::File::open(root.path()).unwrap(),
                    root.path(),
                    &clock,
                )
                .await
                .unwrap();
            assert!(recovered.quarantined_executions().is_empty());
            root
        } else {
            assert!(provider.delete(&open.identity).await.unwrap().is_absent);
            assert!(provider.quarantined_executions().is_empty());
            provider.root
        };
        let state = state.lock().unwrap();
        assert_eq!(
            state
                .requests
                .iter()
                .filter(|(method, _)| method == "POST")
                .count(),
            1
        );
        assert!(state.stored.is_none());
        let ledger = std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
        assert!(ledger.contains("CreateRefused"));
        assert!(ledger.contains("Rejected"));
    }
}

#[tokio::test]
async fn permanent_create_refusals_release_only_after_confirmed_absence() {
    for code in [400, 401, 403, 404, 413, 422] {
        let (client, state) = stateful_client(false);
        state.lock().unwrap().create_rejection = Some(code);
        let provider = provider(client).await;
        let spec = spec();
        let label = EnvLabel::new("rejected").unwrap();
        let open = provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "refused",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        assert_eq!(
            provider.create(&open).await,
            Err(TaskRuntimeError::PermanentCreateRejection),
            "HTTP {code}"
        );
        assert!(provider.quarantined_executions().is_empty());
        let ledger =
            std::fs::read_to_string(provider.root.path().join("task-custody.jsonl")).unwrap();
        assert!(ledger.contains("Rejected"));
        assert!(ledger.contains(&format!("\"code\":{code}")));
        let state = state.lock().unwrap();
        assert!(state.stored.is_none());
        assert_eq!(
            state
                .requests
                .iter()
                .filter(|(method, _)| method == "POST")
                .count(),
            1
        );
        assert!(state.requests.iter().any(|(method, _)| method == "GET"));
    }
}

#[tokio::test]
async fn rejected_admission_mutation_keeps_exact_uid_cleanup_custody() {
    let (client, state) = stateful_client(false);
    state.lock().unwrap().mutate_admission = true;
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "mutated",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    assert_eq!(
        provider.create(&open).await,
        Err(TaskRuntimeError::Identity)
    );
    assert!(!provider.delete(&open.identity).await.unwrap().is_absent);
    assert!(!provider.delete(&open.identity).await.unwrap().is_absent);
    assert!(provider.delete(&open.identity).await.unwrap().is_absent);
    let state = state.lock().unwrap();
    let deletes: Vec<_> = state
        .requests
        .iter()
        .filter(|(method, _)| method == "DELETE")
        .collect();
    assert_eq!(deletes.len(), 1);
    assert_eq!(deletes[0].1["preconditions"]["uid"], "exact-uid");
}

#[tokio::test]
async fn disappearance_without_retained_termination_never_releases_custody() {
    let (client, state) = stateful_client(false);
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "lost",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let created = provider.create(&open).await.unwrap();
    state.lock().unwrap().stored = None;
    assert_eq!(
        provider.delete(&created.identity).await,
        Err(TaskRuntimeError::Uncertain)
    );
}

#[tokio::test]
async fn lifecycle_pins_uid_then_container_and_refuses_replacements() {
    let (client, state) = stateful_client(false);
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "agent",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let created = provider.create(&open).await.unwrap();
    assert_eq!(created.identity.generation, "exact-uid");
    assert!(!created.is_ready);
    assert!(!created.is_admitted);
    assert_eq!(created.identity.container_generation, None);
    state.lock().unwrap().stored.as_mut().unwrap().status = Some(PodStatus {
        phase: Some("Pending".into()),
        conditions: Some(vec![PodCondition {
            type_: "PodScheduled".into(),
            status: "True".into(),
            ..Default::default()
        }]),
        ..Default::default()
    });
    let scheduled = provider.inspect(&created.identity).await.unwrap();
    assert!(scheduled.is_admitted);
    assert!(!scheduled.is_ready);
    mark_ready(&state);
    let ready = provider.inspect(&created.identity).await.unwrap();
    assert!(ready.is_ready);
    assert_eq!(
        ready.identity.container_generation.as_deref(),
        Some("containerd://task-generation")
    );
    state
        .lock()
        .unwrap()
        .stored
        .as_mut()
        .unwrap()
        .status
        .as_mut()
        .unwrap()
        .container_statuses
        .as_mut()
        .unwrap()[0]
        .container_id = Some("containerd://replacement".into());
    assert_eq!(
        provider.inspect(&ready.identity).await.unwrap_err(),
        TaskRuntimeError::Identity
    );
    state.lock().unwrap().stored.as_mut().unwrap().metadata.uid = Some("replacement-pod".into());
    assert_eq!(
        provider.delete(&ready.identity).await.unwrap_err(),
        TaskRuntimeError::Identity
    );
    assert!(
        state
            .lock()
            .unwrap()
            .requests
            .iter()
            .all(|(method, _)| method != "DELETE")
    );
}

#[tokio::test]
async fn native_observations_accept_equivalent_quantities_not_changed_limits() {
    use k8s_openapi::apimachinery::pkg::api::resource::Quantity;
    let (client, state) = stateful_client(false);
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "canonical",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let created = provider.create(&open).await.unwrap();
    mark_ready(&state);
    {
        let mut state = state.lock().unwrap();
        let resources = state
            .stored
            .as_mut()
            .unwrap()
            .spec
            .as_mut()
            .unwrap()
            .containers[0]
            .resources
            .as_mut()
            .unwrap();
        for quantities in [&mut resources.limits, &mut resources.requests] {
            let quantities = quantities.as_mut().unwrap();
            quantities.insert("cpu".into(), Quantity("1.5".into()));
            quantities.insert("memory".into(), Quantity("1Mi".into()));
        }
    }
    let ready = provider.inspect(&created.identity).await.unwrap();
    assert!(ready.is_ready);
    state
        .lock()
        .unwrap()
        .stored
        .as_mut()
        .unwrap()
        .spec
        .as_mut()
        .unwrap()
        .containers[0]
        .resources
        .as_mut()
        .unwrap()
        .limits
        .as_mut()
        .unwrap()
        .insert("memory".into(), Quantity("2Mi".into()));
    assert_eq!(
        provider.inspect(&ready.identity).await.unwrap_err(),
        TaskRuntimeError::Identity
    );
}

#[tokio::test]
async fn cleanup_acknowledgment_is_not_absence_and_never_force_deletes() {
    let (client, state) = stateful_client(false);
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "verifier",
            execution: Some(&execution()),
            role: TaskRole::Verifier,
        })
        .unwrap();
    let created = provider.create(&open).await.unwrap();
    assert!(!provider.delete(&created.identity).await.unwrap().is_absent);
    assert!(
        state
            .lock()
            .unwrap()
            .stored
            .as_ref()
            .unwrap()
            .metadata
            .finalizers
            .as_ref()
            .unwrap()
            .iter()
            .any(|value| value == pod::CUSTODY_FINALIZER)
    );
    // Never-bound plus deleting qualifies never-started; only then remove our
    // finalizer, retain the proof, and require a subsequent absence observation.
    assert!(!provider.delete(&created.identity).await.unwrap().is_absent);
    assert!(provider.delete(&created.identity).await.unwrap().is_absent);
    let state = state.lock().unwrap();
    let deletes: Vec<_> = state
        .requests
        .iter()
        .filter(|(method, _)| method == "DELETE")
        .collect();
    assert_eq!(deletes.len(), 1);
    assert_eq!(deletes[0].1["preconditions"]["uid"], "exact-uid");
    assert!(deletes[0].1.get("gracePeriodSeconds").is_none());
}

#[tokio::test]
async fn ambiguous_create_is_never_replayed_and_reconciles_owned_intent() {
    let (client, state) = stateful_client(true);
    let provider = provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "ambiguous",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    assert!(provider.create(&open).await.is_err());
    assert!(provider.create(&open).await.is_err());
    assert_eq!(
        state
            .lock()
            .unwrap()
            .requests
            .iter()
            .filter(|(method, _)| method == "POST")
            .count(),
        1
    );
    let reconciled = provider.inspect(&open.identity).await.unwrap();
    assert_eq!(reconciled.identity.generation, "exact-uid");
    assert!(
        !provider
            .delete(&reconciled.identity)
            .await
            .unwrap()
            .is_absent
    );
}

#[tokio::test]
async fn dind_path_protections_distinguish_outer_staging_from_inner_service() {
    let (client, state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let topology = topology_request();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "dind-protections",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    // Before activation the bound identity is the outer DinD workload
    // container: the read-only helper mount, the nested daemon storage, and
    // the profile's generated compose overlay staging with its activation
    // observation file. The staged environment project directory is retained
    // task-authored content and is not mechanism-protected.
    let outer = provider.path_protections(&open.identity).unwrap();
    assert_eq!(
        outer.protected_subtrees,
        [
            std::path::PathBuf::from(pod::HELPER_DIRECTORY),
            std::path::PathBuf::from(pod::DIND_STORAGE_DIRECTORY),
            std::path::PathBuf::from(crate::model::wire::task::topology::DIND_COMPOSE_DIRECTORY),
        ]
    );
    assert_eq!(
        outer.protected_leaves,
        [std::path::PathBuf::from(
            crate::model::wire::task::topology::OBSERVATION_OUTPUT_PATH
        )]
    );
    assert!(outer.task_owned_mounts.is_empty());
    assert_eq!(
        outer.command_authority.as_deref(),
        Some(std::path::Path::new(pod::HELPER_PATH))
    );
    let created = provider.create(&open).await.unwrap();
    mark_ready(&state);
    let ready = provider.inspect(&created.identity).await.unwrap();
    // An authored bind of the outer rootfs aliases the outer mechanism-owned
    // paths into the inner service under the bind destination.
    let mut activation = service_activation();
    activation
        .mounts
        .push(crate::model::wire::task::topology::ServiceMount {
            source: "/".into(),
            destination: "/host".into(),
            is_writable: true,
        });
    let activated = provider
        .activate_service(&open, &ready.identity, &activation)
        .await
        .unwrap();
    // The activated inner service carries the read-only helper mount plus the
    // exact observed bind aliases of the outer protected paths (never all of
    // the alias destination), plus the retained topology's authored writable
    // mount targets of the selected main service.
    let inner = provider.path_protections(&activated.identity).unwrap();
    assert_eq!(
        inner.protected_subtrees,
        [
            std::path::PathBuf::from("/__aiperf_helper"),
            std::path::PathBuf::from("/host/__aiperf_helper"),
            std::path::PathBuf::from("/host/var/lib/docker"),
            std::path::PathBuf::from("/host/harbor/compose"),
        ]
    );
    assert_eq!(
        inner.protected_leaves,
        [std::path::PathBuf::from(
            "/host/tmp/aiperf-dind-service-activation.json"
        )]
    );
    assert_eq!(inner.task_owned_mounts, [std::path::PathBuf::from("/logs")]);
    assert_eq!(
        inner.command_authority.as_deref(),
        Some(std::path::Path::new(pod::HELPER_PATH))
    );
    // The outer inventory still answers for the outer identity after
    // activation; the bootstrap owner retains it.
    let outer_after = provider.path_protections(&ready.identity).unwrap();
    assert_eq!(outer_after, outer);
}

#[tokio::test]
async fn dind_recreate_re_resolves_through_compose_authority_and_journals_digests() {
    for previous_generation_absent in [false, true] {
        let (client, state) = stateful_client(false);
        let provider = dind_provider(client).await;
        let spec = spec();
        let label = EnvLabel::new("run").unwrap();
        let topology = topology_request();
        let open = provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: Some(&topology),
                spec: &spec,
                label: &label,
                task_id: "dind-recreate",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        let created = provider.create(&open).await.unwrap();
        mark_ready_with_cleanup_identity(&state);
        let outer = provider.inspect(&created.identity).await.unwrap();
        let activation = service_activation();
        let activated = provider
            .activate_service(&open, &outer.identity, &activation)
            .await
            .unwrap();
        let document = |id: &str, image: &str, image_id: &str, started_at: &str| {
            serde_json::to_string(&serde_json::json!({
            "Id": id,
            "Image": image_id,
            "RestartCount": 0,
            "Config": {"Image": image},
            "State": {"Running": true, "StartedAt": started_at},
            "Mounts": [
                {"Type": "bind", "Source": "/__aiperf_helper", "Destination": "/__aiperf_helper", "RW": false}
            ]
        }))
        .unwrap()
        };
        // A recreate (new container ID) re-resolved through the compose
        // project+service labels is followed: the activation and final identity
        // re-bind, and the transition records both generations and both resolved
        // digests (a tag move is recorded, never silent).
        let resolved_id = crate::kubernetes::dind::parse_resolved_container_id(
            format!("{}\n", "e".repeat(64)).as_bytes(),
        )
        .unwrap();
        let recreated = provider
            .readopt_recreated_activation(
                &activated.identity,
                &outer,
                &activation,
                &resolved_id,
                document(
                    &"e".repeat(64),
                    "registry.example/main:latest",
                    &format!("sha256:{}", "8".repeat(64)),
                    "2026-10-19T02:00:00Z",
                )
                .as_bytes(),
                previous_generation_absent,
            )
            .unwrap();
        assert!(recreated.is_ready);
        assert_eq!(
            recreated.identity.container_generation.as_deref(),
            Some("e".repeat(64).as_str())
        );
        assert_eq!(
            recreated.identity.image,
            format!("sha256:{}", "8".repeat(64))
        );
        let transition = recreated.recreate.expect("recreate transition evidence");
        assert_eq!(
            transition.previous_generation_retired,
            previous_generation_absent
        );
        assert_eq!(
            transition.previous_generation_absent,
            previous_generation_absent
        );
        assert_eq!(transition.previous_identity, activated.identity);
        assert_eq!(
            transition.previous_image_id,
            format!("sha256:{}", "9".repeat(64))
        );
        assert_eq!(
            transition.observed_image_id,
            format!("sha256:{}", "8".repeat(64))
        );
        // The re-bound activation drives context resolution for the new identity.
        let rebound = provider
            .command_context_base(&recreated.identity)
            .await
            .unwrap();
        assert_eq!(rebound.cwd, "/app");
        // A reference-level image change fails closed even under a valid
        // re-resolution.
        let current = provider.readopt_recreated_activation(
            &recreated.identity,
            &outer,
            &crate::model::wire::task::topology::ServiceActivation {
                container_id: "e".repeat(64),
                image_id: format!("sha256:{}", "8".repeat(64)),
                started_at: "2026-10-19T02:00:00Z".into(),
                restart_count: 0,
                ..activation.clone()
            },
            &"d".repeat(64),
            document(
                &"d".repeat(64),
                "registry.example/other:latest",
                &format!("sha256:{}", "7".repeat(64)),
                "2026-10-19T03:00:00Z",
            )
            .as_bytes(),
            previous_generation_absent,
        );
        assert!(matches!(current, Err(TaskRuntimeError::Identity)));
        assert!(matches!(
            provider.command_context_base(&activated.identity).await,
            Err(TaskRuntimeError::Identity)
        ));
        if !previous_generation_absent {
            let mut foreign = activated.identity.clone();
            foreign.image = format!("sha256:{}", "0".repeat(64));
            assert!(matches!(
                provider.delete(&foreign).await,
                Err(TaskRuntimeError::Identity)
            ));
            complete_observed_pod_cleanup(&provider, &activated.identity, &state).await;
        } else {
            complete_observed_pod_cleanup(&provider, &recreated.identity, &state).await;
        }
        assert!(
            provider
                .delete(&recreated.identity)
                .await
                .unwrap()
                .is_absent
        );
    }
}

#[tokio::test]
async fn dind_restart_rebinds_activation_and_only_recreates_fail_closed() {
    let (client, state) = stateful_client(false);
    let provider = dind_provider(client).await;
    let spec = spec();
    let label = EnvLabel::new("run").unwrap();
    let topology = topology_request();
    let open = provider
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: Some(&topology),
            spec: &spec,
            label: &label,
            task_id: "dind-restart",
            execution: Some(&execution()),
            role: TaskRole::Agent,
        })
        .unwrap();
    let created = provider.create(&open).await.unwrap();
    mark_ready(&state);
    let outer = provider.inspect(&created.identity).await.unwrap();
    let activation = service_activation();
    let activated = provider
        .activate_service(&open, &outer.identity, &activation)
        .await
        .unwrap();
    let document = |id: &str, running: bool, started_at: &str, restart_count: u64| {
        serde_json::to_string(&serde_json::json!({
            "Id": id,
            "Image": format!("sha256:{}", "9".repeat(64)),
            "RestartCount": restart_count,
            "Config": {"Image": "registry.example/main:latest"},
            "State": {"Running": running, "StartedAt": started_at},
            "Mounts": [
                {"Type": "bind", "Source": "/__aiperf_helper", "Destination": "/__aiperf_helper", "RW": false}
            ]
        }))
        .unwrap()
    };
    // A same-generation restart (also a dockerd restart inside DinD, which
    // keeps nested container IDs) re-binds the activation and reports the
    // transition for custody evidence.
    let followed = provider
        .revalidate_activation(
            &activated.identity,
            &outer,
            &activation,
            document(&"f".repeat(64), true, "2026-10-19T01:00:00Z", 1).as_bytes(),
        )
        .unwrap();
    assert!(followed.is_ready);
    assert_eq!(followed.identity, activated.identity);
    let transition = followed.restart.expect("followed transition evidence");
    assert_eq!(transition.previous_started_at, "2026-10-19T00:00:00Z");
    assert_eq!(transition.observed_started_at, "2026-10-19T01:00:00Z");
    assert_eq!(transition.previous_restart_count, 0);
    assert_eq!(transition.observed_restart_count, 1);
    // The rebound activation drives context resolution; a steady-state
    // revalidation emits no further transition.
    let rebound = provider
        .command_context_base(&activated.identity)
        .await
        .unwrap();
    assert_eq!(rebound.cwd, "/app");
    let steady = provider
        .revalidate_activation(
            &activated.identity,
            &outer,
            &crate::model::wire::task::topology::ServiceActivation {
                started_at: "2026-10-19T01:00:00Z".into(),
                restart_count: 1,
                ..activation.clone()
            },
            document(&"f".repeat(64), true, "2026-10-19T01:00:00Z", 1).as_bytes(),
        )
        .unwrap();
    assert_eq!(steady.restart, None);
    // A stopped mid-restart container is not ready but is not identity loss.
    let stopped = provider
        .revalidate_activation(
            &activated.identity,
            &outer,
            &crate::model::wire::task::topology::ServiceActivation {
                started_at: "2026-10-19T01:00:00Z".into(),
                restart_count: 1,
                ..activation.clone()
            },
            document(&"f".repeat(64), false, "2026-10-19T01:00:00Z", 1).as_bytes(),
        )
        .unwrap();
    assert!(!stopped.is_ready);
    assert_eq!(stopped.restart, None);
    // A changed container ID or mount set is a recreate and fails closed.
    let current = provider
        .revalidate_activation(
            &activated.identity,
            &outer,
            &crate::model::wire::task::topology::ServiceActivation {
                started_at: "2026-10-19T01:00:00Z".into(),
                restart_count: 1,
                ..activation.clone()
            },
            document(&"f".repeat(64), true, "2026-10-19T01:00:00Z", 1).as_bytes(),
        )
        .unwrap();
    assert!(current.is_ready);
    for doc in [
        document(&"e".repeat(64), true, "2026-10-19T01:00:00Z", 1),
        serde_json::to_string(&serde_json::json!({
            "Id": "f".repeat(64),
            "Image": format!("sha256:{}", "9".repeat(64)),
            "RestartCount": 1,
            "Config": {"Image": "registry.example/main:latest"},
            "State": {"Running": true, "StartedAt": "2026-10-19T01:00:00Z"},
            "Mounts": [
                {"Type": "bind", "Source": "/other", "Destination": "/__aiperf_helper", "RW": false}
            ]
        }))
        .unwrap(),
    ] {
        assert!(matches!(
            provider.revalidate_activation(
                &activated.identity,
                &outer,
                &crate::model::wire::task::topology::ServiceActivation {
                    started_at: "2026-10-19T01:00:00Z".into(),
                    restart_count: 1,
                    ..activation.clone()
                },
                doc.as_bytes(),
            ),
            Err(TaskRuntimeError::Identity)
        ));
    }
}
