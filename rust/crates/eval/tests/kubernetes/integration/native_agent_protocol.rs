// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in real-cluster AgentProtocol mechanism proof for the native Kubernetes
//! provider. This journey runs the original `KubernetesTaskMechanism` against a
//! real API server — never an API-fake substitute — and changes no production
//! capability: the mechanism predicate stays `false` until this capability is
//! qualified.
//!
//! Explicit prerequisites (environment, never ambient discovery):
//! - `AIPERF_EVAL_KUBE_NATIVE_KUBECONFIG`: path to the explicit kubeconfig.
//! - `AIPERF_EVAL_KUBE_NATIVE_CONTEXT`: exact context name within it.
//! - `AIPERF_EVAL_KUBE_NATIVE_NAMESPACE`: existing user workload namespace
//!   (never created implicitly; the proof creates and owns exactly one Pod).
//! - `AIPERF_EVAL_KUBE_NATIVE_PREPARED_IMAGES`: path to the prepared
//!   registry-images document (`crate::execution::task::image::registry`) holding
//!   verified metadata for both the fixture task image and the helper image.
//! - `AIPERF_EVAL_KUBE_NATIVE_IMAGE`: exact `repository@sha256:…` reference of
//!   the fixture task image in that document; the image needs `/bin/sh` and an
//!   existing `/` working directory.
//! - `AIPERF_EVAL_KUBE_NATIVE_HELPER`: exact reference of the helper init image
//!   in the same document.
//! - `AIPERF_EVAL_KUBE_NATIVE_HELPER_SHA256`: SHA-256 (64 lowercase hex, no
//!   prefix) of the static helper executable in that helper image.
//! - `AIPERF_EVAL_KUBE_NATIVE_IMAGE_PULL_SECRETS` (optional): comma-separated
//!   namespace-local Secret names; absent retains ServiceAccount defaults.
//!
//! These inputs (seven required, one optional) are test-only: they are read by
//! this ignored proof alone, are not CLI or configuration surface, and the
//! operator-protected local files they name (kubeconfig, prepared-images
//! document) are read by the trusted harness only — their contents never enter
//! task containers or task metadata.

use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::Duration,
};

use crate::execution::task::image::registry::PreparedRegistryImages;
use crate::execution::{
    Deadline,
    task_runtime::{
        EvalTaskFactory, HealthcheckTimeoutDisposition, HelperTransport, LocalBoxFuture,
        OpenTaskBudget, PreparedTaskOpen, TaskAdmissionRequest, TaskContextRequest, TaskMechanism,
        TaskMechanismSource,
    },
};
use crate::model::wire::image::HelperImageIdentity;
use crate::model::wire::task::protocol::CommandPurpose;
use crate::model::wire::task::runtime::CommandState;
use crate::model::wire::task::runtime::DeletionObservation;
use crate::model::wire::task::runtime::HelperMode;
use crate::model::wire::task::runtime::OwnedTaskIdentity;
use crate::model::wire::task::runtime::SettlementCause;
use crate::model::wire::task::runtime::TargetObservation;
use crate::model::wire::task::runtime::TaskPathProtections;
use crate::model::wire::task::runtime::TaskRole;
use crate::model::wire::task::runtime::TaskRuntimeError;
use crate::model::wire::task::topology::ServiceActivation;
use aiperf_core::clock::Clock;
use aiperf_workloads::agent::api::environment::{
    EnvLabel, EnvironmentOpenContext, EnvironmentReaper, ResolvedEnvironmentSpec,
};
use k8s_openapi::api::core::v1::Namespace;
use kube::{Api, Client};

use aiperf_eval::kubernetes::{
    KubernetesPreparedImage, KubernetesRunCustody, KubernetesTaskMechanismSource,
};

fn execution() -> crate::model::wire::task::runtime::TrialExecutionContext {
    crate::model::wire::task::runtime::TrialExecutionContext {
        profile: "model".into(),
        task: "fixture".into(),
        repetition_index: 0,
        trial: 0,
        generation: 0,
    }
}

fn required_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("native proof requires {name}"))
}

/// The ORIGINAL private custody directory is retained by default, including
/// owner drop, panic and cancellation. Never copy or relocate a pending journal.
/// Explicit local removal is permitted only after qualified release and a
/// successful proof; this test helper does not delete any provider resource.
struct RetainedProofRoot {
    path: PathBuf,
}

impl RetainedProofRoot {
    fn new() -> Self {
        let temporary = tempfile::Builder::new()
            .prefix("aiperf-kube-native-proof-")
            .tempdir()
            .expect("private original run root");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(temporary.path(), std::fs::Permissions::from_mode(0o700))
                .expect("protect original custody root");
        }
        Self {
            path: temporary.keep(),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn remove_after_qualified_release(
        &self,
        released: Result<bool, TaskRuntimeError>,
    ) -> std::io::Result<bool> {
        if !matches!(released, Ok(true)) {
            return Ok(false);
        }
        std::fs::remove_dir_all(&self.path)?;
        Ok(true)
    }
}

/// Deterministic filesystem-only failure control. The marker is synthetic, not
/// copied provider authority: unresolved/error observations and owner unwinding
/// must leave the same root and its bytes available for later exact recovery.
#[test]
fn unresolved_proof_custody_survives_error_and_owner_unwind() {
    let root = RetainedProofRoot::new();
    let original = root.path().to_owned();
    let marker = original.join("retention-control.jsonl");
    std::fs::write(&marker, b"synthetic unresolved custody\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&original).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }
    let panic = std::panic::catch_unwind(move || {
        assert!(!root.remove_after_qualified_release(Ok(false)).unwrap());
        assert!(
            !root
                .remove_after_qualified_release(Err(TaskRuntimeError::Uncertain))
                .unwrap()
        );
        panic!("injected proof failure drops the original owner");
    });
    assert!(panic.is_err());
    assert_eq!(
        std::fs::read(&marker).unwrap(),
        b"synthetic unresolved custody\n"
    );
    // Only this synthetic control's known root is removed, never a real journal.
    std::fs::remove_dir_all(&original).unwrap();
    let released = RetainedProofRoot::new();
    assert!(released.remove_after_qualified_release(Ok(true)).unwrap());
    assert!(!released.path().exists());
}

/// TESTONLY qualification wrapper: delegates every effect to the real
/// mechanism and flips only the interactive-admission predicate for this
/// measured proof. Production admission stays false; this type is private to
/// this test module and is never constructed by product code.
struct NativeInteractiveMechanism {
    inner: Rc<dyn TaskMechanism>,
}

impl TaskMechanism for NativeInteractiveMechanism {
    fn supports_agent_protocol(&self) -> bool {
        true
    }
    fn healthcheck_timeout_disposition(&self) -> HealthcheckTimeoutDisposition {
        self.inner.healthcheck_timeout_disposition()
    }
    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        self.inner.path_protections(target)
    }
    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        self.inner.admit(request)
    }
    fn retire_preparation(
        &self,
        retirement: crate::execution::task_runtime::TaskPreparationRetirement,
    ) -> Result<(), TaskRuntimeError> {
        self.inner.retire_preparation(retirement)
    }
    fn startup_plan(
        &self,
        open: &PreparedTaskOpen,
    ) -> Result<Option<crate::model::wire::task::topology::TaskStartupPlan>, TaskRuntimeError> {
        self.inner.startup_plan(open)
    }
    fn activate_service<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
        outer: &'a OwnedTaskIdentity,
        observed: &'a ServiceActivation,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.inner.activate_service(open, outer, observed)
    }
    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.inner.create(open)
    }
    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.inner.inspect(target)
    }
    fn command_context_base<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        self.inner.command_context_base(target)
    }
    fn baseline_context<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        self.inner.baseline_context(target)
    }
    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        self.inner.open_helper_stream(target, mode)
    }
    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        self.inner.delete(target)
    }
}

/// Bounded read of retained raw child stdout; empty bytes are a protocol
/// failure here because the proof expects the echoed payload.
async fn required_stdout(
    session: &mut crate::execution::task_runtime::TaskCommandSession,
    remaining: Duration,
) -> Result<Vec<u8>, TaskRuntimeError> {
    let bytes = session.read_stdout(remaining).await?;
    if bytes.is_empty() {
        return Err(TaskRuntimeError::Protocol);
    }
    Ok(bytes)
}

/// Real-cluster half-close → retained-transport → exit/settlement → identity →
/// exact-cleanup journey over the original Kubernetes mechanism: one owned Pod,
/// framed helper exec over the pinned Pod generation, interactive stdin through
/// the runtime-owned protocol record, and qualified release proven through the
/// provider custody snapshot. A foreign or recycled resource is never adopted
/// or removed: every effect addresses the generation pinned at admission.
#[tokio::test(flavor = "current_thread")]
#[ignore = "native cluster proof; requires approved Kubernetes access and AIPERF_EVAL_KUBE_NATIVE_* inputs"]
async fn native_agent_protocol_half_close_and_settlement() {
    let kubeconfig_path = required_env("AIPERF_EVAL_KUBE_NATIVE_KUBECONFIG");
    let context = required_env("AIPERF_EVAL_KUBE_NATIVE_CONTEXT");
    let namespace = required_env("AIPERF_EVAL_KUBE_NATIVE_NAMESPACE");
    let prepared_path = required_env("AIPERF_EVAL_KUBE_NATIVE_PREPARED_IMAGES");
    let task_reference = required_env("AIPERF_EVAL_KUBE_NATIVE_IMAGE");
    let helper_reference = required_env("AIPERF_EVAL_KUBE_NATIVE_HELPER");
    let helper_sha256 = required_env("AIPERF_EVAL_KUBE_NATIVE_HELPER_SHA256");
    let pull_secrets: Vec<String> = std::env::var("AIPERF_EVAL_KUBE_NATIVE_IMAGE_PULL_SECRETS")
        .unwrap_or_default()
        .split(',')
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect();

    // Established image input: the prepared registry-images document, exactly
    // as foreground provider selection consumes it.
    let document_bytes = std::fs::read(Path::new(&prepared_path)).expect("readable document");
    let document = PreparedRegistryImages::from_slice(&document_bytes).expect("valid document");
    let (task_identity, task_manifest, task_config) = document
        .image_metadata()
        .find(|(identity, _, _)| identity.image_reference() == task_reference)
        .expect("fixture task image must be an exact prepared entry");
    let task_image = KubernetesPreparedImage::from_verified_metadata(
        task_identity.clone(),
        task_manifest.as_bytes(),
        task_config.as_bytes(),
    )
    .expect("verified fixture task image");
    let (helper_identity, _, _) = document
        .image_metadata()
        .find(|(identity, _, _)| identity.image_reference() == helper_reference)
        .expect("helper image must be an exact prepared entry");
    let helper = HelperImageIdentity {
        image: helper_identity.clone(),
        binary_sha256: helper_sha256,
    };

    // Retain and report the protected ORIGINAL root before any cluster effect.
    // Any later panic/timeout leaves recovery at this exact writer path.
    let root = RetainedProofRoot::new();
    eprintln!(
        "native-agent-protocol-original-run-root={}",
        root.path().display()
    );
    let kubeconfig =
        kube::config::Kubeconfig::read_from(Path::new(&kubeconfig_path)).expect("kubeconfig");
    let options = kube::config::KubeConfigOptions {
        context: Some(context.clone()),
        ..Default::default()
    };
    let config = kube::Config::from_custom_kubeconfig(kubeconfig, &options)
        .await
        .expect("explicit context resolution");
    let probe = Client::try_from(config.clone()).expect("probe client");
    let observed: Namespace = Api::<Namespace>::all(probe)
        .get(&namespace)
        .await
        .expect("namespace observation");
    let namespace_uid = observed
        .metadata
        .uid
        .filter(|uid| !uid.is_empty())
        .expect("existing namespace has a UID");

    let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
    let directory = std::fs::File::open(root.path()).expect("run directory");
    let custody = Arc::new(
        KubernetesRunCustody::for_fresh_run(config, namespace.clone(), namespace_uid.clone())
            .expect("fresh run custody"),
    );
    custody
        .initialize_run(&directory, root.path(), &clock)
        .await
        .expect("run custody initialization");
    let source = KubernetesTaskMechanismSource::for_run(
        custody.clone(),
        context.clone(),
        helper,
        vec![task_image],
        None,
    )
    .expect("task mechanism source");
    let source = if pull_secrets.is_empty() {
        source
    } else {
        source
            .with_image_pull_secrets(pull_secrets)
            .expect("valid pull secret names")
    };
    let label = EnvLabel::new(format!(
        "native-agent-protocol-{}",
        uuid::Uuid::new_v4().simple()
    ))
    .unwrap();
    eprintln!(
        "native-agent-protocol-label={} namespace={namespace}",
        label.as_str()
    );
    let spec = ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: task_reference.clone(),
        workdir: "/".into(),
        environment: Default::default(),
        secret_environment: Default::default(),
        network_lease: "unrestricted".into(),
        user: None,
        cpus: None,
        memory_bytes: None,
        workspace: None,
    };
    tokio::task::LocalSet::new().run_until(async {
        let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
        let proof_reaper = reaper.clone();
        let mut proof = tokio::task::spawn_local(async move {
            let raw = source.build("native-agent-protocol", &clock).unwrap();
            // The production predicate is untouched: this measured proof is the
            // only qualification path, and it has not run in product admission.
            assert!(!raw.supports_agent_protocol());
            let mechanism = Rc::new(NativeInteractiveMechanism { inner: raw });
            let factory = EvalTaskFactory::new(mechanism);
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "native-agent-protocol",
                    execution: Some(&execution()),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &proof_reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(600),
                    )),
                )
                .await
                .unwrap();
            let identity = opened.task.identity().clone();
            // The exact admitted provider identity is pinned before any command:
            // owned Pod name and UID generation in the pinned namespace binding.
            assert_eq!(identity.backend, "kubernetes");
            assert_eq!(
                identity.site,
                format!("{context}/{namespace}@{namespace_uid}")
            );
            assert!(!identity.generation.is_empty());
            assert!(identity.container_generation.is_some());
            eprintln!(
                "native-agent-protocol-opened-resource={} generation={}",
                identity.resource, identity.generation
            );
            opened.task.activate_agent(None).unwrap();
            for hold_after_eof in [false, true] {
                let script = if hold_after_eof {
                    "printf separate-stderr >&2; cat; printf '\\neof-observed\\n'; exec sleep 30"
                } else {
                    "printf separate-stderr >&2; exec cat"
                };
                let mut command = opened
                    .task
                    .command(
                        CommandPurpose::Agent,
                        vec!["/bin/sh".into(), "-c".into(), script.into()],
                    )
                    .unwrap();
                command.lifetime = Some(Duration::from_secs(30));
                let admission = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
                let mut session = opened
                    .task
                    .start_agent_protocol(command, &admission)
                    .await
                    .unwrap();
                let payload = b"native\0\xffinteractive";
                for chunk in payload.chunks(3) {
                    session.write_stdin(chunk, Duration::from_secs(5)).await.unwrap();
                }
                let mut stdout = Vec::new();
                while stdout.len() < payload.len() {
                    stdout
                        .extend(required_stdout(&mut session, Duration::from_secs(5)).await.unwrap());
                }
                assert_eq!(stdout, payload);
                let command_id = session.command_id().to_owned();
                drop(session);
                assert!(opened.task.has_live_command());
                let mut session = opened.task.active_session().unwrap();
                assert_eq!(session.command_id(), command_id);
                // Half-close: explicit one-shot EOF through the original writer;
                // the transport (and its websocket) stays retained for output
                // and settlement — never closed by local stdin EOF.
                session.close_stdin(Duration::from_secs(5)).await.unwrap();
                assert!(matches!(
                    session.write_stdin(b"late", Duration::from_secs(1)).await,
                    Err(TaskRuntimeError::Admission)
                ));
                let settlement = if hold_after_eof {
                    while !stdout.ends_with(b"\neof-observed\n") {
                        stdout.extend(
                            required_stdout(&mut session, Duration::from_secs(5)).await.unwrap(),
                        );
                    }
                    // EOF is not exit: a child holding after EOF is still live.
                    assert!(matches!(
                        session.wait_terminal(Duration::ZERO).await,
                        Err(TaskRuntimeError::Deadline)
                    ));
                    assert!(opened.task.has_live_command());
                    session.settle(Duration::from_secs(10)).await.unwrap()
                } else {
                    session.wait_terminal(Duration::from_secs(10)).await.unwrap()
                };
                let settlement = opened
                    .task
                    .validate_agent_protocol_settlement(settlement)
                    .await
                    .unwrap();
                assert_eq!(settlement.command_id(), command_id);
                assert_eq!(settlement.identity(), &opened.task.identity());
                if hold_after_eof {
                    assert!(matches!(
                        settlement.state(),
                        CommandState::Settled {
                            cause: SettlementCause::Cancelled,
                            ..
                        }
                    ));
                } else {
                    assert_eq!(
                        settlement.state(),
                        crate::model::wire::task::runtime::CommandState::Exited { exit_code: 0 }
                    );
                }
                assert_eq!(
                    session.observe(Duration::ZERO).await.unwrap().stderr,
                    b"separate-stderr"
                );
            }
            opened
                .task
                .quiesce_agent(&Deadline::from_timeout(clock.clone(), Duration::from_secs(10)))
                .await
                .unwrap();
            opened.guard.close().await.unwrap();
            eprintln!(
                "native-agent-protocol-closed-resource={} generation={}",
                identity.resource, identity.generation
            );
            // Exact owned cleanup: the provider custody snapshot shows this
            // run's Pod released, pinned to the admitted UID generation.
            let snapshot = source.custody_snapshot().await.unwrap();
            let entry = snapshot
                .resources
                .iter()
                .find(|entry| entry.intent_name == identity.resource)
                .expect("owned pod custody entry");
            assert_eq!(entry.uid.as_deref(), Some(identity.generation.as_str()));
            assert!(entry.released, "owned pod must see qualified release");
        });
        let joined = tokio::time::timeout(Duration::from_secs(900), &mut proof).await;
        let timed_out = joined.is_err();
        let result = match joined {
            Ok(result) => result,
            Err(_) => {
                proof.abort();
                proof.await
            }
        };
        reaper.drain().await;
        // Snapshot/report outside the fallible proof, after abort/join/drain.
        // API failure or a second timeout cannot make journal retention depend
        // on successfully collecting more evidence: root has no Drop cleanup.
        let released = match tokio::time::timeout(Duration::from_secs(30), custody.snapshot()).await {
            Ok(Ok(snapshot)) => snapshot.is_fully_released(),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(TaskRuntimeError::Deadline),
        };
        eprintln!(
            "native-agent-protocol-qualified-release={released:?} original-run-root={}",
            root.path().display()
        );
        assert_eq!(reaper.leaked_environments(), 0);
        assert!(
            !timed_out,
            "whole cluster proof expired after guard unwinding and reaper drain"
        );
        result.unwrap();
        // Preserve ALL failure-path journals, even if remote cleanup happened
        // to finish. Remove only after successful proof AND qualified release.
        assert!(
            root.remove_after_qualified_release(released).expect("remove released proof root"),
            "qualified release unavailable; original custody retained at {}",
            root.path().display()
        );
    })
    .await;
}
