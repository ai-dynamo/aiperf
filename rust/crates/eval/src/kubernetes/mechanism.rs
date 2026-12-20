// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local prepared Pod custody and the shared task mechanism adapter.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, Mutex},
};

use crate::execution::task_runtime::{
    HealthcheckTimeoutDisposition, HelperTransport, LocalBoxFuture, PreparedTaskOpen,
    TaskAdmissionRequest, TaskContextRequest, TaskMechanism, TaskMechanismSource,
};
use crate::model::wire::image::HelperImageIdentity;
use crate::model::wire::task::runtime::DeletionObservation;
use crate::model::wire::task::runtime::HelperMode;
use crate::model::wire::task::runtime::OwnedTaskIdentity;
use crate::model::wire::task::runtime::TargetObservation;
use crate::model::wire::task::runtime::TaskPathProtections;
use crate::model::wire::task::runtime::TaskRole;
use crate::model::wire::task::runtime::TaskRuntimeError;
use crate::model::wire::task::topology::ComposeMainSource;
use crate::model::wire::task::topology::DIND_COMPOSE_DIRECTORY;
use crate::model::wire::task::topology::HarborComposeTopology;
use crate::model::wire::task::topology::MAIN_SERVICE_NAME;
use crate::model::wire::task::topology::OBSERVATION_OUTPUT_PATH;
use crate::model::wire::task::topology::ServiceActivation;
use crate::model::wire::task::topology::ServiceMount;
use crate::model::wire::task::topology::TaskStartupPlan;
use crate::model::wire::task::topology::build_dind_startup_plan;
use aiperf_core::clock::Clock;
use k8s_openapi::{
    api::core::v1::{Pod, ResourceRequirements},
    apimachinery::pkg::api::resource::Quantity,
};
use kube::{Api, Client};
use sha2::{Digest, Sha256};

#[cfg(test)]
#[path = "mechanism_custody_tests.rs"]
mod custody_tests;

use crate::kubernetes::{
    KubernetesPreparedImage, KubernetesTaskError, api_error,
    custody::{self, Binding, Intent, RunCustody, SharedCustody},
    dind,
    pod::{self, PodPlan, PodProfile, PodRequest},
    transport,
};

/// Immutable CLI-resolved provider inputs, safe to share before worker creation.
/// This does not discover kubeconfig contexts or fall back to ambient auth.
#[derive(Clone)]
pub struct KubernetesTaskMechanismSource {
    context: String,
    helper: HelperImageIdentity,
    images: Vec<KubernetesPreparedImage>,
    image_pull_secrets: Vec<String>,
    /// Admitted digest-pinned DinD image (verified manifest/config) for the
    /// privileged Harbor Compose profile. Absent: any Compose topology is
    /// refused at admission, never silently flattened to a single container.
    dind: Option<KubernetesPreparedImage>,
    custody: Arc<KubernetesRunCustody>,
}

#[derive(Clone)]
enum ClientSource {
    Config(Box<kube::Config>),
    Factory {
        endpoint: String,
        build: Arc<dyn Fn() -> Result<Client, TaskRuntimeError> + Send + Sync>,
    },
    Injected(Client),
}

/// Run custody retained independently of input acquisition and prepared images.
/// Dropping preparation or a worker never substitutes an empty cleanup snapshot.
pub struct KubernetesRunCustody {
    connection: ClientSource,
    namespace: String,
    endpoint_fingerprint: String,
    expected_namespace_uid: Option<String>,
    state: SharedCustody,
}

impl KubernetesRunCustody {
    /// Bind a fresh controller run to its admitted namespace before image preparation.
    pub fn for_fresh_run(
        config: kube::Config,
        namespace: String,
        expected_namespace_uid: String,
    ) -> Result<Self, KubernetesTaskError> {
        let endpoint = config.cluster_url.to_string();
        Self::fresh(
            ClientSource::Config(Box::new(config)),
            &endpoint,
            namespace,
            expected_namespace_uid,
        )
    }

    /// Inject an explicit runtime-bound client with the same fresh namespace pin.
    /// The caller retains that client's originating runtime through all effects.
    pub fn for_fresh_client(
        client: Client,
        context: &str,
        namespace: String,
        expected_namespace_uid: String,
    ) -> Result<Self, KubernetesTaskError> {
        if context.is_empty() || context.len() > 256 || context.chars().any(char::is_control) {
            return Err(KubernetesTaskError::Ownership);
        }
        Self::fresh(
            ClientSource::Injected(client),
            &format!("injected:{context}"),
            namespace,
            expected_namespace_uid,
        )
    }

    fn fresh(
        connection: ClientSource,
        endpoint: &str,
        namespace: String,
        expected_namespace_uid: String,
    ) -> Result<Self, KubernetesTaskError> {
        pod::validate_namespace(&namespace)?;
        if expected_namespace_uid.is_empty() || expected_namespace_uid.chars().any(char::is_control)
        {
            return Err(KubernetesTaskError::Ownership);
        }
        Ok(Self {
            connection,
            namespace,
            endpoint_fingerprint: format!("{:x}", Sha256::digest(endpoint.as_bytes())),
            expected_namespace_uid: Some(expected_namespace_uid),
            state: Arc::new(Mutex::new(None)),
        })
    }

    fn client(&self) -> Result<Client, TaskRuntimeError> {
        match &self.connection {
            ClientSource::Config(config) => {
                Client::try_from((**config).clone()).map_err(|_| TaskRuntimeError::Admission)
            }
            ClientSource::Factory { build, .. } => build(),
            ClientSource::Injected(client) => Ok(client.clone()),
        }
    }

    /// Initialize or resume this same root without holding state across API awaits.
    pub async fn initialize_run(
        &self,
        run_directory: &std::fs::File,
        run_root: &Path,
        clock: &Rc<dyn Clock>,
    ) -> Result<(), TaskRuntimeError> {
        let run_root = std::path::absolute(run_root).map_err(|_| TaskRuntimeError::Admission)?;
        let client = self.client()?;
        let namespace_uid = custody::namespace_uid(client.clone(), &self.namespace).await?;
        if self
            .expected_namespace_uid
            .as_ref()
            .is_some_and(|uid| uid != &namespace_uid)
        {
            return Err(TaskRuntimeError::Identity);
        }
        let binding = Binding {
            endpoint_fingerprint: self.endpoint_fingerprint.clone(),
            namespace: self.namespace.clone(),
            namespace_uid,
        };
        {
            let mut state = self.state.lock().map_err(|_| TaskRuntimeError::Uncertain)?;
            if let Some(existing) = state.as_mut() {
                if existing.root != run_root
                    || existing.binding != binding
                    || !existing.matches_directory(run_directory)?
                {
                    return Err(TaskRuntimeError::Identity);
                }
                if existing.is_ready {
                    return Ok(());
                }
            } else {
                // A pinned fresh controller can never replay a preexisting file,
                // including the remnants of a failed Binding append or sync.
                *state = Some(if self.expected_namespace_uid.is_some() {
                    RunCustody::create_new(run_directory, &run_root, binding)?
                } else {
                    RunCustody::open(run_directory, &run_root, binding)?
                });
            }
        }
        custody::reconcile(client, &self.state, clock).await?;
        custody::with(&self.state, RunCustody::activate)
    }

    /// Recheck namespace identity and seal the actual retained committed prefix.
    pub async fn snapshot(
        &self,
    ) -> Result<crate::kubernetes::evidence::KubernetesCustodySnapshot, TaskRuntimeError> {
        custody::check_namespace(self.client()?, &self.state).await?;
        custody::with(&self.state, RunCustody::snapshot)
    }
}

impl fmt::Debug for KubernetesTaskMechanismSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KubernetesTaskMechanismSource")
            .field("context", &self.context)
            .field("namespace", &self.custody.namespace)
            .field("images", &self.images.len())
            .finish_non_exhaustive()
    }
}

impl KubernetesTaskMechanismSource {
    /// Retain resolved config without starting a runtime-bound client. Each worker
    /// constructs its client in `build`, on that worker's active Tokio runtime.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_config(
        config: kube::Config,
        context: String,
        namespace: String,
        helper: HelperImageIdentity,
        images: Vec<KubernetesPreparedImage>,
        dind: Option<KubernetesPreparedImage>,
    ) -> Result<Self, KubernetesTaskError> {
        Self::prepare(
            ClientSource::Config(Box::new(config)),
            context,
            namespace,
            helper,
            images,
            dind,
        )
    }

    /// Defer client creation to each worker's runtime while retaining the
    /// admitted endpoint identity. The composition root supplies provider
    /// supervision without making this crate own kubeconfig or process policy.
    pub fn from_client_factory(
        endpoint: String,
        build: impl Fn() -> Result<Client, TaskRuntimeError> + Send + Sync + 'static,
        context: String,
        namespace: String,
        helper: HelperImageIdentity,
        images: Vec<KubernetesPreparedImage>,
        dind: Option<KubernetesPreparedImage>,
    ) -> Result<Self, KubernetesTaskError> {
        Self::prepare(
            ClientSource::Factory {
                endpoint,
                build: Arc::new(build),
            },
            context,
            namespace,
            helper,
            images,
            dind,
        )
    }

    /// Inject an already runtime-bound client, primarily for native API fixtures.
    /// The caller must keep that client's originating runtime alive.
    pub fn from_client(
        client: Client,
        context: String,
        namespace: String,
        helper: HelperImageIdentity,
        images: Vec<KubernetesPreparedImage>,
        dind: Option<KubernetesPreparedImage>,
    ) -> Result<Self, KubernetesTaskError> {
        Self::prepare(
            ClientSource::Injected(client),
            context,
            namespace,
            helper,
            images,
            dind,
        )
    }

    fn prepare(
        connection: ClientSource,
        context: String,
        namespace: String,
        helper: HelperImageIdentity,
        images: Vec<KubernetesPreparedImage>,
        dind: Option<KubernetesPreparedImage>,
    ) -> Result<Self, KubernetesTaskError> {
        let cluster = match &connection {
            ClientSource::Config(config) => config.cluster_url.to_string(),
            ClientSource::Factory { endpoint, .. } => endpoint.clone(),
            ClientSource::Injected(_) => format!("injected:{context}"),
        };
        pod::validate_namespace(&namespace)?;
        Self::for_run(
            Arc::new(KubernetesRunCustody {
                connection,
                namespace,
                endpoint_fingerprint: format!("{:x}", Sha256::digest(cluster.as_bytes())),
                expected_namespace_uid: None,
                state: Arc::new(Mutex::new(None)),
            }),
            context,
            helper,
            images,
            dind,
        )
    }

    /// Attach prepared image metadata to the controller's existing custody owner.
    pub fn for_run(
        custody: Arc<KubernetesRunCustody>,
        context: String,
        helper: HelperImageIdentity,
        images: Vec<KubernetesPreparedImage>,
        dind: Option<KubernetesPreparedImage>,
    ) -> Result<Self, KubernetesTaskError> {
        if context.is_empty() || context.len() > 256 || context.chars().any(char::is_control) {
            return Err(KubernetesTaskError::Admission(
                "explicit client context is required".into(),
            ));
        }
        helper
            .validate()
            .map_err(|_| KubernetesTaskError::Admission("invalid helper identity".into()))?;
        for image in &images {
            image
                .identity
                .validate()
                .map_err(|_| KubernetesTaskError::Admission("invalid registry identity".into()))?;
            // Image pools also contain inner DinD services. Native task/helper
            // equality belongs to ordinary PodPlan admission, not this mixed
            // metadata pool; inner execution retains its own declared platform.
        }
        if let Some(dind) = &dind {
            dind.identity.validate().map_err(|_| {
                KubernetesTaskError::Admission("invalid dind image identity".into())
            })?;
            validate_platform(&dind.identity.platform, &helper.image.platform)?;
        }
        let mut refs = std::collections::BTreeSet::new();
        // A topology-only corpus has no pre-prepared task images; without the
        // admitted DinD profile there is nothing to admit at all.
        if (images.is_empty() && dind.is_none())
            || images
                .iter()
                .any(|image| !refs.insert(image.identity.image_reference()))
        {
            return Err(KubernetesTaskError::Admission(
                "registry identities must be nonempty and unique".into(),
            ));
        }
        Ok(Self {
            context,
            helper,
            images,
            image_pull_secrets: Vec::new(),
            dind,
            custody,
        })
    }

    /// Select namespace-local kubelet pull credentials without exposing their bytes.
    pub fn with_image_pull_secrets(
        mut self,
        names: Vec<String>,
    ) -> Result<Self, KubernetesTaskError> {
        if !crate::model::wire::image::image_pull_secrets_are_valid(&names) {
            return Err(KubernetesTaskError::Admission(
                "image pull secrets must be unique namespace-local Secret names".into(),
            ));
        }
        self.image_pull_secrets = names;
        Ok(self)
    }

    /// Complete qualified custody from current replayed state and the same locked
    /// committed prefix. Unlike scheduler quarantine, errors never become empty.
    pub async fn custody_snapshot(
        &self,
    ) -> Result<crate::kubernetes::evidence::KubernetesCustodySnapshot, TaskRuntimeError> {
        self.custody.snapshot().await
    }

    fn client(&self) -> Result<Client, TaskRuntimeError> {
        self.custody.client()
    }
}

impl TaskMechanismSource for KubernetesTaskMechanismSource {
    fn ordinary_runtime_facts(
        &self,
    ) -> Result<crate::model::wire::task::runtime::TaskMechanismFacts, TaskRuntimeError> {
        use crate::model::wire::task::runtime::{
            TaskBackendClass, TaskMechanismBackend, TaskMechanismFacts, TaskStartupDisclosure,
        };

        Ok(TaskMechanismFacts {
            backend: TaskMechanismBackend::Container(TaskBackendClass::Kubernetes),
            helper_protocol_version: crate::model::wire::task::protocol::VERSION,
            supports_agent_protocol: false,
            startup: Some(TaskStartupDisclosure::kubernetes()),
        })
    }

    fn initialize_run<'a>(
        &'a self,
        run_directory: &'a std::fs::File,
        run_root: &'a Path,
        clock: &'a Rc<dyn Clock>,
    ) -> LocalBoxFuture<'a, Result<(), TaskRuntimeError>> {
        Box::pin(self.custody.initialize_run(run_directory, run_root, clock))
    }

    fn quarantined_executions(
        &self,
    ) -> Vec<crate::model::wire::task::runtime::TrialExecutionContext> {
        custody::with(&self.custody.state, |state| Ok(state.quarantined.clone()))
            .unwrap_or_default()
    }

    fn build(
        &self,
        _worker_id: &str,
        _clock: &Rc<dyn Clock>,
    ) -> Result<Rc<dyn TaskMechanism>, TaskRuntimeError> {
        tokio::runtime::Handle::try_current().map_err(|_| TaskRuntimeError::Admission)?;
        custody::with(&self.custody.state, |state| {
            if state.is_ready {
                Ok(())
            } else {
                Err(TaskRuntimeError::Uncertain)
            }
        })?;
        let client = self.client()?;
        Ok(Rc::new(KubernetesTaskMechanism {
            source: self.clone(),
            client,
            prepared: RefCell::new(BTreeMap::new()),
        }))
    }
}

/// Native effect-only Pod mechanism. The shared runtime owns clocks and waits.
pub struct KubernetesTaskMechanism {
    source: KubernetesTaskMechanismSource,
    client: Client,
    prepared: RefCell<BTreeMap<String, Rc<Preparation>>>,
}

struct Preparation {
    identity: OwnedTaskIdentity,
    plan: PodPlan,
    intent: Intent,
    is_create_sent: Cell<bool>,
    uid: RefCell<Option<String>>,
    container_generation: RefCell<Option<String>>,
    /// Retained DinD Compose topology state; `None` for the ordinary profile.
    dind: Option<DindPreparation>,
}

/// DinD profile admission state: the validated topology plus the observed
/// main-service activation pinned after bootstrap. The activation is re-bound
/// in place on a followed restart (same container ID and mounts, moved start
/// generation); its start generation fields track the latest revalidation.
struct DindPreparation {
    topology: HarborComposeTopology,
    /// Resolved public startup environment (authored values only).
    startup_environment: BTreeMap<String, String>,
    /// Authored resource values for the generated reservations overlay.
    cpus: Option<aiperf_core::host_probe::cpu::CpuLimit>,
    memory_bytes: Option<u64>,
    activation: RefCell<Option<ServiceActivation>>,
    final_identity: RefCell<Option<OwnedTaskIdentity>>,
    /// Exact superseded identities retained only for original-Pod cleanup.
    cleanup_predecessors: RefCell<Vec<OwnedTaskIdentity>>,
}

impl KubernetesTaskMechanism {
    /// Create a worker-local provider from CLI-resolved inputs.
    pub fn new(
        client: Client,
        context: String,
        namespace: String,
        helper: HelperImageIdentity,
        images: Vec<KubernetesPreparedImage>,
        dind: Option<KubernetesPreparedImage>,
    ) -> Result<Self, KubernetesTaskError> {
        Ok(Self {
            source: KubernetesTaskMechanismSource::from_client(
                client.clone(),
                context,
                namespace,
                helper,
                images,
                dind,
            )?,
            client,
            prepared: RefCell::new(BTreeMap::new()),
        })
    }

    /// Initialize exact run custody before this mechanism may create resources.
    pub async fn initialize_run(
        &self,
        directory: &std::fs::File,
        root: &Path,
        clock: &Rc<dyn Clock>,
    ) -> Result<(), TaskRuntimeError> {
        self.source.initialize_run(directory, root, clock).await
    }

    /// Exact prior executions still fenced after run initialization.
    #[cfg(any(test, feature = "test-util"))]
    pub fn quarantined_executions(
        &self,
    ) -> Vec<crate::model::wire::task::runtime::TrialExecutionContext> {
        self.source.quarantined_executions()
    }

    fn pods(&self) -> Api<Pod> {
        Api::namespaced(self.client.clone(), &self.source.custody.namespace)
    }

    /// Revalidate the retained DinD service activation against a fresh
    /// nested-container inspect probe, following a same-generation restart:
    /// an unchanged container ID and bind-mount set with a moved start
    /// generation re-binds the retained activation and returns the transition
    /// evidence for custody recording (Harbor by-name exec parity, including
    /// a dockerd restart inside DinD, which brings nested containers back
    /// with the same IDs). A changed container ID is a recreate, followed by
    /// `readopt_recreated_activation` through compose project+service
    /// re-resolution; a restart never changes the image.
    pub(crate) fn revalidate_activation(
        &self,
        target: &OwnedTaskIdentity,
        outer: &TargetObservation,
        activation: &crate::model::wire::task::topology::ServiceActivation,
        inspect_stdout: &[u8],
    ) -> Result<TargetObservation, TaskRuntimeError> {
        let prepared = self.preparation(target)?;
        let dind = prepared.dind.as_ref().ok_or(TaskRuntimeError::Identity)?;
        if dind.final_identity.borrow().as_ref() != Some(target) {
            return Err(TaskRuntimeError::Identity);
        }
        let incarnation = dind::parse_container_incarnation(inspect_stdout)?;
        let is_ready = outer.is_ready && incarnation.is_running;
        if incarnation.container_id != activation.container_id
            || incarnation.mounts != activation.mounts
        {
            return Err(TaskRuntimeError::Identity);
        }
        if incarnation.started_at != activation.started_at
            || incarnation.restart_count != activation.restart_count
        {
            let transition = crate::model::wire::task::runtime::RestartTransition {
                previous_started_at: activation.started_at.clone(),
                observed_started_at: incarnation.started_at.clone(),
                previous_restart_count: activation.restart_count,
                observed_restart_count: incarnation.restart_count,
            };
            let rebound = crate::model::wire::task::topology::ServiceActivation {
                started_at: incarnation.started_at,
                restart_count: incarnation.restart_count,
                ..activation.clone()
            };
            *dind.activation.borrow_mut() = Some(rebound);
            return Ok(TargetObservation {
                identity: target.clone(),
                is_admitted: outer.is_admitted,
                is_ready,
                context: None,
                restart: Some(transition),
                recreate: None,
            });
        }
        Ok(TargetObservation {
            identity: target.clone(),
            is_admitted: outer.is_admitted,
            is_ready,
            context: None,
            restart: None,
            recreate: None,
        })
    }

    /// Re-bind after an uncertain inspect and authorized replacement resolution.
    /// The target was re-resolved through the
    /// nested daemon's compose project+service labels (never a bare name
    /// lookup). A reference-level image change or a changed mount set fails
    /// closed; a tag move (digest change) is followed and recorded in the
    /// transition, never silent.
    pub(crate) fn readopt_recreated_activation(
        &self,
        target: &OwnedTaskIdentity,
        outer: &TargetObservation,
        activation: &crate::model::wire::task::topology::ServiceActivation,
        resolved_container_id: &str,
        inspect_stdout: &[u8],
        previous_generation_absent: bool,
    ) -> Result<TargetObservation, TaskRuntimeError> {
        let prepared = self.preparation(target)?;
        let dind = prepared.dind.as_ref().ok_or(TaskRuntimeError::Identity)?;
        if dind.final_identity.borrow().as_ref() != Some(target) {
            return Err(TaskRuntimeError::Identity);
        }
        // No silent adoption of a changed binding while re-resolution probes
        // ran.
        if dind.activation.borrow().as_ref() != Some(activation) {
            return Err(TaskRuntimeError::Identity);
        }
        if resolved_container_id == activation.container_id {
            // The pinned generation was listed again after a failed inspect:
            // ambiguous, never claim a follow.
            return Err(TaskRuntimeError::Transport);
        }
        let incarnation = dind::parse_container_incarnation(inspect_stdout)?;
        if incarnation.container_id != resolved_container_id
            || incarnation.image != activation.image
            || incarnation.mounts != activation.mounts
        {
            return Err(TaskRuntimeError::Identity);
        }
        let mut identity = target.clone();
        identity.container_generation = Some(resolved_container_id.to_owned());
        identity.image = incarnation.image_id.clone();
        let transition = crate::model::wire::task::runtime::RecreateTransition {
            previous_identity: target.clone(),
            previous_image_id: activation.image_id.clone(),
            observed_image_id: incarnation.image_id.clone(),
            // A failed inspect is uncertainty. Only the separate successful
            // all-state daemon listing may retire and release this predecessor.
            previous_generation_retired: previous_generation_absent,
            previous_generation_absent,
            previous_started_at: activation.started_at.clone(),
            observed_started_at: incarnation.started_at.clone(),
            previous_restart_count: activation.restart_count,
            observed_restart_count: incarnation.restart_count,
        };
        let rebound = crate::model::wire::task::topology::ServiceActivation {
            container_id: incarnation.container_id.clone(),
            image_id: incarnation.image_id.clone(),
            started_at: incarnation.started_at.clone(),
            restart_count: incarnation.restart_count,
            ..activation.clone()
        };
        if !previous_generation_absent {
            dind.cleanup_predecessors.borrow_mut().push(target.clone());
        }
        *dind.activation.borrow_mut() = Some(rebound);
        *dind.final_identity.borrow_mut() = Some(identity.clone());
        Ok(TargetObservation {
            identity,
            is_admitted: outer.is_admitted,
            is_ready: outer.is_ready && incarnation.is_running,
            context: None,
            restart: None,
            recreate: Some(transition),
        })
    }

    fn preparation(&self, target: &OwnedTaskIdentity) -> Result<Rc<Preparation>, TaskRuntimeError> {
        let preparation = self
            .prepared
            .borrow()
            .get(&target.task_id)
            .cloned()
            .ok_or(TaskRuntimeError::Identity)?;
        let expected = &preparation.identity;
        if target.backend != expected.backend
            || target.site != expected.site
            || target.resource != expected.resource
            || (!target.generation.is_empty()
                && preparation.uid.borrow().as_deref() != Some(&target.generation))
        {
            return Err(TaskRuntimeError::Identity);
        }
        // The outer (pod workload container) identity...
        let outer = target.container == expected.container
            && target.image == expected.image
            && target
                .container_generation
                .as_ref()
                .is_none_or(|id| preparation.container_generation.borrow().as_ref() == Some(id));
        // ...or the pinned activated service identity for the DinD profile.
        let activated = preparation.dind.as_ref().is_some_and(|dind| {
            dind.final_identity
                .borrow()
                .as_ref()
                .is_some_and(|final_id| {
                    target.container == final_id.container
                        && target.image == final_id.image
                        && target.container_generation == final_id.container_generation
                })
        });
        if !outer && !activated {
            return Err(TaskRuntimeError::Identity);
        }
        Ok(preparation)
    }

    fn cleanup_preparation(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<Rc<Preparation>, TaskRuntimeError> {
        match self.preparation(target) {
            Ok(preparation) => Ok(preparation),
            Err(error) => {
                let preparation = self
                    .prepared
                    .borrow()
                    .get(&target.task_id)
                    .cloned()
                    .ok_or(TaskRuntimeError::Identity)?;
                let retained = preparation
                    .dind
                    .as_ref()
                    .is_some_and(|dind| dind.cleanup_predecessors.borrow().contains(target));
                if !retained
                    || preparation.uid.borrow().as_deref() != Some(target.generation.as_str())
                {
                    return Err(error);
                }
                Ok(preparation)
            }
        }
    }

    fn pin_owned(&self, prepared: &Preparation, observed: &Pod) -> Result<(), TaskRuntimeError> {
        if observed.metadata.namespace.as_ref() != prepared.plan.pod.metadata.namespace.as_ref() {
            return Err(TaskRuntimeError::Identity);
        }
        let uid = observed
            .metadata
            .uid
            .as_ref()
            .filter(|uid| !uid.is_empty())
            .ok_or(TaskRuntimeError::Identity)?;
        if prepared
            .uid
            .borrow()
            .as_ref()
            .is_some_and(|expected| expected != uid)
        {
            return Err(TaskRuntimeError::Identity);
        }
        custody::with(&self.source.custody.state, |state| {
            state.observe(&prepared.identity.resource, observed)
        })?;
        *prepared.uid.borrow_mut() = Some(uid.clone());
        Ok(())
    }

    fn observe(
        &self,
        prepared: &Preparation,
        pod: Pod,
    ) -> Result<TargetObservation, TaskRuntimeError> {
        if !prepared.plan.matches(&pod) {
            return Err(TaskRuntimeError::Identity);
        }
        let uid = pod
            .metadata
            .uid
            .as_ref()
            .filter(|uid| !uid.is_empty())
            .ok_or(TaskRuntimeError::Identity)?;
        self.pin_owned(prepared, &pod)?;
        let generation = pod::generation(&pod, &prepared.plan).map_err(runtime_error)?;
        {
            let mut pinned = prepared.container_generation.borrow_mut();
            if pinned
                .as_ref()
                .is_some_and(|pinned| generation.as_ref() != Some(pinned))
            {
                return Err(TaskRuntimeError::Identity);
            }
            if pinned.is_none() {
                *pinned = generation.clone();
            }
        }
        let mut identity = prepared.identity.clone();
        identity.generation = uid.clone();
        identity.container_generation = generation.clone();
        let is_admitted = pod
            .status
            .as_ref()
            .and_then(|status| status.conditions.as_ref())
            .is_some_and(|conditions| {
                conditions.iter().any(|condition| {
                    condition.type_ == "PodScheduled" && condition.status == "True"
                })
            });
        Ok(TargetObservation {
            identity,
            is_admitted,
            is_ready: is_admitted && generation.is_some(),
            context: None,
            restart: None,
            recreate: None,
        })
    }

    /// Prove the exact live target is admitted AND ready, failing closed on a
    /// recycled or not-yet-ready resource. Used around effects that exec into
    /// or activate a running workload.
    async fn prove_ready_target(&self, target: &OwnedTaskIdentity) -> Result<(), TaskRuntimeError> {
        let observed = self.inspect(target).await?;
        if !observed.is_ready || observed.identity != *target {
            return Err(TaskRuntimeError::Identity);
        }
        Ok(())
    }
}

impl TaskMechanism for KubernetesTaskMechanism {
    fn healthcheck_timeout_disposition(&self) -> HealthcheckTimeoutDisposition {
        // Pinned GKE exec returns exit 124 on probe timeout, which reads as a
        // failed probe that may be retried after settlement, unlike the Docker
        // provider's transport TimeoutError abort.
        HealthcheckTimeoutDisposition::RetrySettled
    }

    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        let spec = request.spec;
        let execution = request
            .execution
            .filter(|execution| execution.is_valid())
            .cloned()
            .ok_or(TaskRuntimeError::Admission)?;
        // No policy-object-only claim of CNI enforcement, no kube credentials,
        // no host filesystem alias. The network lease itself is checked per
        // profile below: the ordinary profile admits only unrestricted
        // networking; the DinD profile admits exactly the lease its retained
        // topology posture enforces through the staged compose overlay.
        //
        // `secret_environment` is admitted because no Kubernetes API surface
        // can carry it: the Pod plan renders only the public
        // `spec.environment` (pod.rs), the DinD startup environment is the
        // same public map, and the helper exec argv is fixed and
        // profile-owned. Provider credentials travel only inside the framed
        // helper stdin overlay the runtime applies to Agent-purpose commands
        // (task_runtime::command) over the authenticated exec channel —
        // never in argv, unlike the Docker provider's `docker exec -e`
        // seam — and the admission inputs already retain them as control
        // redactions for retained output.
        if spec.workspace.is_some()
            || request.task_id.is_empty()
            || request.task_id.len() > 256
            || self.prepared.borrow().contains_key(request.task_id)
        {
            return Err(TaskRuntimeError::Admission);
        }
        // The create-intent nonce is the Pod name's uniqueness source and its
        // ownership annotation, persisted in the intent before create and reused
        // by every retry of this admission. It is independent OS entropy: the
        // label, task id and role the intent digest binds never make a name alone.
        let nonce =
            aiperf_core::rng::os_entropy::hex::<16>().map_err(|_| TaskRuntimeError::Admission)?;
        let role = match request.role {
            TaskRole::Agent => "agent",
            TaskRole::Verifier => "verifier",
        };
        let intent = format!(
            "{:x}",
            Sha256::digest(format!(
                "{}:{}:{role}",
                request.label.as_str(),
                request.task_id
            ))
        );
        let hash = format!("{:x}", Sha256::digest(format!("{intent}:{nonce}")));
        let name = format!("aiperf-{role}-{}", &hash[..32]);
        // Profile dispatch: a Compose topology requires the explicitly admitted
        // digest-pinned DinD image and is never silently flattened onto the
        // ordinary single-container profile.
        let (plan, dind_state, workload_image) = match request.topology {
            None => {
                // The ordinary single-container profile has no network
                // isolation mechanism (pinned Harbor's direct GKE advertises
                // no disable_internet), so only the unrestricted lease runs.
                if spec.network_lease != "unrestricted" {
                    return Err(TaskRuntimeError::Admission);
                }
                let image = self
                    .source
                    .images
                    .iter()
                    .find(|image| image.identity.image_reference() == spec.image)
                    .cloned()
                    .ok_or(TaskRuntimeError::Admission)?;
                let mut limits = BTreeMap::new();
                if let Some(cpu) = spec.cpus {
                    let millis = cpu.exact_millicores().ok_or(TaskRuntimeError::Admission)?;
                    limits.insert("cpu".into(), Quantity(format!("{millis}m")));
                }
                if let Some(memory) = spec.memory_bytes {
                    if memory == 0 {
                        return Err(TaskRuntimeError::Admission);
                    }
                    limits.insert("memory".into(), Quantity(memory.to_string()));
                }
                let resources = ResourceRequirements {
                    limits: (!limits.is_empty()).then(|| limits.clone()),
                    requests: (!limits.is_empty()).then_some(limits),
                    ..Default::default()
                };
                // The pod keeps the image's own startup working directory: the
                // startup profile never overrides container workingDir, so the
                // image WORKDIR governs startup (pinned Harbor sets no
                // workingDir). The authored workdir applies per command through
                // the resolved context.
                let plan = PodPlan::new(PodRequest {
                    namespace: self.source.custody.namespace.clone(),
                    name: name.clone(),
                    intent: intent.clone(),
                    nonce: nonce.clone(),
                    image: image.identity.clone(),
                    helper: self.source.helper.clone(),
                    image_pull_secrets: self.source.image_pull_secrets.clone(),
                    resources,
                    accelerators: spec.accelerators.clone(),
                    environment: spec.environment.clone(),
                    working_directory: image.working_directory.clone(),
                    profile: PodProfile::Ordinary,
                    topology_digest: None,
                })
                .map_err(runtime_error)?;
                (plan, None, image.identity.image_reference())
            }
            Some(topology_request) => {
                let topology = &topology_request.topology;
                // The privileged DinD profile runs the compose stack inside one
                // privileged pod's nested daemon; without an admitted dind image
                // the topology is refused, not degraded. The retained source
                // archive must match the admitted topology digest.
                let Some(dind_image) = self.source.dind.clone() else {
                    return Err(TaskRuntimeError::Admission);
                };
                // The admitted phase network must equal the posture the
                // retained topology actually enforces: a no-network lease is
                // honored only when the startup plan stages the pinned
                // main-only `network_mode: none` overlay last over the
                // authored compose documents, and a public lease on a
                // no-network topology would be silently narrowed. Any
                // mismatch (or an unrepresentable allowlist) fails closed.
                if spec.network_lease != topology.network.network_lease() {
                    return Err(TaskRuntimeError::Admission);
                }
                topology_request
                    .validate()
                    .map_err(|_| TaskRuntimeError::Admission)?;
                if let ComposeMainSource::PrebuiltPrepared(identity) = &topology.main_source {
                    identity
                        .validate()
                        .map_err(|_| TaskRuntimeError::Admission)?;
                    // Shape validation is not publication or metadata proof. A
                    // prepared pin must be one of this provider's verified
                    // manifest/config/platform identities, not an injected pin.
                    if !self
                        .source
                        .images
                        .iter()
                        .any(|image| &image.identity == identity)
                    {
                        return Err(TaskRuntimeError::Admission);
                    }
                }
                // Pinned Harbor GKE DinD (AUTO mode): requests carry the task's
                // cpu/memory/storage budget and no limits are set, so the pod
                // cgroup stays the real ceiling. The generated reservations
                // overlay needs whole-MiB memory.
                let mut requests = BTreeMap::new();
                if let Some(cpu) = spec.cpus {
                    let millis = cpu.exact_millicores().ok_or(TaskRuntimeError::Admission)?;
                    requests.insert("cpu".into(), Quantity(format!("{millis}m")));
                }
                if let Some(memory) = spec.memory_bytes {
                    if memory == 0 || memory % (1024 * 1024) != 0 {
                        return Err(TaskRuntimeError::Admission);
                    }
                    requests.insert("memory".into(), Quantity(memory.to_string()));
                }
                if let Some(storage) = topology.storage_mb {
                    // Preserve authored signed MiB; the API owns quantity admission.
                    // A request/emptyDir sizeLimit is not an enforced disk quota.
                    requests.insert("ephemeral-storage".into(), Quantity(format!("{storage}Mi")));
                }
                let resources = ResourceRequirements {
                    requests: (!requests.is_empty()).then_some(requests),
                    ..Default::default()
                };
                let plan = PodPlan::new(PodRequest {
                    namespace: self.source.custody.namespace.clone(),
                    name: name.clone(),
                    intent: intent.clone(),
                    nonce: nonce.clone(),
                    image: dind_image.identity.clone(),
                    helper: self.source.helper.clone(),
                    image_pull_secrets: self.source.image_pull_secrets.clone(),
                    resources,
                    accelerators: spec.accelerators.clone(),
                    environment: spec.environment.clone(),
                    working_directory: dind_image.working_directory.clone(),
                    profile: PodProfile::HarborDind {
                        storage_mb: topology.storage_mb,
                    },
                    topology_digest: Some(topology.custody_digest()),
                })
                .map_err(runtime_error)?;
                let dind_state = DindPreparation {
                    topology: topology.clone(),
                    startup_environment: spec.environment.clone(),
                    cpus: spec.cpus,
                    memory_bytes: spec.memory_bytes,
                    activation: RefCell::new(None),
                    final_identity: RefCell::new(None),
                    cleanup_predecessors: RefCell::new(Vec::new()),
                };
                (
                    plan,
                    Some(dind_state),
                    dind_image.identity.image_reference(),
                )
            }
        };
        let (namespace_uid, writer_epoch) = custody::with(&self.source.custody.state, |state| {
            if !state.is_ready
                || state
                    .quarantined
                    .iter()
                    .any(|pending| pending.same_repetition(&execution))
            {
                return Err(TaskRuntimeError::Uncertain);
            }
            Ok((state.binding.namespace_uid.clone(), state.writer_epoch))
        })?;
        let spec_sha256 = plan
            .pod
            .metadata
            .annotations
            .as_ref()
            .and_then(|annotations| annotations.get(pod::SPEC_HASH))
            .cloned()
            .ok_or(TaskRuntimeError::Identity)?;
        let execution_sha256 = plan
            .pod
            .metadata
            .annotations
            .as_ref()
            .and_then(|annotations| annotations.get(pod::EXECUTION_HASH))
            .cloned()
            .ok_or(TaskRuntimeError::Identity)?;
        let custody_intent = Intent {
            execution,
            writer_epoch,
            task_id: request.task_id.into(),
            run_label: request.label.as_str().into(),
            role: role.into(),
            name: name.clone(),
            nonce,
            intent,
            spec_sha256,
            execution_sha256,
        };
        let identity = OwnedTaskIdentity {
            task_id: request.task_id.into(),
            backend: "kubernetes".into(),
            site: format!(
                "{}/{}@{}",
                self.source.context, self.source.custody.namespace, namespace_uid
            ),
            resource: name,
            generation: String::new(),
            container_generation: None,
            container: plan.workload_container.into(),
            image: workload_image,
        };
        let preparation = Rc::new(Preparation {
            identity: identity.clone(),
            plan,
            intent: custody_intent,
            is_create_sent: Cell::new(false),
            uid: RefCell::new(None),
            container_generation: RefCell::new(None),
            dind: dind_state,
        });
        self.prepared
            .borrow_mut()
            .insert(request.task_id.into(), preparation.clone());
        Ok(PreparedTaskOpen {
            source_install: None,
            identity,
            role: request.role,
            provider: preparation,
            inputs: Default::default(),
            topology: None,
        })
    }

    /// The DinD profile's bootstrap plan: exact pinned compose staging,
    /// build/up and readiness probes over the outer helper, ending in the
    /// observed main-service identity probe. The ordinary profile has no
    /// topology startup.
    fn startup_plan(
        &self,
        open: &PreparedTaskOpen,
    ) -> Result<Option<TaskStartupPlan>, TaskRuntimeError> {
        let prepared = self.preparation(&open.identity)?;
        let Some(dind_state) = &prepared.dind else {
            return Ok(None);
        };
        let name = prepared
            .plan
            .pod
            .metadata
            .name
            .clone()
            .ok_or(TaskRuntimeError::Identity)?;
        let plan = build_dind_startup_plan(
            &dind_state.topology,
            &name,
            &dind_state.startup_environment,
            dind::helper_mount_overlay(dind_state.topology.project.services()),
            &format!("hb__{name}"),
            dind_state.cpus.map(|cpus| cpus.as_f64()),
            dind_state.memory_bytes.map(|bytes| bytes / (1024 * 1024)),
        )
        .map_err(|_| TaskRuntimeError::Admission)?;
        Ok(Some(plan))
    }

    /// Pin the observed main-service generation after bootstrap, retaining the
    /// outer pod owner. Only container/image/generation change; the task,
    /// backend, site, resource and pod UID are inherited exactly.
    fn activate_service<'a>(
        &'a self,
        _open: &'a PreparedTaskOpen,
        outer: &'a OwnedTaskIdentity,
        observed: &'a ServiceActivation,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.preparation(outer)?;
            let Some(dind_state) = &prepared.dind else {
                return Err(TaskRuntimeError::Unsupported);
            };
            // Activation requires the exact ready outer target.
            self.prove_ready_target(outer).await?;
            observed
                .validate()
                .map_err(|_| TaskRuntimeError::Admission)?;
            if observed.service != MAIN_SERVICE_NAME {
                return Err(TaskRuntimeError::Admission);
            }
            // The exact single-platform reference was admitted against verified
            // metadata at admission. Classic stores report its config digest; containerd
            // stores report its manifest digest. No unrelated index/config/image
            // ID is admitted, and built/authored sources remain observations.
            if let ComposeMainSource::PrebuiltPrepared(identity) = &dind_state.topology.main_source
                && (observed.image != identity.image_reference()
                    || (observed.image_id != identity.config_digest
                        && observed.image_id != identity.manifest_digest))
            {
                return Err(TaskRuntimeError::Identity);
            }
            let mut identity = outer.clone();
            identity.container = observed.service.clone();
            identity.container_generation = Some(observed.container_id.clone());
            // The final target binds the exact observed opaque daemon image ID,
            // never the (reusable) Config.Image reference or an inferred domain.
            identity.image = observed.image_id.clone();
            *dind_state.activation.borrow_mut() = Some(observed.clone());
            *dind_state.final_identity.borrow_mut() = Some(identity.clone());
            Ok(TargetObservation {
                identity,
                is_admitted: true,
                is_ready: true,
                context: None,
                restart: None,
                recreate: None,
            })
        })
    }

    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.preparation(&open.identity)?;
            if prepared.is_create_sent.get() {
                return Err(TaskRuntimeError::Uncertain);
            }
            custody::check_namespace(self.client.clone(), &self.source.custody.state).await?;
            // A retained definite no-create outcome can wait on structured quota
            // observations without another POST or fsynced intent every poll.
            if custody::with(&self.source.custody.state, |state| {
                Ok(state.is_capacity_rejected(&prepared.identity.resource))
            })? && crate::kubernetes::quota::observe(
                self.client.clone(),
                &self.source.custody.namespace,
                &prepared.plan.pod,
            )
            .await
            .is_some()
            {
                return Err(TaskRuntimeError::DefiniteCreateRejection);
            }
            // Fence before POST, including canceled or failed awaits. Only a
            // read-only exact-intent reconciliation may follow ambiguity.
            if prepared.is_create_sent.replace(true) {
                return Err(TaskRuntimeError::Uncertain);
            }
            custody::with(&self.source.custody.state, |state| {
                state.intent(prepared.intent.clone())
            })?;
            let observed = match pod::create(&self.pods(), &prepared.plan).await {
                Ok(pod::CreatedPod::Created(pod)) => {
                    // Retain exact POST-response ownership before rejecting any
                    // admission mutation in execution-bearing fields.
                    self.pin_owned(&prepared, &pod)?;
                    *pod
                }
                Ok(pod::CreatedPod::Existing(pod)) => {
                    self.pin_owned(&prepared, &pod)?;
                    *pod
                }
                Err(KubernetesTaskError::DefiniteCreateRejection { code }) => {
                    // Retain the definite response before the independent read:
                    // failed/cancelled absence checks must remain recoverable.
                    custody::with(&self.source.custody.state, |state| {
                        state.create_refused(&prepared.identity.resource, code)
                    })?;
                    match self.pods().get(&prepared.identity.resource).await {
                        Ok(existing) if prepared.plan.matches(&existing) => {
                            self.pin_owned(&prepared, &existing)?;
                            return self.observe(&prepared, existing);
                        }
                        Ok(_) => return Err(TaskRuntimeError::Identity),
                        Err(kube::Error::Api(error)) if error.code == 404 => {}
                        Err(_) => return Err(TaskRuntimeError::Uncertain),
                    }
                    if code == 403
                        && let Some(proof) = crate::kubernetes::quota::observe(
                            self.client.clone(),
                            &self.source.custody.namespace,
                            &prepared.plan.pod,
                        )
                        .await
                    {
                        custody::with(&self.source.custody.state, |state| {
                            state.capacity_reject(&prepared.identity.resource, proof)
                        })?;
                        prepared.is_create_sent.set(false);
                        return Err(TaskRuntimeError::DefiniteCreateRejection);
                    }
                    custody::with(&self.source.custody.state, |state| {
                        state.reject(&prepared.identity.resource, code)
                    })?;
                    if code == 429 {
                        prepared.is_create_sent.set(false);
                        return Err(TaskRuntimeError::CreateThrottled);
                    }
                    return Err(TaskRuntimeError::PermanentCreateRejection);
                }
                Err(error) => return Err(runtime_error(error)),
            };
            self.observe(&prepared, observed)
        })
    }

    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.preparation(target)?;
            custody::check_namespace(self.client.clone(), &self.source.custody.state).await?;
            let pod = self
                .pods()
                .get(&target.resource)
                .await
                .map_err(|error| runtime_error(api_error("inspect", error)))?;
            let observed = self.observe(&prepared, pod)?;
            // An activated DinD service target also revalidates its nested
            // container generation through the daemon: the Pod API cannot see
            // the nested daemon, and a cached activation is never trusted.
            self.preparation(target)?;
            let activation_snapshot = || {
                let dind = prepared.dind.as_ref()?;
                let activation = { dind.activation.borrow().clone() }?;
                let matches_target = { dind.final_identity.borrow().as_ref() == Some(target) };
                matches_target.then_some(activation)
            };
            if let Some(activation) = activation_snapshot() {
                let output = transport::probe(
                    &self.pods(),
                    &target.resource,
                    prepared.plan.workload_container,
                    &dind::inspect_container_argv(&activation.container_id),
                )
                .await;
                // Activation can change while the read-only probe is pending.
                // Never apply an old observation to a new binding, even if the
                // probe itself failed. Neither snapshot retains a RefCell guard.
                self.preparation(target)?;
                if activation_snapshot().as_ref() != Some(&activation) {
                    return Err(TaskRuntimeError::Identity);
                }
                let output = match output {
                    Ok(output) => output,
                    Err(TaskRuntimeError::Transport) => {
                        // The pinned nested generation may be gone (a
                        // recreate): re-resolve through the nested daemon by
                        // compose project+service label, never a bare name.
                        let resolved = transport::probe(
                            &self.pods(),
                            &target.resource,
                            prepared.plan.workload_container,
                            &dind::resolve_service_container_argv(
                                &prepared.identity.resource,
                                &activation.service,
                            ),
                        )
                        .await?;
                        let resolved_id = dind::parse_replacement_container_id(
                            &resolved,
                            &activation.container_id,
                        )?;
                        let previous_generation_absent = match transport::probe(
                            &self.pods(),
                            &target.resource,
                            prepared.plan.workload_container,
                            &dind::predecessor_container_argv(&activation.container_id),
                        )
                        .await
                        {
                            Ok(output) => {
                                dind::parse_predecessor_absence(&output, &activation.container_id)
                                    .unwrap_or(false)
                            }
                            Err(_) => false,
                        };
                        let inspected = transport::probe(
                            &self.pods(),
                            &target.resource,
                            prepared.plan.workload_container,
                            &dind::inspect_container_argv(&resolved_id),
                        )
                        .await?;
                        if activation_snapshot().as_ref() != Some(&activation) {
                            return Err(TaskRuntimeError::Identity);
                        }
                        return self.readopt_recreated_activation(
                            target,
                            &observed,
                            &activation,
                            &resolved_id,
                            &inspected,
                            previous_generation_absent,
                        );
                    }
                    Err(error) => return Err(error),
                };
                return self.revalidate_activation(target, &observed, &activation, &output);
            }
            Ok(observed)
        })
    }

    fn command_context_base<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.preparation(target)?;
            // Retained metadata is not a fresh readiness claim. The runtime
            // checks the live target around admission and helper resolution.
            if target.generation.is_empty()
                || prepared.uid.borrow().as_deref() != Some(target.generation.as_str())
                || target.container_generation.is_none()
            {
                return Err(TaskRuntimeError::Identity);
            }
            if let Some(dind_state) = &prepared.dind {
                if dind_state.final_identity.borrow().as_ref() != Some(target) {
                    return Err(TaskRuntimeError::Identity);
                }
                let activation = dind_state
                    .activation
                    .borrow()
                    .clone()
                    .ok_or(TaskRuntimeError::Phase)?;
                let mut environment = BTreeMap::new();
                for entry in &activation.environment {
                    let (key, value) = entry.split_once('=').ok_or(TaskRuntimeError::Admission)?;
                    environment.insert(key.to_owned(), value.to_owned());
                }
                return Ok(TaskContextRequest {
                    user: crate::execution::task_runtime::TaskUserResolution::Lookup(
                        if activation.user.is_empty() {
                            "0:0".into()
                        } else {
                            activation.user
                        },
                    ),
                    cwd: if activation.working_directory.is_empty() {
                        "/".into()
                    } else {
                        activation.working_directory
                    },
                    environment,
                    home_policy: crate::execution::task_runtime::TaskHomePolicy::Preserve,
                });
            }
            let image = self
                .source
                .images
                .iter()
                .find(|image| image.identity.image_reference() == prepared.identity.image)
                .ok_or(TaskRuntimeError::Admission)?;
            Ok(TaskContextRequest {
                user: crate::execution::task_runtime::TaskUserResolution::Lookup(
                    image.user.clone(),
                ),
                cwd: image.working_directory.clone(),
                environment: image.environment.clone(),
                home_policy: crate::execution::task_runtime::TaskHomePolicy::Preserve,
            })
        })
    }

    fn baseline_context<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.preparation(target)?;
            // Derive the startup baseline only from the exact ready resource.
            let observed = self.inspect(target).await?;
            if !observed.is_ready || observed.identity != *target {
                return Err(TaskRuntimeError::Identity);
            }
            // The baseline comes from the workload image config: task images
            // for the ordinary profile, the admitted dind image for the DinD
            // bootstrap.
            let image = self
                .source
                .images
                .iter()
                .find(|image| image.identity.image_reference() == prepared.identity.image)
                .or(self
                    .source
                    .dind
                    .as_ref()
                    .filter(|dind| dind.identity.image_reference() == prepared.identity.image))
                .ok_or(TaskRuntimeError::Admission)?;
            // The startup profile runs the workload container as root
            // regardless of the image USER (explicit runAsUser 0), so the known
            // startup identity is root; the runtime applies any authored
            // baseline user over it. Startup cwd/environment come from the
            // image config alone, without authored or Agent overlays.
            Ok(TaskContextRequest {
                user: crate::execution::task_runtime::TaskUserResolution::Lookup("0:0".into()),
                cwd: image.working_directory.clone(),
                environment: image.environment.clone(),
                home_policy: crate::execution::task_runtime::TaskHomePolicy::Preserve,
            })
        })
    }

    /// The exact reserved paths of the bound identity. The ordinary profile
    /// and the pinned activated inner Compose service each carry the
    /// read-only helper mount; the outer DinD workload container additionally
    /// owns its nested daemon storage, the profile's generated compose overlay
    /// staging, and the service-activation observation file (the staged
    /// environment project directory is retained task-authored content, not
    /// mechanism-owned). Outer paths are never claimed for an activated inner
    /// identity as same-path mounts — instead, the inner inventory protects
    /// the exact destinations of the pinned generation's observed bind mounts
    /// that alias those outer paths (revalidated on every inspect of the same
    /// incarnation). Authored binds themselves are never refused; volume/tmpfs
    /// mounts carry no authored outer origin and none is guessed. Task-owned
    /// writable mounts exist only as the retained topology's authored mount
    /// targets of the selected main service; the ordinary profile admits no
    /// workspace or volume bindings at all.
    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        let prepared = self.preparation(target)?;
        let (protected_subtrees, protected_leaves, task_owned_mounts) = match &prepared.dind {
            None => (
                vec![PathBuf::from(pod::HELPER_DIRECTORY)],
                Vec::new(),
                Vec::new(),
            ),
            Some(dind) if dind.final_identity.borrow().as_ref() == Some(target) => {
                let activation = dind
                    .activation
                    .borrow()
                    .clone()
                    .ok_or(TaskRuntimeError::Phase)?;
                let (alias_subtrees, protected_leaves) = dind_inner_aliases(&activation.mounts);
                let mut protected_subtrees = vec![PathBuf::from(pod::HELPER_DIRECTORY)];
                for alias in alias_subtrees {
                    if !protected_subtrees.contains(&alias) {
                        protected_subtrees.push(alias);
                    }
                }
                (
                    protected_subtrees,
                    protected_leaves,
                    dind.topology
                        .writable_mount_targets
                        .iter()
                        .map(PathBuf::from)
                        .collect(),
                )
            }
            Some(_) => {
                let (protected_subtrees, protected_leaves) = dind_outer_protected();
                (protected_subtrees, protected_leaves, Vec::new())
            }
        };
        Ok(TaskPathProtections {
            protected_subtrees,
            protected_leaves,
            command_authority: Some(PathBuf::from(pod::HELPER_PATH)),
            task_owned_mounts,
        })
    }

    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        Box::pin(async move {
            if mode != HelperMode::CommandV2 {
                return Err(TaskRuntimeError::Unsupported);
            }
            if target.generation.is_empty() || target.container_generation.is_none() {
                return Err(TaskRuntimeError::Identity);
            }
            self.prove_ready_target(target).await?;
            let prepared = self.preparation(target)?;
            // The activated DinD service runs the same framed helper inside the
            // pinned inner container generation; exec argv stays fixed and
            // profile-owned, and authored material only ever rides frames.
            let dind_container = if prepared.dind.as_ref().is_some_and(|dind_state| {
                dind_state.final_identity.borrow().as_ref() == Some(target)
            }) {
                Some(
                    target
                        .container_generation
                        .clone()
                        .ok_or(TaskRuntimeError::Identity)?,
                )
            } else {
                None
            };
            let argv = helper_exec_argv(mode, dind_container.as_deref());
            let stream = transport::open(
                &self.pods(),
                &target.resource,
                prepared.plan.workload_container,
                argv,
            )
            .await?;
            self.prove_ready_target(target).await?;
            Ok(stream)
        })
    }

    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.cleanup_preparation(target)?;
            if !prepared.is_create_sent.get() {
                return Ok(DeletionObservation { is_absent: true });
            }
            let is_absent = custody::cleanup(
                self.client.clone(),
                &self.source.custody.state,
                &target.resource,
            )
            .await?;
            Ok(DeletionObservation { is_absent })
        })
    }
}

pub(crate) fn validate_platform(
    task: &crate::model::wire::image::ImagePlatform,
    helper: &crate::model::wire::image::ImagePlatform,
) -> Result<(), KubernetesTaskError> {
    if task != helper
        || task.os != "linux"
        || !matches!(task.architecture.as_str(), "amd64" | "arm64")
        || task.variant.is_some()
    {
        return Err(KubernetesTaskError::Admission(
            "unsupported task/helper platform combination".into(),
        ));
    }
    Ok(())
}

/// The helper exec argv, profile-owned and fixed: the helper path and the
/// framed mode, or the pinned DinD inner container id. The signature admits
/// no environment entry or credential, so authored material can only ever
/// ride frames — never argv.
pub(crate) fn helper_exec_argv(mode: HelperMode, dind_container: Option<&str>) -> Vec<String> {
    match dind_container {
        Some(container_id) => dind::helper_exec_argv(container_id),
        None => vec![pod::HELPER_PATH.into(), mode.argv().into()],
    }
}

/// The outer DinD workload container's mechanism-owned paths: the read-only
/// helper mount, the nested daemon storage, the profile's generated compose
/// overlay staging, and its service-activation observation file. The staged
/// environment project directory (`/harbor/environment`) is NOT here: it
/// holds only the retained task-authored source archive and authored base
/// compose file, and relative authored binds resolve against it — protecting
/// it would falsely claim authored content and mislabel its inner aliases.
fn dind_outer_protected() -> (Vec<PathBuf>, Vec<PathBuf>) {
    (
        vec![
            PathBuf::from(pod::HELPER_DIRECTORY),
            PathBuf::from(pod::DIND_STORAGE_DIRECTORY),
            PathBuf::from(DIND_COMPOSE_DIRECTORY),
        ],
        vec![PathBuf::from(OBSERVATION_OUTPUT_PATH)],
    )
}

/// Inner-service aliases of the outer mechanism-owned paths, computed from
/// the exact observed bind mounts of the pinned inner generation: a bind
/// whose source is, contains, or lies beneath a protected outer path maps the
/// corresponding destination (sub)path into the inner namespace (a `/` ->
/// `/host` bind aliases `/host/harbor/compose`, never all of `/host`). Only
/// observed binds alias outer paths; nothing is fabricated for other mounts.
fn dind_inner_aliases(mounts: &[ServiceMount]) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let (outer_subtrees, outer_leaves) = dind_outer_protected();
    let mut subtrees = Vec::new();
    let mut leaves = Vec::new();
    fn push_unique(list: &mut Vec<PathBuf>, path: PathBuf) {
        if !list.contains(&path) {
            list.push(path);
        }
    }
    for mount in mounts {
        for outer in &outer_subtrees {
            if mount.source.starts_with(outer) {
                // The bind exposes this outer subtree (or a portion of it).
                push_unique(&mut subtrees, mount.destination.clone());
            } else if let Ok(relative) = outer.strip_prefix(&mount.source) {
                // The bind source is an ancestor: the protected path maps in.
                push_unique(&mut subtrees, mount.destination.join(relative));
            }
        }
        for outer in &outer_leaves {
            if mount.source == *outer {
                push_unique(&mut leaves, mount.destination.clone());
            } else if let Ok(relative) = outer.strip_prefix(&mount.source) {
                push_unique(&mut leaves, mount.destination.join(relative));
            }
        }
    }
    (subtrees, leaves)
}

fn runtime_error(error: KubernetesTaskError) -> TaskRuntimeError {
    match error {
        KubernetesTaskError::Admission(_) => TaskRuntimeError::Admission,
        // Only create's exact absence check can mint a clean rejection.
        KubernetesTaskError::DefiniteCreateRejection { .. } => TaskRuntimeError::Uncertain,
        KubernetesTaskError::Ownership | KubernetesTaskError::Generation => {
            TaskRuntimeError::Identity
        }
        _ => TaskRuntimeError::Transport,
    }
}
