// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pod rendering and exact-resource observations, without lifecycle policy.

use std::collections::{BTreeMap, BTreeSet};

use crate::model::wire::image::HelperImageIdentity;
use crate::model::wire::image::RegistryImageIdentity;
use k8s_openapi::api::core::v1::{
    Container, EmptyDirVolumeSource, EnvVar, LocalObjectReference, Pod, PodSecurityContext,
    PodSpec, ResourceRequirements, SecurityContext, Toleration, Volume, VolumeMount,
};
use k8s_openapi::apimachinery::pkg::api::resource::Quantity;
use kube::{
    Api,
    api::{DeleteParams, ObjectMeta, PostParams, Preconditions},
};
use sha2::{Digest, Sha256};

use crate::kubernetes::{
    HELPER_INIT_CPU_MILLIS, HELPER_INIT_MEMORY_BYTES, KubernetesTaskError, api_error,
};

pub(crate) const CONTAINER: &str = "task";
pub(crate) const DIND_CONTAINER: &str = "dind";
pub(crate) const DIND_STORAGE: &str = "dind-storage";
pub(crate) const DIND_STORAGE_DIRECTORY: &str = "/var/lib/docker";
pub(crate) const HELPER_CONTAINER: &str = "install-helper";
pub(crate) const HELPER_DIRECTORY: &str = "/__aiperf_helper";
pub(crate) const HELPER_PATH: &str = "/__aiperf_helper/command-authority";
pub(crate) const INTENT: &str = "eval.aiperf.nvidia.com/create-intent";
pub(crate) const NONCE: &str = "eval.aiperf.nvidia.com/create-nonce";
pub(crate) const SPEC_HASH: &str = "eval.aiperf.nvidia.com/spec-sha256";
pub(crate) const EXECUTION_HASH: &str = "eval.aiperf.nvidia.com/execution-sha256";
pub(crate) const TOPOLOGY_HASH: &str = "eval.aiperf.nvidia.com/topology-sha256";
pub(crate) const CUSTODY_FINALIZER: &str = "eval.aiperf.nvidia.com/task-custody";
pub(crate) const EXPLICIT_PULL_SECRETS: &str = "eval.aiperf.nvidia.com/explicit-pull-secrets";

/// Admitted task pod profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PodProfile {
    /// Ordinary single-container keepalive task pod.
    Ordinary,
    /// Privileged DinD Harbor Compose profile: the admitted digest-pinned dind
    /// image runs dockerd as the workload container; the compose stack lives
    /// inside the nested daemon, never as flattened pod sidecars.
    HarborDind {
        /// Authored signed MiB quantity, passed verbatim to the API for the
        /// request and emptyDir sizeLimit; never an enforced disk quota.
        storage_mb: Option<i64>,
    },
}

pub(crate) struct PodPlan {
    pub pod: Pod,
    pub image: RegistryImageIdentity,
    pub helper: HelperImageIdentity,
    /// Workload container name: the task container, or the dind container for
    /// the DinD profile (compose service containers are nested, not pod
    /// containers).
    pub workload_container: &'static str,
}

pub(crate) struct PodRequest {
    pub namespace: String,
    pub name: String,
    pub intent: String,
    pub nonce: String,
    pub image: RegistryImageIdentity,
    pub helper: HelperImageIdentity,
    pub image_pull_secrets: Vec<String>,
    pub resources: ResourceRequirements,
    pub accelerators: aiperf_core::model::agent::accelerator::AcceleratorRequest,
    pub environment: BTreeMap<String, String>,
    /// The image's own startup working directory; the startup profile never
    /// overrides container workingDir from the authored command cwd (pinned
    /// Harbor sets no workingDir).
    pub working_directory: String,
    pub profile: PodProfile,
    /// Canonical compose topology custody digest for the DinD profile.
    pub topology_digest: Option<String>,
}

impl PodPlan {
    pub fn new(mut request: PodRequest) -> Result<Self, KubernetesTaskError> {
        let (accelerator_selectors, tolerations) = lower_accelerators(
            &request.accelerators,
            &request.profile,
            &mut request.resources,
        )?;
        validate_namespace(&request.namespace)?;
        if !crate::model::wire::image::image_pull_secrets_are_valid(&request.image_pull_secrets) {
            return Err(KubernetesTaskError::Admission(
                "invalid image pull secret references".into(),
            ));
        }
        if !dns_label(&request.name)
            || request.intent.is_empty()
            || request.intent.len() > 256
            || request.nonce.len() < 32
            || request.nonce.len() > 128
            || !request
                .nonce
                .bytes()
                .all(|v| v.is_ascii_alphanumeric() || v == b'-')
        {
            return Err(KubernetesTaskError::Admission(
                "invalid create intent/name/nonce".into(),
            ));
        }
        request.image.validate().map_err(|_| {
            KubernetesTaskError::Admission("invalid registry image identity".into())
        })?;
        request
            .helper
            .validate()
            .map_err(|_| KubernetesTaskError::Admission("invalid helper image identity".into()))?;
        crate::kubernetes::mechanism::validate_platform(
            &request.image.platform,
            &request.helper.image.platform,
        )?;
        if !request.working_directory.starts_with('/')
            || overlaps_helper(&request.working_directory)
            || request.environment.iter().any(|(key, value)| {
                key.is_empty() || key.contains(['=', '\0']) || value.contains('\0')
            })
        {
            return Err(KubernetesTaskError::Admission(
                "invalid image working directory or environment".into(),
            ));
        }
        let helper_mount = VolumeMount {
            name: "helper".into(),
            mount_path: HELPER_DIRECTORY.into(),
            read_only: Some(true),
            ..Default::default()
        };
        let (workload_container, volumes) = match &request.profile {
            PodProfile::Ordinary => (
                Container {
                    name: CONTAINER.into(),
                    image: Some(request.image.image_reference()),
                    image_pull_policy: Some("Always".into()),
                    // Preserve as-published ENTRYPOINT; only replace image CMD.
                    args: Some(vec!["sleep".into(), "infinity".into()]),
                    working_dir: Some(request.working_directory.clone()),
                    env: (!request.environment.is_empty()).then(|| {
                        request
                            .environment
                            .clone()
                            .into_iter()
                            .map(|(name, value)| EnvVar {
                                name,
                                value: Some(value),
                                ..Default::default()
                            })
                            .collect()
                    }),
                    resources: Some(request.resources.clone()),
                    security_context: Some(SecurityContext {
                        run_as_user: Some(0),
                        run_as_group: Some(0),
                        ..Default::default()
                    }),
                    volume_mounts: Some(vec![helper_mount.clone()]),
                    ..Default::default()
                },
                vec![Volume {
                    name: "helper".into(),
                    empty_dir: Some(EmptyDirVolumeSource::default()),
                    ..Default::default()
                }],
            ),
            PodProfile::HarborDind { storage_mb } => {
                // Pinned Harbor GKE DinD pod: the dind image entrypoint starts
                // dockerd automatically; the pod runs privileged and sized to
                // the task's total budget (the pod cgroup is the real ceiling).
                let dind_storage = EmptyDirVolumeSource {
                    size_limit: storage_mb.map(|mb| Quantity(format!("{mb}Mi"))),
                    ..Default::default()
                };
                (
                    Container {
                        name: DIND_CONTAINER.into(),
                        image: Some(request.image.image_reference()),
                        image_pull_policy: Some("Always".into()),
                        command: Some(vec!["dockerd-entrypoint.sh".into()]),
                        args: Some(vec!["dockerd".into()]),
                        working_dir: Some(request.working_directory.clone()),
                        env: (!request.environment.is_empty()).then(|| {
                            request
                                .environment
                                .clone()
                                .into_iter()
                                .map(|(name, value)| EnvVar {
                                    name,
                                    value: Some(value),
                                    ..Default::default()
                                })
                                .collect()
                        }),
                        resources: Some(request.resources.clone()),
                        security_context: Some(SecurityContext {
                            privileged: Some(true),
                            run_as_user: Some(0),
                            run_as_group: Some(0),
                            ..Default::default()
                        }),
                        volume_mounts: Some(vec![
                            helper_mount.clone(),
                            VolumeMount {
                                name: DIND_STORAGE.into(),
                                mount_path: DIND_STORAGE_DIRECTORY.into(),
                                ..Default::default()
                            },
                        ]),
                        ..Default::default()
                    },
                    vec![
                        Volume {
                            name: "helper".into(),
                            empty_dir: Some(EmptyDirVolumeSource::default()),
                            ..Default::default()
                        },
                        Volume {
                            name: DIND_STORAGE.into(),
                            empty_dir: Some(dind_storage),
                            ..Default::default()
                        },
                    ],
                )
            }
        };
        let task = workload_container;
        // Only the pinned helper image executes this fixed bootstrap. The task
        // image is not modified and no task-authored shell material is interpolated.
        let helper_resources = BTreeMap::from([
            ("cpu".into(), Quantity(format!("{HELPER_INIT_CPU_MILLIS}m"))),
            (
                "memory".into(),
                Quantity(HELPER_INIT_MEMORY_BYTES.to_string()),
            ),
        ]);
        let installer = Container {
            name: HELPER_CONTAINER.into(),
            resources: Some(ResourceRequirements {
                requests: Some(helper_resources.clone()),
                limits: Some(helper_resources),
                ..Default::default()
            }),
            image: Some(request.helper.image.image_reference()),
            image_pull_policy: Some("Always".into()),
            command: Some(vec!["/command-authority".into()]),
            args: Some(vec![
                "install-helper".into(),
                HELPER_PATH.into(),
                request.helper.binary_sha256.clone(),
            ]),
            security_context: Some(SecurityContext {
                run_as_user: Some(0),
                run_as_group: Some(0),
                ..Default::default()
            }),
            volume_mounts: Some(vec![VolumeMount {
                name: "helper".into(),
                mount_path: HELPER_DIRECTORY.into(),
                read_only: None,
                ..Default::default()
            }]),
            ..Default::default()
        };
        let spec = PodSpec {
            containers: vec![task],
            init_containers: Some(vec![installer]),
            restart_policy: Some("Never".into()),
            automount_service_account_token: Some(false),
            enable_service_links: Some(false),
            image_pull_secrets: (!request.image_pull_secrets.is_empty()).then(|| {
                request
                    .image_pull_secrets
                    .into_iter()
                    .map(|name| LocalObjectReference { name })
                    .collect()
            }),
            host_network: Some(false),
            host_pid: Some(false),
            host_ipc: Some(false),
            share_process_namespace: Some(false),
            security_context: Some(PodSecurityContext::default()),
            node_selector: Some(
                BTreeMap::from([
                    ("kubernetes.io/os".into(), request.image.platform.os.clone()),
                    (
                        "kubernetes.io/arch".into(),
                        request.image.platform.architecture.clone(),
                    ),
                ])
                .into_iter()
                .chain(accelerator_selectors)
                .collect(),
            ),
            tolerations: (!tolerations.is_empty()).then_some(tolerations),
            volumes: Some(volumes),
            ..Default::default()
        };
        let requested = serde_json::to_vec(&spec).map_err(|_| KubernetesTaskError::Ownership)?;
        let spec_digest = format!("{:x}", Sha256::digest(requested));
        let explicit_pull_secrets = spec.image_pull_secrets.is_some();
        let execution_digest = execution_spec_digest(&spec, explicit_pull_secrets)?;
        let mut annotations = BTreeMap::from([
            (INTENT.into(), request.intent),
            (NONCE.into(), request.nonce),
            (SPEC_HASH.into(), spec_digest),
            (EXECUTION_HASH.into(), execution_digest),
        ]);
        if explicit_pull_secrets {
            annotations.insert(EXPLICIT_PULL_SECRETS.into(), "true".into());
        }
        if let Some(digest) = request.topology_digest {
            annotations.insert(TOPOLOGY_HASH.into(), digest);
        }
        let workload_container = match &request.profile {
            PodProfile::Ordinary => CONTAINER,
            PodProfile::HarborDind { .. } => DIND_CONTAINER,
        };
        let pod = Pod {
            metadata: ObjectMeta {
                name: Some(request.name),
                namespace: Some(request.namespace),
                finalizers: Some(vec![CUSTODY_FINALIZER.into()]),
                annotations: Some(annotations),
                ..Default::default()
            },
            spec: Some(spec),
            ..Default::default()
        };
        Ok(Self {
            pod,
            image: request.image,
            helper: request.helper,
            workload_container,
        })
    }

    pub fn matches(&self, observed: &Pod) -> bool {
        if observed.metadata.name != self.pod.metadata.name
            || observed.metadata.namespace != self.pod.metadata.namespace
            || observed
                .metadata
                .annotations
                .as_ref()
                .is_none_or(|annotations| {
                    self.pod
                        .metadata
                        .annotations
                        .as_ref()
                        .is_none_or(|expected| {
                            expected
                                .iter()
                                .any(|(key, value)| annotations.get(key) != Some(value))
                        })
                })
        {
            return false;
        }
        let (Some(expected), Some(actual)) = (&self.pod.spec, &observed.spec) else {
            return false;
        };
        // Admission defaults are allowed, but injected containers, mounts, env,
        // identity changes and authority-bearing spec mutations are not.
        observed
            .metadata
            .finalizers
            .as_ref()
            .is_some_and(|values| values.iter().any(|value| value == CUSTODY_FINALIZER))
            && expected.containers.len() == actual.containers.len()
            && expected
                .containers
                .iter()
                .zip(&actual.containers)
                .all(|(a, b)| container_matches(a, b))
            && match (&expected.init_containers, &actual.init_containers) {
                (Some(a), Some(b)) => {
                    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| container_matches(a, b))
                }
                _ => false,
            }
            && (expected.image_pull_secrets.is_none()
                || expected.image_pull_secrets == actual.image_pull_secrets)
            && expected.volumes == actual.volumes
            && expected.restart_policy == actual.restart_policy
            && actual.automount_service_account_token == Some(false)
            && actual.enable_service_links == Some(false)
            && !actual.host_network.unwrap_or(false)
            && !actual.host_pid.unwrap_or(false)
            && !actual.host_ipc.unwrap_or(false)
            && !actual.share_process_namespace.unwrap_or(false)
            && actual.security_context == expected.security_context
            && actual.node_selector == expected.node_selector
            && actual
                .ephemeral_containers
                .as_ref()
                .is_none_or(Vec::is_empty)
            && actual.host_aliases.as_ref().is_none_or(Vec::is_empty)
            && actual.runtime_class_name.is_none()
    }
}

// Harbor's GKE accelerator aliases; canonical labels are accepted too.
const GPU_TYPES: &[(&str, &str)] = &[
    ("t4", "nvidia-tesla-t4"),
    ("l4", "nvidia-l4"),
    ("a100", "nvidia-tesla-a100"),
    ("a100-40gb", "nvidia-tesla-a100"),
    ("a100-80gb", "nvidia-a100-80gb"),
    ("rtx-pro-6000", "nvidia-rtx-pro-6000"),
    ("h100", "nvidia-h100-80gb"),
    ("h100-mega", "nvidia-h100-mega-80gb"),
    ("h200", "nvidia-h200-141gb"),
    ("b200", "nvidia-b200"),
    ("gb200", "nvidia-gb200"),
];
const TPU_TYPES: &[(&str, &str)] = &[
    ("v3", "tpu-v3-slice"),
    ("v3-device", "tpu-v3-device"),
    ("v4", "tpu-v4-podslice"),
    ("v5e", "tpu-v5-lite-podslice"),
    ("v5p", "tpu-v5p-slice"),
    ("v6e", "tpu-v6e-slice"),
    ("trillium", "tpu-v6e-slice"),
    ("v7", "tpu7x"),
    ("ironwood", "tpu7x"),
];

fn accelerator_label(value: &str, aliases: &[(&str, &str)]) -> Result<String, KubernetesTaskError> {
    let normalized = value
        .trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
        .to_ascii_lowercase();
    aliases
        .iter()
        .find(|(alias, label)| normalized == *alias || normalized == *label)
        .map(|(_, label)| (*label).to_owned())
        .ok_or_else(|| {
            // Only the public supported vocabulary enters this diagnostic; the
            // untrusted authored value is not echoed into retained failures.
            let supported = aliases
                .iter()
                .flat_map(|(alias, label)| [*alias, *label])
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
                .join(", ");
            KubernetesTaskError::Admission(format!(
                "unsupported GKE accelerator type; supported types: {supported}"
            ))
        })
}

pub(crate) fn lower_accelerators(
    accelerators: &aiperf_core::model::agent::accelerator::AcceleratorRequest,
    profile: &PodProfile,
    resources: &mut ResourceRequirements,
) -> Result<(BTreeMap<String, String>, Vec<Toleration>), KubernetesTaskError> {
    let gpus = accelerators.gpu_count();
    // Harbor GKE exposes neither accelerator family to nested Compose services.
    if matches!(profile, PodProfile::HarborDind { .. }) && (gpus > 0 || accelerators.tpu.is_some())
    {
        return Err(KubernetesTaskError::Admission(
            "GKE Compose does not support GPU/TPU allocation".into(),
        ));
    }
    if gpus > 0 && accelerators.tpu.is_some() {
        return Err(KubernetesTaskError::Admission(
            "GKE cannot combine GPU and TPU in one pod".into(),
        ));
    }
    let mut selectors = BTreeMap::new();
    let mut tolerations = Vec::new();
    let mut allocation = None;
    if gpus > 0 {
        allocation = Some(("nvidia.com/gpu", gpus));
        if let Some(types) = &accelerators.gpu_types
            && let Some(first) = types.first()
        {
            if types.len() > 1 {
                tracing::debug!("GKE uses only the first authored GPU type, as Harbor does");
            }
            selectors.insert(
                "cloud.google.com/gke-accelerator".into(),
                accelerator_label(first, GPU_TYPES)?,
            );
        }
    }
    if let Some(tpu) = &accelerators.tpu {
        let chips = tpu
            .chip_count()
            .ok_or_else(|| KubernetesTaskError::Admission("invalid TPU topology".into()))?;
        allocation = Some(("google.com/tpu", chips));
        selectors.insert(
            "cloud.google.com/gke-tpu-accelerator".into(),
            accelerator_label(&tpu.accelerator_type, TPU_TYPES)?,
        );
        selectors.insert(
            "cloud.google.com/gke-tpu-topology".into(),
            tpu.normalized_topology().to_owned(),
        );
    }
    if let Some((resource, count)) = allocation {
        resources
            .requests
            .get_or_insert_with(BTreeMap::new)
            .insert(resource.into(), Quantity(count.to_string()));
        resources
            .limits
            .get_or_insert_with(BTreeMap::new)
            .insert(resource.into(), Quantity(count.to_string()));
        tolerations.push(Toleration {
            key: Some(resource.into()),
            operator: Some("Exists".into()),
            effect: Some("NoSchedule".into()),
            ..Default::default()
        });
    }
    Ok((selectors, tolerations))
}

fn container_matches(expected: &Container, actual: &Container) -> bool {
    expected.name == actual.name
        && expected.image == actual.image
        && expected.image_pull_policy == actual.image_pull_policy
        && expected.command == actual.command
        && expected.args == actual.args
        && expected.env == actual.env
        && expected.env_from == actual.env_from
        && crate::kubernetes::quantity::resources_match(&expected.resources, &actual.resources)
        && expected.working_dir == actual.working_dir
        && expected.volume_mounts == actual.volume_mounts
        && expected.volume_devices == actual.volume_devices
        && expected.security_context == actual.security_context
        && expected.lifecycle == actual.lifecycle
        && expected.stdin == actual.stdin
        && expected.tty == actual.tty
}

pub(crate) fn validate_namespace(namespace: &str) -> Result<(), KubernetesTaskError> {
    if !dns_label(namespace)
        || matches!(
            namespace,
            "default" | "kube-system" | "kube-public" | "kube-node-lease" | "dynamo-system"
        )
    {
        return Err(KubernetesTaskError::Admission(
            "an explicit user workload namespace is required".into(),
        ));
    }
    Ok(())
}

fn dns_label(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 63
        && value
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        && value
            .as_bytes()
            .last()
            .is_some_and(u8::is_ascii_alphanumeric)
        && value
            .bytes()
            .all(|v| v.is_ascii_lowercase() || v.is_ascii_digit() || v == b'-')
}

fn overlaps_helper(path: &str) -> bool {
    path == HELPER_DIRECTORY || path.starts_with(&format!("{HELPER_DIRECTORY}/"))
}

/// Fingerprint precisely the execution-bearing fields checked by `matches`.
/// API defaults outside that projection are not execution authority.
pub(crate) fn execution_spec_digest(
    spec: &PodSpec,
    explicit_pull_secrets: bool,
) -> Result<String, KubernetesTaskError> {
    let normalize = |container: &Container| -> Result<serde_json::Value, KubernetesTaskError> {
        let mut value =
            serde_json::to_value(container).map_err(|_| KubernetesTaskError::Ownership)?;
        let object = value
            .as_object_mut()
            .ok_or(KubernetesTaskError::Ownership)?;
        object.retain(|key, _| {
            matches!(
                key.as_str(),
                "name"
                    | "image"
                    | "imagePullPolicy"
                    | "command"
                    | "args"
                    | "env"
                    | "envFrom"
                    | "resources"
                    | "workingDir"
                    | "volumeMounts"
                    | "volumeDevices"
                    | "securityContext"
                    | "lifecycle"
                    | "stdin"
                    | "tty"
            )
        });
        if let Some(resources) = object
            .get_mut("resources")
            .and_then(serde_json::Value::as_object_mut)
        {
            for kind in ["requests", "limits"] {
                if let Some(map) = resources
                    .get_mut(kind)
                    .and_then(serde_json::Value::as_object_mut)
                {
                    for quantity in map.values_mut() {
                        let number = quantity
                            .as_str()
                            .and_then(aiperf_core::kubernetes_contracts::quantity::nanounits)
                            .ok_or(KubernetesTaskError::Ownership)?;
                        *quantity = serde_json::Value::String(number.to_string());
                    }
                    if map.is_empty() {
                        resources.remove(kind);
                    }
                }
            }
        }
        Ok(value)
    };
    let containers = spec
        .containers
        .iter()
        .map(normalize)
        .collect::<Result<Vec<_>, _>>()?;
    let init = spec
        .init_containers
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(normalize)
        .collect::<Result<Vec<_>, _>>()?;
    let mut value = serde_json::json!({
        "containers": containers, "initContainers": init, "volumes": spec.volumes,
        "restartPolicy": spec.restart_policy, "automountServiceAccountToken": spec.automount_service_account_token,
        "enableServiceLinks": spec.enable_service_links, "hostNetwork": spec.host_network.unwrap_or(false),
        "hostPID": spec.host_pid.unwrap_or(false), "hostIPC": spec.host_ipc.unwrap_or(false),
        "shareProcessNamespace": spec.share_process_namespace.unwrap_or(false), "securityContext": spec.security_context,
        "nodeSelector": spec.node_selector, "ephemeralContainers": spec.ephemeral_containers.as_deref().unwrap_or_default(),
        "hostAliases": spec.host_aliases.as_deref().unwrap_or_default(), "runtimeClassName": spec.runtime_class_name,
    });
    if explicit_pull_secrets {
        value["imagePullSecrets"] = serde_json::to_value(&spec.image_pull_secrets)
            .map_err(|_| KubernetesTaskError::Ownership)?;
    }
    let bytes = serde_json::to_vec(&value).map_err(|_| KubernetesTaskError::Ownership)?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

pub(crate) enum CreatedPod {
    /// Authenticated successful response to this exact POST, before spec validation.
    Created(Box<Pod>),
    /// Conflict reconciliation must establish the complete original intent.
    Existing(Box<Pod>),
}

pub(crate) async fn create(
    api: &Api<Pod>,
    plan: &PodPlan,
) -> Result<CreatedPod, KubernetesTaskError> {
    let result = api.create(&PostParams::default(), &plan.pod).await;
    match result {
        Ok(pod) => Ok(CreatedPod::Created(Box::new(pod))),
        Err(kube::Error::Api(error)) if error.code == 409 => {
            let name = plan
                .pod
                .metadata
                .name
                .as_deref()
                .ok_or(KubernetesTaskError::Ownership)?;
            let pod = api
                .get(name)
                .await
                .map_err(|error| api_error("resolve create conflict", error))?;
            if !plan.matches(&pod) || pod.metadata.uid.as_deref().is_none_or(str::is_empty) {
                return Err(KubernetesTaskError::Ownership);
            }
            Ok(CreatedPod::Existing(Box::new(pod)))
        }
        // These API refusals do not persist the submitted Pod. Conflict is
        // resolved above; timeout and server/transport failures stay ambiguous.
        // Never turn diagnostic message text into quota/retry authority.
        Err(kube::Error::Api(error))
            if matches!(
                error.code,
                400 | 401 | 403 | 404 | 405 | 406 | 413 | 415 | 422 | 429
            ) =>
        {
            Err(KubernetesTaskError::DefiniteCreateRejection { code: error.code })
        }
        // Never replay an ambiguous POST; its durable intent remains fenced.
        Err(error) => Err(api_error("create", error)),
    }
}

pub(crate) async fn delete(
    api: &Api<Pod>,
    name: &str,
    uid: &str,
) -> Result<(), KubernetesTaskError> {
    api.delete(
        name,
        &DeleteParams {
            preconditions: Some(Preconditions {
                uid: Some(uid.into()),
                resource_version: None,
            }),
            ..Default::default()
        },
    )
    .await
    .map(|_| ())
    .map_err(|error| api_error("delete", error))
}

pub(crate) fn image_matches(observed: &str, expected: &RegistryImageIdentity) -> bool {
    observed
        .strip_prefix("docker-pullable://")
        .unwrap_or(observed)
        == expected.image_reference()
}

pub(crate) fn generation(pod: &Pod, plan: &PodPlan) -> Result<Option<String>, KubernetesTaskError> {
    if !plan.matches(pod) {
        return Err(KubernetesTaskError::Ownership);
    }
    if pod.metadata.deletion_timestamp.is_some() {
        return Err(KubernetesTaskError::Generation);
    }
    let Some(status) = &pod.status else {
        return Ok(None);
    };
    if matches!(status.phase.as_deref(), Some("Failed" | "Succeeded")) {
        return Err(KubernetesTaskError::Generation);
    }
    let Some(helpers) = &status.init_container_statuses else {
        return Ok(None);
    };
    if helpers.len() != 1 {
        return Err(KubernetesTaskError::Generation);
    }
    let helper = &helpers[0];
    if helper.name != HELPER_CONTAINER || helper.restart_count != 0 {
        return Err(KubernetesTaskError::Generation);
    }
    let Some(terminated) = helper
        .state
        .as_ref()
        .and_then(|state| state.terminated.as_ref())
    else {
        return Ok(None);
    };
    if terminated.exit_code != 0 || !image_matches(&helper.image_id, &plan.helper.image) {
        return Err(KubernetesTaskError::Generation);
    }
    let Some(containers) = &status.container_statuses else {
        return Ok(None);
    };
    if containers.len() != 1 {
        return Err(KubernetesTaskError::Generation);
    }
    let task = &containers[0];
    if task.name != plan.workload_container || task.restart_count != 0 {
        return Err(KubernetesTaskError::Generation);
    }
    if !task.image_id.is_empty() && !image_matches(&task.image_id, &plan.image) {
        return Err(KubernetesTaskError::Generation);
    }
    if !task.ready
        || task
            .state
            .as_ref()
            .and_then(|state| state.running.as_ref())
            .is_none()
    {
        return Ok(None);
    }
    if !image_matches(&task.image_id, &plan.image) {
        return Err(KubernetesTaskError::Generation);
    }
    let id = task
        .container_id
        .as_ref()
        .filter(|id| !id.is_empty())
        .ok_or(KubernetesTaskError::Generation)?;
    Ok(Some(id.clone()))
}
