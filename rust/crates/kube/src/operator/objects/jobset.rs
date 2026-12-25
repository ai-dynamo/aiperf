// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AIPerfJob JobSet manifest: one controller replicated job and one
//! worker-group replicated job.
//!
//! Mirrors the Python AIPerf `AIPerfJobSetSpec` and its jobset specs. The controller runs the native
//! `aiperf controller` role plus the native `aiperf --kube-results-sidecar`; the workers run the
//! native `aiperf worker-group` role. Both replicated jobs use Indexed
//! completion so the JobSet job-index label identifies each worker group.

use std::collections::BTreeMap;

use aiperf_core::cpython_compat::repr::{python_repr_str, value_is_truthy, value_repr, value_str};

use aiperf_core::kubernetes_contracts::vocabulary::{containers, kueue_labels, labels, ports};
use serde_json::{Map, Value, json};

use crate::operator::objects::BuildError;
use crate::operator::objects::environment::ManifestEnvironment;
use crate::operator::objects::jobset_helpers::{
    CONTROLLER_BOOTSTRAP_KEY, WORKER_BOOTSTRAP_KEY, apply_remote_dataset_startup_budget,
    bootstrap_copy_security_context, build_bootstrap_copy_init_container,
    build_bootstrap_private_volume, build_bootstrap_private_volume_mount, build_bootstrap_volume,
    build_controller_container_args, build_controller_container_env_vars, build_health_probe,
    build_remote_cache_init_container, build_security_context, build_shared_volumes,
    build_startup_probe, build_volume_mounts, build_worker_group_container_args,
    build_worker_group_container_env_vars, privilege_escalating_keys,
    uses_custom_remote_cache_storage_template,
};
use crate::operator::objects::names::{controller_dns_name, jobset_name};
use crate::operator::objects::placement::{PodTemplateConfig, SchedulingConfig, insert_truthy};

/// API version of the JobSet custom resource.
pub const JOBSET_API_VERSION: &str = "jobset.x-k8s.io/v1alpha2";

/// PodSpec keys `extra_pod_spec` may not set.
///
/// A raw merge of these would silently defeat the pod hardening applied here:
/// `securityContext` carries `runAsNonRoot`, the `host*` namespace shares break
/// pod isolation, and replacing `containers` wholesale drops the per-container
/// hardened security context.
pub const DENIED_EXTRA_POD_SPEC_KEYS: &[&str] = &[
    "securityContext",
    "containers",
    "hostNetwork",
    "hostPID",
    "hostIPC",
    "hostUsers",
];

/// CPU/memory resource mode for controller and worker pods.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ResourceMode {
    /// Requests equal limits (Guaranteed QoS).
    Guaranteed,
    /// Requests only, no limits (Burstable QoS); the default.
    #[default]
    Burstable,
    /// Omit the resources block entirely.
    None,
}

impl ResourceMode {
    /// Parse the CRD spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "guaranteed" => Some(Self::Guaranteed),
            "burstable" => Some(Self::Burstable),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    /// Whether this mode emits requests only.
    #[must_use]
    fn is_burstable(self) -> bool {
        matches!(self, Self::Burstable)
    }

    /// Whether this mode omits the resources block.
    #[must_use]
    fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
}

/// Pod restart policy for a replicated job.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RestartPolicy {
    /// Restart the container only on non-zero exit.
    OnFailure,
    /// Never restart the container.
    Never,
}

impl RestartPolicy {
    /// The Kubernetes spelling.
    #[must_use]
    fn as_str(self) -> &'static str {
        match self {
            Self::OnFailure => "OnFailure",
            Self::Never => "Never",
        }
    }
}

/// A container within a pod, rendered in the JobSet container-spec shape.
///
/// Optional fields are omitted from the rendered spec, matching the Python
/// model's `exclude_unset`/`exclude_none` serialization.
#[derive(Clone, Debug, Default)]
pub struct ContainerSpec {
    /// Container name.
    pub name: String,
    /// Container image.
    pub image: String,
    /// Image pull policy.
    pub image_pull_policy: Option<String>,
    /// Container command.
    pub command: Option<Vec<String>>,
    /// Container arguments.
    pub args: Option<Vec<String>>,
    /// Environment variables.
    pub env: Vec<Value>,
    /// Resource requests and limits.
    pub resources: Option<Value>,
    /// Volume mounts.
    pub volume_mounts: Vec<Value>,
    /// Container ports.
    pub ports: Option<Vec<Value>>,
    /// Startup probe.
    pub startup_probe: Option<Value>,
    /// Liveness probe.
    pub liveness_probe: Option<Value>,
    /// Readiness probe.
    pub readiness_probe: Option<Value>,
    /// Container security context.
    pub security_context: Option<Value>,
}

impl ContainerSpec {
    /// Render the Kubernetes container spec.
    #[must_use]
    pub fn to_k8s_spec(&self) -> Value {
        let mut spec = Map::new();
        spec.insert("name".to_owned(), Value::String(self.name.clone()));
        spec.insert("image".to_owned(), Value::String(self.image.clone()));
        if let Some(policy) = &self.image_pull_policy {
            spec.insert("imagePullPolicy".to_owned(), Value::String(policy.clone()));
        }
        if let Some(command) = &self.command {
            spec.insert("command".to_owned(), json!(command));
        }
        if let Some(args) = &self.args {
            spec.insert("args".to_owned(), json!(args));
        }
        spec.insert("env".to_owned(), Value::Array(self.env.clone()));
        if let Some(resources) = &self.resources {
            spec.insert("resources".to_owned(), resources.clone());
        }
        spec.insert(
            "volumeMounts".to_owned(),
            Value::Array(self.volume_mounts.clone()),
        );
        if let Some(ports) = &self.ports {
            spec.insert("ports".to_owned(), Value::Array(ports.clone()));
        }
        if let Some(probe) = &self.startup_probe {
            spec.insert("startupProbe".to_owned(), probe.clone());
        }
        if let Some(probe) = &self.liveness_probe {
            spec.insert("livenessProbe".to_owned(), probe.clone());
        }
        if let Some(probe) = &self.readiness_probe {
            spec.insert("readinessProbe".to_owned(), probe.clone());
        }
        if let Some(context) = &self.security_context {
            spec.insert("securityContext".to_owned(), context.clone());
        }
        Value::Object(spec)
    }
}

/// A replicated job within a JobSet.
#[derive(Clone, Debug)]
pub struct ReplicatedJobSpec {
    /// Replicated-job name.
    pub name: String,
    /// Number of replicas.
    pub replicas: i64,
    /// Containers in the pod.
    pub containers: Vec<ContainerSpec>,
    /// Pod volumes.
    pub volumes: Vec<Value>,
    /// Pod restart policy.
    pub restart_policy: RestartPolicy,
    /// Job backoff limit.
    pub backoff_limit: i64,
    /// TTL for the Job after completion; `None` omits the field.
    pub job_ttl_seconds: Option<i64>,
    /// Pod template configuration.
    pub pod_template: Option<PodTemplateConfig>,
    /// Job id used for pod labeling.
    pub job_id: Option<String>,
    /// Additional pod-template annotations.
    pub extra_annotations: BTreeMap<String, String>,
    /// Framework-owned init containers, already rendered.
    pub internal_init_containers: Vec<Value>,
}

impl ReplicatedJobSpec {
    /// Assemble the pod spec (containers, volumes, scheduling overrides).
    fn build_pod_spec(&self) -> Value {
        let mut pod_spec = Map::new();
        pod_spec.insert(
            "restartPolicy".to_owned(),
            Value::String(self.restart_policy.as_str().to_owned()),
        );
        pod_spec.insert(
            "containers".to_owned(),
            Value::Array(
                self.containers
                    .iter()
                    .map(ContainerSpec::to_k8s_spec)
                    .collect(),
            ),
        );
        pod_spec.insert("volumes".to_owned(), Value::Array(self.volumes.clone()));
        pod_spec.insert(
            "securityContext".to_owned(),
            merge_pod_security_context(None),
        );

        let mut init_containers: Vec<Value> = self
            .internal_init_containers
            .iter()
            .map(strip_nulls)
            .collect();
        let internal_init_count = init_containers.len();

        let Some(template) = &self.pod_template else {
            if !init_containers.is_empty() {
                pod_spec.insert("initContainers".to_owned(), Value::Array(init_containers));
            }
            return Value::Object(pod_spec);
        };

        // (pod-spec key, value) — truthy values copy straight through.
        let passthrough: [(&str, &Value); 11] = [
            ("nodeSelector", &json!(template.node_selector)),
            ("tolerations", &json!(template.tolerations)),
            ("affinity", &template.affinity),
            (
                "serviceAccountName",
                &template
                    .service_account_name
                    .as_ref()
                    .map_or(Value::Null, |value| json!(value)),
            ),
            (
                "priorityClassName",
                &template
                    .priority_class_name
                    .as_ref()
                    .map_or(Value::Null, |value| json!(value)),
            ),
            (
                "runtimeClassName",
                &template
                    .runtime_class_name
                    .as_ref()
                    .map_or(Value::Null, |value| json!(value)),
            ),
            (
                "schedulerName",
                &template
                    .scheduler_name
                    .as_ref()
                    .map_or(Value::Null, |value| json!(value)),
            ),
            (
                "topologySpreadConstraints",
                &json!(template.topology_spread_constraints),
            ),
            ("hostAliases", &json!(template.host_aliases)),
            (
                "dnsPolicy",
                &template
                    .dns_policy
                    .as_ref()
                    .map_or(Value::Null, |value| json!(value)),
            ),
            ("dnsConfig", &template.dns_config),
        ];
        for (key, value) in passthrough {
            insert_truthy(&mut pod_spec, key, value);
        }

        if !template.init_containers.is_empty() {
            init_containers.extend(build_user_init_containers(template));
        }
        if !init_containers.is_empty() {
            pod_spec.insert(
                "initContainers".to_owned(),
                Value::Array(init_containers.clone()),
            );
        }
        if !template.image_pull_secrets.is_empty() {
            pod_spec.insert(
                "imagePullSecrets".to_owned(),
                Value::Array(template.image_pull_secrets.clone()),
            );
        }
        if template.share_process_namespace {
            pod_spec.insert("shareProcessNamespace".to_owned(), Value::Bool(true));
        }
        if let Some(grace) = template.termination_grace_period_seconds {
            pod_spec.insert("terminationGracePeriodSeconds".to_owned(), json!(grace));
        }
        if value_is_truthy(&template.pod_security_context) {
            pod_spec.insert(
                "securityContext".to_owned(),
                merge_pod_security_context(Some(&template.pod_security_context)),
            );
        }
        if let Some(extra) = template.extra_pod_spec.as_object() {
            for (key, value) in extra {
                if key == "initContainers" {
                    if let Some(authored) = value.as_array() {
                        let mut merged = init_containers[..internal_init_count].to_vec();
                        merged.extend(authored.iter().cloned());
                        pod_spec.insert("initContainers".to_owned(), Value::Array(merged));
                    } else {
                        pod_spec.insert(key.clone(), value.clone());
                    }
                    continue;
                }
                if DENIED_EXTRA_POD_SPEC_KEYS.contains(&key.as_str()) {
                    continue;
                }
                pod_spec.insert(key.clone(), value.clone());
            }
        }
        if self.name != "controller" {
            // Custody follows the authored volume's contents and mount paths,
            // never its name. A credential replacement of a framework volume
            // must lose both the volume and every worker mount of that name.
            let credential_volumes: std::collections::BTreeSet<String> = {
                let volumes = template
                    .extra_pod_spec
                    .get("volumes")
                    .and_then(Value::as_array)
                    .map_or(&template.volumes[..], Vec::as_slice);
                let init_containers = template
                    .extra_pod_spec
                    .get("initContainers")
                    .and_then(Value::as_array)
                    .map_or(&template.init_containers[..], Vec::as_slice);
                crate::operator::objects::jobset_helpers::credential_volume_names(
                    volumes,
                    &template.volume_mounts,
                    &template.env,
                    init_containers,
                )
                .into_iter()
                .map(str::to_owned)
                .collect()
            };
            if let Some(volumes) = pod_spec.get_mut("volumes").and_then(Value::as_array_mut) {
                volumes.retain(|volume| {
                    volume
                        .get("name")
                        .and_then(Value::as_str)
                        .is_none_or(|name| !credential_volumes.contains(name))
                });
            }
            for container in pod_spec
                .get_mut("containers")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                if let Some(container_mounts) = container
                    .get_mut("volumeMounts")
                    .and_then(Value::as_array_mut)
                {
                    container_mounts.retain(|mount| {
                        mount
                            .get("name")
                            .and_then(Value::as_str)
                            .is_none_or(|name| !credential_volumes.contains(name))
                    });
                }
            }
            for container in pod_spec
                .get_mut("initContainers")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                crate::operator::objects::jobset_helpers::filter_worker_credential_container(
                    container,
                );
                if let Some(container_mounts) = container
                    .get_mut("volumeMounts")
                    .and_then(Value::as_array_mut)
                {
                    container_mounts.retain(|mount| {
                        mount
                            .get("name")
                            .and_then(Value::as_str)
                            .is_none_or(|name| !credential_volumes.contains(name))
                    });
                }
            }
        }
        Value::Object(pod_spec)
    }

    /// Merge annotations from the pod template and extras.
    fn build_pod_annotations(&self) -> BTreeMap<String, String> {
        let mut annotations = BTreeMap::new();
        if let Some(template) = &self.pod_template {
            annotations.extend(template.annotations.clone());
        }
        annotations.extend(self.extra_annotations.clone());
        annotations
    }

    /// Build pod labels with reserved AIPerf labels kept authoritative.
    fn build_pod_labels(&self) -> BTreeMap<String, String> {
        let mut pod_labels = BTreeMap::new();
        if let Some(template) = &self.pod_template {
            pod_labels.extend(template.labels.clone());
        }
        pod_labels.insert(labels::APP_KEY.to_owned(), labels::APP_VALUE.to_owned());
        if let Some(job_id) = &self.job_id {
            pod_labels.insert(labels::JOB_ID.to_owned(), job_id.clone());
        }
        pod_labels
    }

    /// Render the Kubernetes replicated-job spec after final storage validation.
    ///
    /// Rejects incomplete raw volume replacements and changed authority sources.
    pub fn to_k8s_spec(&self) -> Result<Value, BuildError> {
        let pod_spec = self.build_pod_spec();
        crate::operator::objects::jobset_helpers::validate_pod_volume_coherence(
            &pod_spec,
            &self.volumes,
        )?;
        let mut pod_metadata = Map::new();
        pod_metadata.insert("labels".to_owned(), json!(self.build_pod_labels()));
        let annotations = self.build_pod_annotations();
        if !annotations.is_empty() {
            pod_metadata.insert("annotations".to_owned(), json!(annotations));
        }

        let pod_template = json!({
            "spec": pod_spec,
            "metadata": Value::Object(pod_metadata),
        });

        let mut job_spec = Map::new();
        job_spec.insert("parallelism".to_owned(), json!(1));
        job_spec.insert("completions".to_owned(), json!(1));
        job_spec.insert("completionMode".to_owned(), json!("Indexed"));
        job_spec.insert("backoffLimit".to_owned(), json!(self.backoff_limit));
        job_spec.insert("template".to_owned(), pod_template);
        if let Some(ttl) = self.job_ttl_seconds {
            job_spec.insert("ttlSecondsAfterFinished".to_owned(), json!(ttl));
        }

        Ok(json!({
            "name": self.name,
            "replicas": self.replicas,
            "template": {"spec": Value::Object(job_spec)},
        }))
    }
}

/// Drop null-valued keys, matching the renderer's `if v is not None` filter.
fn strip_nulls(value: &Value) -> Value {
    let Some(map) = value.as_object() else {
        return value.clone();
    };
    Value::Object(
        map.iter()
            .filter(|(_, value)| !value.is_null())
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    )
}

/// Merge a user pod-level security context over the hardened baseline.
///
/// User keys win per key; the baseline dict itself is never mutated.
#[must_use]
pub fn merge_pod_security_context(user: Option<&Value>) -> Value {
    let mut merged = crate::operator::objects::environment::pod_security_context();
    if let Some(user) = user.and_then(Value::as_object) {
        let Some(target) = merged.as_object_mut() else {
            return merged;
        };
        for (key, value) in user {
            target.insert(key.clone(), value.clone());
        }
    }
    merged
}

/// Render user init containers with the hardened baseline as a default.
///
/// An init container that declares its own `securityContext` is passed through
/// untouched: privileged sysctl tweaks and root permission fixups are
/// legitimate init-container work, and per-key merging would produce
/// API-rejected combinations such as `privileged: true` with
/// `allowPrivilegeEscalation: false`. `readOnlyRootFilesystem` is dropped from
/// the default because init containers do not get AIPerf's writable emptyDir
/// layout and commonly write to the image filesystem. The audit warning the
/// oracle logs for such a pass-through is computed by
/// [`pod_template_audit_warnings`]; this crate performs no logging.
#[must_use]
pub fn build_user_init_containers(template: &PodTemplateConfig) -> Vec<Value> {
    let baseline = bootstrap_copy_security_context(template);
    template
        .init_containers
        .iter()
        .map(|container| {
            let Some(map) = container.as_object() else {
                return container.clone();
            };
            if map.contains_key("securityContext") {
                return container.clone();
            }
            let mut rendered = map.clone();
            rendered.insert("securityContext".to_owned(), baseline.clone());
            Value::Object(rendered)
        })
        .collect()
}

/// Volume source keys that hand a benchmark pod node-level state (the
/// oracle's `RISKY_VOLUME_SOURCE_KEYS`). These are NOT
/// denied: GPU benchmarking legitimately needs host mounts. They are
/// surfaced as warnings so an operator reading the logs can see what a
/// submitted job asked for.
const RISKY_VOLUME_SOURCE_KEYS: [&str; 7] = [
    "hostPath",
    "nfs",
    "iscsi",
    "cephfs",
    "glusterfs",
    "rbd",
    "flexVolume",
];

/// hostPath prefixes that expose node credentials, the container runtime, or
/// the kubelet's own state (the oracle's `SENSITIVE_HOST_PATH_PREFIXES`).
const SENSITIVE_HOST_PATH_PREFIXES: [&str; 11] = [
    "/",
    "/etc",
    "/root",
    "/home",
    "/boot",
    "/proc",
    "/var/run",
    "/run",
    "/var/lib/kubelet",
    "/var/lib/docker",
    "/var/lib/containerd",
];

/// The oracle's `_is_sensitive_host_path`.
fn is_sensitive_host_path(path: &str) -> bool {
    let trimmed = path.trim_end_matches('/');
    let normalized = if trimmed.is_empty() { "/" } else { trimmed };
    if normalized == "/" {
        return true;
    }
    // "/" is exact-match only above: every path starts with it, so treating
    // it as a prefix would flag benign mounts like /dev/shm.
    SENSITIVE_HOST_PATH_PREFIXES.iter().any(|prefix| {
        *prefix != "/"
            && (normalized == *prefix
                || normalized
                    .strip_prefix(*prefix)
                    .is_some_and(|rest| rest.starts_with('/')))
    })
}

/// Python's `str(sorted(map(str, items)))` list spelling for the capability
/// sets: each element stringified, sorted, then repr'd inside `[...]`.
fn py_str_list(items: &[Value]) -> String {
    let mut strings: Vec<String> = items.iter().map(value_str).collect();
    strings.sort();
    let rendered: Vec<String> = strings.iter().map(|item| python_repr_str(item)).collect();
    format!("[{}]", rendered.join(", "))
}

/// The oracle's `risky_security_context_details`:
/// short phrases naming each baseline-widening construct in `ctx`. Covers
/// the constructs that are deliberately *not* rejected: a benchmark pod
/// legitimately needs `SYS_ADMIN` for perf/profiling tooling, an unconfined
/// seccomp profile for GPU and tracing workloads, and a writable root
/// filesystem for tools that insist on writing outside a mounted volume.
fn risky_security_context_details(ctx: &Map<String, Value>) -> Vec<String> {
    let mut details = Vec::new();
    let offenders = privilege_escalating_keys(&Value::Object(ctx.clone()));
    if !offenders.is_empty() {
        let rendered = offenders
            .iter()
            .map(|key| format!("{key}={}", value_repr(&ctx[key.as_str()])))
            .collect::<Vec<_>>()
            .join(", ");
        details.push(format!("sets {rendered}"));
    }
    if let Some(capabilities) = ctx.get("capabilities").and_then(Value::as_object) {
        let added = capabilities
            .get("add")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if !added.is_empty() {
            details.push(format!("adds Linux capabilities {}", py_str_list(&added)));
        }
        if let Some(dropped) = capabilities.get("drop").and_then(Value::as_array)
            && !dropped.iter().any(|item| item.as_str() == Some("ALL"))
        {
            details.push(format!(
                "narrows the dropped capability set to {} instead of ALL",
                py_str_list(dropped)
            ));
        }
    }
    if ctx.get("readOnlyRootFilesystem") == Some(&Value::Bool(false)) {
        details.push("disables readOnlyRootFilesystem".to_owned());
    }
    if let Some(seccomp) = ctx.get("seccompProfile").and_then(Value::as_object) {
        let profile_type = seccomp.get("type").map_or_else(String::new, value_str);
        if !profile_type.is_empty() && profile_type != "RuntimeDefault" {
            details.push(format!(
                "sets seccompProfile.type={}",
                python_repr_str(&profile_type)
            ));
        }
    }
    details
}

/// The oracle's `risky_security_context_warnings`:
/// the single operator-facing warning for a widening securityContext
/// override, or `None` when the override does not widen the baseline.
fn risky_security_context_warnings(ctx: &Map<String, Value>, field_path: &str) -> Option<String> {
    let details = risky_security_context_details(ctx);
    if details.is_empty() {
        return None;
    }
    Some(format!(
        "{field_path}: {}. This is allowed - profiling, GPU, and tracing workloads \
         legitimately need it - but it widens the hardened container securityContext \
         AIPerf applies to every benchmark container.",
        details.join("; ")
    ))
}

/// The oracle's `risky_volume_warnings`: one
/// warning per user-supplied volume that reaches outside the pod sandbox.
fn risky_volume_warnings(volumes: &[Value], field_path: &str, warnings: &mut Vec<String>) {
    for (index, volume) in volumes.iter().enumerate() {
        let Some(volume) = volume.as_object() else {
            continue;
        };
        let name = match volume.get("name") {
            Some(value) => value_repr(value),
            None => python_repr_str("<unnamed>"),
        };
        let mut sources: Vec<&str> = RISKY_VOLUME_SOURCE_KEYS
            .iter()
            .copied()
            .filter(|source| volume.contains_key(*source))
            .collect();
        sources.sort_unstable();
        for source in sources {
            let detail = if source == "hostPath"
                && let Some(body) = volume.get("hostPath").and_then(Value::as_object)
            {
                let host_path = body
                    .get("path")
                    .map_or_else(|| "<unset>".to_owned(), value_str);
                let mut detail = format!(
                    "hostPath volume mounting node path {}",
                    python_repr_str(&host_path)
                );
                if is_sensitive_host_path(&host_path) {
                    detail.push_str(
                        " which exposes node credentials, the container runtime, or kubelet \
                         state to the benchmark pod",
                    );
                }
                detail
            } else {
                format!("{source} volume backed by storage outside the pod")
            };
            warnings.push(format!(
                "{field_path}[{index}] ({name}): {detail}. This is allowed - AIPerf benchmarks \
                 legitimately need host access - but it is not covered by AIPerf's pod hardening."
            ));
        }
    }
}

/// The oracle's `risky_init_container_warnings`:
/// one warning per init container that opts out of the hardened container
/// baseline by declaring its own `securityContext`.
fn risky_init_container_warnings(
    init_containers: &[Value],
    field_path: &str,
    warnings: &mut Vec<String>,
) {
    for (index, container) in init_containers.iter().enumerate() {
        let Some(container) = container.as_object() else {
            continue;
        };
        let Some(ctx) = container.get("securityContext").and_then(Value::as_object) else {
            continue;
        };
        let name = match container.get("name") {
            Some(value) => value_repr(value),
            None => python_repr_str("<unnamed>"),
        };
        let mut details = risky_security_context_details(ctx);
        if details.is_empty() {
            details.push(
                "supplies its own securityContext, so AIPerf's hardened container baseline \
                 is not applied to it"
                    .to_owned(),
            );
        }
        warnings.push(format!(
            "{field_path}[{index}] ({name}): {}. This is allowed - init containers exist for \
             sysctl tweaks and permission fixups - but the container runs outside AIPerf's \
             hardened baseline.",
            details.join("; ")
        ));
    }
}

/// The audit warnings the oracle logs for accepted baseline-widening
/// pod-template overrides: the `PodTemplateConfig` validators
/// plus the container-security-context merge-path
/// warning.
///
/// The security *rejection* stays where it is — contract admission refuses
/// privilege-escalating values, and
/// [`crate::operator::objects::jobset_helpers::build_security_context`] drops them as defense
/// in depth. These warnings are the audit trail for what was *accepted*:
/// hostPath and other node-level volumes, added or narrowed capabilities,
/// writable root filesystems, non-default seccomp profiles, and init
/// containers carrying their own security context. This crate is pure
/// builders and performs no logging, so the rendering caller emits each
/// warning (tagged with the job identity) once per render, keeping an
/// accepted override visible in the operator log the way the oracle's
/// per-(job, message) dedupe did.
///
/// Warnings compose in the oracle's `PodTemplateConfig` field order:
/// volumes, `containerSecurityContext`, `podSecurityContext`, then init
/// containers.
#[must_use]
pub fn pod_template_audit_warnings(template: &PodTemplateConfig) -> Vec<String> {
    let mut warnings = Vec::new();
    risky_volume_warnings(&template.volumes, "podTemplate.volumes", &mut warnings);
    if let Some(ctx) = template.container_security_context.as_object() {
        warnings.extend(risky_security_context_warnings(
            ctx,
            "podTemplate.containerSecurityContext",
        ));
    }
    if let Some(ctx) = template.pod_security_context.as_object() {
        warnings.extend(risky_security_context_warnings(
            ctx,
            "podTemplate.podSecurityContext",
        ));
    }
    risky_init_container_warnings(
        &template.init_containers,
        "podTemplate.initContainers",
        &mut warnings,
    );
    warnings
}

/// Specification for a complete AIPerfJob JobSet deployment.
#[derive(Clone, Debug)]
pub struct AIPerfJobSetSpec {
    /// JobSet name (`aiperf-<cr-name>`).
    pub name: String,
    /// Kubernetes namespace.
    pub namespace: String,
    /// Unique benchmark job id (the AIPerfJob name).
    pub job_id: String,
    /// Server-assigned AIPerfJob UID, fencing private material across name reuse.
    pub incarnation_uid: String,
    /// AIPerf container image.
    pub image: String,
    /// Image pull policy for all containers.
    pub image_pull_policy: Option<String>,
    /// CPU/memory resource mode.
    pub resource_mode: ResourceMode,
    /// Explicit operator-selected corpus listener, injected into the controller only.
    pub controller_hub_http_bind: Option<std::net::SocketAddr>,
    /// Whether this run prepares a remote dataset before accepting registrations.
    pub remote_dataset: bool,
    /// Number of worker pods.
    pub worker_replicas: i64,
    /// TTL after finished; `None` uses the environment default.
    pub ttl_seconds: Option<i64>,
    /// Preserve failed JobSet pod attempts for debugging.
    pub keep_failed_pods: bool,
    /// Pod template configuration.
    pub pod_template: PodTemplateConfig,
    /// Kueue scheduling configuration.
    pub scheduling: SchedulingConfig,
    /// Human-readable name label for the JobSet.
    pub name_label: Option<String>,
    /// Additional annotations for the JobSet metadata.
    pub extra_annotations: BTreeMap<String, String>,
    /// Manifest-affecting operator settings.
    pub environment: ManifestEnvironment,
}

impl AIPerfJobSetSpec {
    /// Build a spec for an AIPerfJob, deriving the JobSet name from the CR name.
    #[must_use]
    pub fn for_job(
        cr_name: &str,
        namespace: &str,
        incarnation_uid: &str,
        image: &str,
        environment: ManifestEnvironment,
    ) -> Self {
        Self {
            name: jobset_name(cr_name),
            namespace: namespace.to_owned(),
            job_id: cr_name.to_owned(),
            incarnation_uid: incarnation_uid.to_owned(),
            image: image.to_owned(),
            image_pull_policy: None,
            resource_mode: ResourceMode::default(),
            controller_hub_http_bind: None,
            remote_dataset: false,
            worker_replicas: 1,
            ttl_seconds: None,
            keep_failed_pods: false,
            pod_template: PodTemplateConfig::default(),
            scheduling: SchedulingConfig::default(),
            name_label: None,
            extra_annotations: BTreeMap::new(),
            environment,
        }
    }

    /// Size the controller container for a run whose controller lowers the
    /// corpus.
    ///
    /// A graph run's controller lowers the whole corpus (tokenizer, traces,
    /// compiled graph) to derive the distributed facts, and a legacy WEKA
    /// agentic replay controller additionally keeps that lowering for the
    /// whole run to drive it node by node. The routing-only controller default
    /// (`AIPERF_K8S_SYSTEM_CONTROLLER_*`, 192Mi out of the box) does not cover
    /// that. The worker pod sizing (`AIPERF_K8S_WORKER_POD_*`) is the
    /// operator's own statement of what one lowered copy of the run needs, and
    /// the controller holds that copy ON TOP OF its routing and merge state,
    /// so it takes the sum of both, CPU and memory. A quantity that does not
    /// parse falls back to the worker pod sizing alone.
    pub fn size_controller_for_corpus_lowering(&mut self) {
        use crate::operator::objects::resource_quota::{parse_cpu, parse_memory_bytes};
        let router = &self.environment.system_controller;
        let worker = &self.environment.worker_pod;
        let cpu = parse_cpu(&worker.cpu)
            .zip(parse_cpu(&router.cpu))
            // Sum whole millicores: `3.35 + 0.075` in f64 is 3.4250000000000003.
            .map(|(worker, router)| {
                format!(
                    "{}m",
                    (worker * 1000.0).round() as u64 + (router * 1000.0).round() as u64
                )
            });
        let memory = parse_memory_bytes(&worker.memory)
            .zip(parse_memory_bytes(&router.memory))
            .map(|(worker, router)| {
                format!("{}Mi", ((worker + router) / 1_048_576.0).ceil() as u64)
            });
        self.environment.system_controller =
            crate::operator::objects::environment::ResourceSettings {
                cpu: cpu.unwrap_or_else(|| worker.cpu.clone()),
                memory: memory.unwrap_or_else(|| worker.memory.clone()),
            };
    }

    /// The immutable bootstrap Secret is unique to this CR incarnation.
    ///
    /// Kubelets can retain an immutable Secret's projection while old pods are
    /// terminating. Reusing its name can give new pods the previous run's PSK,
    /// even though the API already serves the new Secret. Reconciliation of the
    /// same UID keeps one name; deleting and recreating the CR must not reuse it.
    #[must_use]
    pub fn run_bootstrap_secret_name(&self) -> String {
        crate::operator::objects::names::bootstrap_secret_name(&self.name, &self.incarnation_uid)
    }

    /// Queue name from the CR, falling back to the operator-wide default.
    fn resolved_queue_name(&self) -> Option<String> {
        self.scheduling
            .queue_name
            .clone()
            .filter(|name| !name.is_empty())
            .or_else(|| {
                let default = &self.environment.jobset.kueue_default_queue_name;
                (!default.is_empty()).then(|| default.clone())
            })
    }

    /// Build top-level JobSet labels (AIPerf, name, Kueue scheduling).
    ///
    /// Kueue queue-name and priority-class fall back to the operator-side
    /// defaults when not set on the CR, making Kueue gang-scheduling
    /// default-on for clusters that have Kueue installed and a named
    /// LocalQueue, without forcing per-CR opt-in.
    fn build_manifest_labels(&self) -> BTreeMap<String, String> {
        let mut labels_map = BTreeMap::new();
        labels_map.insert(labels::APP_KEY.to_owned(), labels::APP_VALUE.to_owned());
        labels_map.insert(labels::JOB_ID.to_owned(), self.job_id.clone());
        if let Some(name_label) = &self.name_label {
            labels_map.insert(labels::NAME.to_owned(), name_label.clone());
        }
        if let Some(queue_name) = self.resolved_queue_name() {
            labels_map.insert(kueue_labels::QUEUE_NAME.to_owned(), queue_name);
        }
        let priority_class = self
            .scheduling
            .priority_class
            .clone()
            .filter(|value| !value.is_empty())
            .or_else(|| {
                let default = &self.environment.jobset.kueue_default_priority_class;
                (!default.is_empty()).then(|| default.clone())
            });
        if let Some(priority_class) = priority_class {
            labels_map.insert(kueue_labels::PRIORITY_CLASS.to_owned(), priority_class);
        }
        labels_map
    }

    /// Resolve the top-level JobSet `ttlSecondsAfterFinished` value, if any.
    fn resolve_manifest_ttl(&self) -> Option<i64> {
        if self.keep_failed_pods {
            return None;
        }
        self.ttl_seconds
            .or(self.environment.jobset.ttl_seconds_after_finished)
    }

    /// Resolve controller/worker pod resources for this JobSet.
    fn resolve_pod_resources(
        &self,
        settings: &crate::operator::objects::environment::ResourceSettings,
    ) -> Option<Value> {
        if self.resource_mode.is_none() {
            return None;
        }
        Some(settings.to_k8s_resources(self.resource_mode.is_burstable()))
    }

    /// Build the single native `aiperf controller` container.
    fn create_controller_container(&self) -> ContainerSpec {
        let config_mount_path = &self.environment.jobset.config_mount_path;
        let mut volume_mounts = build_volume_mounts(&self.pod_template, true, config_mount_path);
        volume_mounts.push(build_bootstrap_private_volume_mount("bootstrap-controller"));
        let mut env = build_controller_container_env_vars(
            &self.job_id,
            &self.namespace,
            &self.pod_template,
            self.environment.ports.api_service,
        );
        if let Some(bind) = self.controller_hub_http_bind {
            // Preserve an authored override, including valueFrom. The runtime
            // validates it against the URL rather than silently broadening it.
            let name = "AIPERF_DISTRIBUTED_HUB_HTTP_BIND";
            if !env.iter().any(|entry| entry["name"] == name) {
                env.push(json!({"name": name, "value": bind.to_string()}));
            }
        }
        if self.remote_dataset {
            apply_remote_dataset_startup_budget(&mut env, &self.environment.health);
        }
        ContainerSpec {
            name: containers::CONTROLLER.to_owned(),
            image: self.image.clone(),
            image_pull_policy: self.image_pull_policy.clone(),
            command: Some(vec!["aiperf".to_owned()]),
            args: Some(build_controller_container_args(config_mount_path)),
            env,
            resources: self.resolve_pod_resources(&self.environment.system_controller),
            volume_mounts,
            ports: None,
            // The controller API answers `/healthz` independent of benchmark
            // lifecycle, so a kubelet restarts only a controller that has
            // stopped answering. Readiness is deliberately absent (as the
            // oracle's controller container): pod readiness must not gate the
            // headless-service DNS the worker groups register through.
            startup_probe: Some(build_startup_probe(
                self.environment.ports.api_service,
                "/healthz",
                &self.environment.health,
            )),
            liveness_probe: Some(build_health_probe(
                self.environment.ports.api_service,
                "/healthz",
                &self.environment.health,
            )),
            readiness_probe: None,
            security_context: Some(build_security_context(&self.pod_template)),
        }
    }

    /// Build the results-serving sidecar container.
    fn create_results_sidecar(&self) -> ContainerSpec {
        let ports = &self.environment.ports;
        let health = &self.environment.health;
        ContainerSpec {
            name: containers::RESULTS_SIDECAR.to_owned(),
            image: self.image.clone(),
            image_pull_policy: self.image_pull_policy.clone(),
            command: Some(vec![
                "aiperf".to_owned(),
                "--kube-results-sidecar".to_owned(),
            ]),
            args: None,
            env: vec![
                json!({"name": "AIPERF_RESULTS_DIR", "value": "/results"}),
                json!({
                    "name": ports::RESULTS_SIDECAR_PORT_ENV,
                    "value": ports.results_sidecar.to_string(),
                }),
                json!({
                    "name": "AIPERF_RESULTS_SIDECAR_LOG_LEVEL",
                    "value": self.environment.results_sidecar_log_level,
                }),
            ],
            resources: self.resolve_pod_resources(&self.environment.results_sidecar),
            volume_mounts: vec![
                json!({"name": "results", "mountPath": "/results", "readOnly": true}),
                json!({"name": "tmp", "mountPath": "/tmp"}),
            ],
            ports: Some(vec![json!({
                "containerPort": ports.results_sidecar,
                "name": "results",
            })]),
            startup_probe: Some(build_startup_probe(
                ports.results_sidecar,
                "/healthz",
                health,
            )),
            liveness_probe: Some(build_health_probe(
                ports.results_sidecar,
                "/healthz",
                health,
            )),
            readiness_probe: Some(build_health_probe(
                ports.results_sidecar,
                "/healthz",
                health,
            )),
            security_context: Some(build_security_context(&self.pod_template)),
        }
    }

    /// Build the single native `aiperf worker-group` container.
    fn create_worker_group_container(&self, controller_dns: &str) -> ContainerSpec {
        let mut volume_mounts = build_volume_mounts(
            &self.pod_template,
            false,
            &self.environment.jobset.config_mount_path,
        );
        volume_mounts.push(build_bootstrap_private_volume_mount(
            "bootstrap-worker-group",
        ));
        let mut env = build_worker_group_container_env_vars(
            &self.job_id,
            &self.namespace,
            &self.pod_template,
            controller_dns,
            self.worker_replicas,
        );
        if self.remote_dataset {
            apply_remote_dataset_startup_budget(&mut env, &self.environment.health);
        }
        ContainerSpec {
            name: containers::WORKER_GROUP.to_owned(),
            image: self.image.clone(),
            image_pull_policy: self.image_pull_policy.clone(),
            command: Some(vec!["aiperf".to_owned()]),
            args: Some(build_worker_group_container_args()),
            env,
            resources: self.resolve_pod_resources(&self.environment.worker_pod),
            volume_mounts,
            ports: None,
            startup_probe: None,
            liveness_probe: None,
            readiness_probe: None,
            security_context: Some(build_security_context(&self.pod_template)),
        }
    }

    /// Build the controller replicated-job spec with prometheus annotations.
    fn build_controller_replicated_job(
        &self,
        volumes: Vec<Value>,
    ) -> Result<ReplicatedJobSpec, BuildError> {
        let init_container = build_bootstrap_copy_init_container(
            "bootstrap-controller-copy",
            &self.image,
            self.image_pull_policy.as_deref(),
            "bootstrap-controller",
            Some(crate::operator::objects::jobset_helpers::BOOTSTRAP_FILE_NAME),
            None,
            &[],
            Some(&bootstrap_copy_security_context(&self.pod_template)),
        )?;
        let mut all_volumes = volumes;
        all_volumes.push(build_bootstrap_volume(
            "bootstrap-controller",
            &self.run_bootstrap_secret_name(),
            CONTROLLER_BOOTSTRAP_KEY,
        ));
        all_volumes.push(build_bootstrap_private_volume("bootstrap-controller"));

        let mut extra_annotations = BTreeMap::new();
        extra_annotations.insert("prometheus.io/scrape".to_owned(), "true".to_owned());
        // The scrape port must be the port the controller API actually binds.
        // The same resolved value reaches the controller container as
        // `AIPERF_K8S_PORT_API_SERVICE`, and the role binds exactly that, so an
        // override moves the annotation, the bind, and the operator's own
        // progress client together instead of leaving the annotation on a dead
        // port.
        extra_annotations.insert(
            "prometheus.io/port".to_owned(),
            self.environment.ports.api_service.to_string(),
        );
        extra_annotations.insert("prometheus.io/path".to_owned(), "/metrics".to_owned());

        Ok(ReplicatedJobSpec {
            name: "controller".to_owned(),
            replicas: 1,
            containers: vec![
                self.create_controller_container(),
                self.create_results_sidecar(),
            ],
            volumes: all_volumes,
            restart_policy: RestartPolicy::Never,
            backoff_limit: self.environment.jobset.controller_backoff_limit,
            job_ttl_seconds: None,
            pod_template: Some(self.pod_template.clone()),
            job_id: Some(self.job_id.clone()),
            extra_annotations,
            // Both roles retain a safe default cache (for example tokenizer
            // recovery), but only the controller acquires the remote dataset.
            // Authored storage is preprovisioned and must never be initialized.
            internal_init_containers: (!uses_custom_remote_cache_storage_template(
                &self.pod_template,
            ))
            .then(|| {
                build_remote_cache_init_container(
                    &self.image,
                    self.image_pull_policy.as_deref(),
                    &build_security_context(&self.pod_template),
                )
            })
            .into_iter()
            .chain(std::iter::once(init_container))
            .collect(),
        })
    }

    /// Build the workers replicated-job spec.
    fn build_worker_replicated_job(
        &self,
        volumes: Vec<Value>,
        controller_dns: &str,
    ) -> Result<ReplicatedJobSpec, BuildError> {
        let init_container = build_bootstrap_copy_init_container(
            "bootstrap-worker-group-copy",
            &self.image,
            self.image_pull_policy.as_deref(),
            "bootstrap-worker-group",
            Some(crate::operator::objects::jobset_helpers::BOOTSTRAP_FILE_NAME),
            None,
            &[],
            Some(&bootstrap_copy_security_context(&self.pod_template)),
        )?;
        let mut all_volumes = volumes;
        all_volumes.push(build_bootstrap_volume(
            "bootstrap-worker-group",
            &self.run_bootstrap_secret_name(),
            WORKER_BOOTSTRAP_KEY,
        ));
        all_volumes.push(build_bootstrap_private_volume("bootstrap-worker-group"));

        Ok(ReplicatedJobSpec {
            name: "workers".to_owned(),
            replicas: self.worker_replicas,
            containers: vec![self.create_worker_group_container(controller_dns)],
            volumes: all_volumes,
            restart_policy: RestartPolicy::OnFailure,
            backoff_limit: self.environment.jobset.worker_backoff_limit,
            // Workers are ephemeral and must be garbage-collected immediately
            // once the benchmark ends; the outer JobSet carries the real TTL.
            job_ttl_seconds: if self.keep_failed_pods { None } else { Some(0) },
            pod_template: Some(self.pod_template.clone()),
            job_id: Some(self.job_id.clone()),
            extra_annotations: BTreeMap::new(),
            // Both roles retain a safe default cache (for example tokenizer
            // recovery), but only the controller acquires the remote dataset.
            // Authored storage is preprovisioned and must never be initialized.
            internal_init_containers: (!uses_custom_remote_cache_storage_template(
                &self.pod_template,
            ))
            .then(|| {
                build_remote_cache_init_container(
                    &self.image,
                    self.image_pull_policy.as_deref(),
                    &build_security_context(&self.pod_template),
                )
            })
            .into_iter()
            .chain(std::iter::once(init_container))
            .collect(),
        })
    }

    /// Generate the complete JobSet Kubernetes manifest.
    ///
    /// # Errors
    ///
    /// Returns [`BuildError::InvalidJobSetName`] or
    /// [`BuildError::InvalidNamespace`] when the controller DNS name cannot be
    /// built from this spec's name and namespace.
    pub fn to_k8s_manifest(&self) -> Result<Value, BuildError> {
        let controller_dns = controller_dns_name(&self.name, &self.namespace)?;
        let controller_volumes = build_shared_volumes(&self.name, &self.pod_template, true);
        let worker_volumes = build_shared_volumes(&self.name, &self.pod_template, false);

        let controller_job = self.build_controller_replicated_job(controller_volumes)?;
        let worker_job = self.build_worker_replicated_job(worker_volumes, &controller_dns)?;

        let mut metadata = Map::new();
        metadata.insert("name".to_owned(), Value::String(self.name.clone()));
        metadata.insert(
            "namespace".to_owned(),
            Value::String(self.namespace.clone()),
        );
        metadata.insert("labels".to_owned(), json!(self.build_manifest_labels()));
        if !self.extra_annotations.is_empty() {
            metadata.insert("annotations".to_owned(), json!(self.extra_annotations));
        }

        let mut spec = Map::new();
        spec.insert("network".to_owned(), json!({"enableDNSHostnames": true}));
        spec.insert(
            "successPolicy".to_owned(),
            json!({"operator": "All", "targetReplicatedJobs": ["controller"]}),
        );
        spec.insert(
            "replicatedJobs".to_owned(),
            json!([controller_job.to_k8s_spec()?, worker_job.to_k8s_spec()?]),
        );

        // Kueue requires JobSets to start suspended; it unsuspends after
        // admission. This must use the same resolver as the queue label.
        if self.resolved_queue_name().is_some() {
            spec.insert("suspend".to_owned(), Value::Bool(true));
        }
        if let Some(ttl) = self.resolve_manifest_ttl() {
            spec.insert("ttlSecondsAfterFinished".to_owned(), json!(ttl));
        }

        Ok(json!({
            "apiVersion": JOBSET_API_VERSION,
            "kind": "JobSet",
            "metadata": Value::Object(metadata),
            "spec": Value::Object(spec),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn golden(name: &str) -> Value {
        let text = match name {
            "jobset_minimal" => {
                include_str!("../../../tests/operator_objects/golden/jobset_minimal.json")
            }
            "jobset_rich" => {
                include_str!("../../../tests/operator_objects/golden/jobset_rich.json")
            }
            "jobset_keepfailed" => {
                include_str!("../../../tests/operator_objects/golden/jobset_keepfailed.json")
            }
            other => panic!("unknown golden {other}"),
        };
        serde_json::from_str(text).expect("golden is valid JSON")
    }

    fn minimal_spec() -> AIPerfJobSetSpec {
        AIPerfJobSetSpec {
            name: "aiperf-bench".to_owned(),
            namespace: "bench".to_owned(),
            job_id: "bench".to_owned(),
            incarnation_uid: "uid".to_owned(),
            image: "img:1".to_owned(),
            image_pull_policy: None,
            resource_mode: ResourceMode::Burstable,
            controller_hub_http_bind: None,
            remote_dataset: false,
            worker_replicas: 1,
            ttl_seconds: None,
            keep_failed_pods: false,
            pod_template: PodTemplateConfig::default(),
            scheduling: SchedulingConfig::default(),
            name_label: None,
            extra_annotations: BTreeMap::new(),
            environment: ManifestEnvironment::default(),
        }
    }

    fn declare_framework_volumes_in_raw_fixture(spec: &mut AIPerfJobSetSpec) {
        let mut baseline = spec.clone();
        baseline.pod_template = PodTemplateConfig::default();
        let controller = baseline
            .build_controller_replicated_job(build_shared_volumes(
                &baseline.name,
                &baseline.pod_template,
                true,
            ))
            .unwrap();
        let worker = baseline
            .build_worker_replicated_job(
                build_shared_volumes(&baseline.name, &baseline.pod_template, false),
                "controller.test",
            )
            .unwrap();
        let raw = spec.pod_template.extra_pod_spec["volumes"]
            .as_array_mut()
            .unwrap();
        for volume in controller.volumes.into_iter().chain(worker.volumes) {
            if !raw
                .iter()
                .any(|authored| authored["name"] == volume["name"])
            {
                raw.push(volume);
            }
        }
    }

    #[test]
    fn raw_volume_replacement_is_complete_and_never_resurrects_omissions() {
        for raw in [json!([]), json!([{"name": "unrelated", "emptyDir": {}}])] {
            let mut spec = minimal_spec();
            spec.remote_dataset = true;
            spec.pod_template.extra_pod_spec = json!({"volumes": raw});
            let controller = spec
                .build_controller_replicated_job(build_shared_volumes(
                    &spec.name,
                    &spec.pod_template,
                    true,
                ))
                .unwrap();
            assert_eq!(controller.build_pod_spec()["volumes"], raw);
            let error = spec
                .to_k8s_manifest()
                .expect_err("omitted framework mounts must reject");
            assert!(matches!(error, BuildError::MissingPodVolume { .. }));
            assert!(error.to_string().contains("volume"));
        }
        let mut spec = minimal_spec();
        spec.pod_template.extra_pod_spec =
            json!({"volumes": [{"name": "tmp", "emptyDir": {"medium": "Memory"}}]});
        declare_framework_volumes_in_raw_fixture(&mut spec);
        let manifest = spec
            .to_k8s_manifest()
            .expect("explicit complete replacement");
        for job in manifest["spec"]["replicatedJobs"].as_array().unwrap() {
            let volumes = job["template"]["spec"]["template"]["spec"]["volumes"]
                .as_array()
                .unwrap();
            assert_eq!(
                volumes
                    .iter()
                    .find(|volume| volume["name"] == "tmp")
                    .unwrap()["emptyDir"]["medium"],
                "Memory"
            );
        }
    }

    #[test]
    fn remote_cache_init_uses_effective_workload_identity() {
        let mut spec = minimal_spec();
        spec.remote_dataset = true;
        spec.image_pull_policy = Some("Never".to_owned());
        spec.pod_template.container_security_context =
            json!({"runAsUser": 1500, "runAsGroup": 1600});
        spec.pod_template.pod_security_context = json!({"fsGroup": 1700});
        let manifest = spec.to_k8s_manifest().expect("valid");
        for job_name in ["controller", "workers"] {
            let pod = &manifest["spec"]["replicatedJobs"]
                .as_array()
                .expect("replicated jobs")
                .iter()
                .find(|job| job["name"] == job_name)
                .expect("replicated job")["template"]["spec"]["template"]["spec"];
            let init = pod["initContainers"]
                .as_array()
                .expect("init containers")
                .iter()
                .find(|container| container["name"] == "remote-cache-init")
                .expect("both roles have a private default cache without root init");
            assert_eq!(init["imagePullPolicy"], "Never");
            assert_eq!(init["securityContext"]["runAsNonRoot"], true);
            assert_eq!(init["securityContext"]["runAsUser"], 1500);
            assert_eq!(init["securityContext"]["runAsGroup"], 1600);
            assert_eq!(
                init["securityContext"]["capabilities"],
                json!({"drop": ["ALL"]})
            );
            assert_eq!(init["command"][4], "/cache/private");
            assert!(init.get("env").is_none());
        }
    }

    #[test]
    fn unrelated_extra_pod_spec_keeps_workload_owned_default_cache() {
        let mut spec = minimal_spec();
        spec.remote_dataset = true;
        spec.pod_template = PodTemplateConfig::from_value(&json!({
            "extraPodSpec": {"dnsPolicy": "ClusterFirst"}
        }));
        let manifest = spec.to_k8s_manifest().expect("valid");
        let pod = &manifest["spec"]["replicatedJobs"]
            .as_array()
            .expect("replicated jobs")
            .iter()
            .find(|job| job["name"] == "controller")
            .expect("controller job")["template"]["spec"]["template"]["spec"];
        assert_eq!(pod["dnsPolicy"], "ClusterFirst");
        assert!(
            pod["volumes"]
                .as_array()
                .expect("volumes")
                .contains(&json!({"name": "remote-cache", "emptyDir": {}}),)
        );
        let init = pod["initContainers"]
            .as_array()
            .expect("init containers")
            .iter()
            .find(|container| container["name"] == "remote-cache-init")
            .expect("unrelated pod fields must not suppress default cache init");
        assert_eq!(init["securityContext"]["runAsNonRoot"], true);
        assert_eq!(init["securityContext"]["runAsUser"], 1000);
        assert_eq!(init["command"][4], "/cache/private");
        let workload = pod["containers"]
            .as_array()
            .expect("workload containers")
            .iter()
            .find(|container| container["name"] == containers::CONTROLLER)
            .expect("controller workload");
        assert_eq!(workload["securityContext"]["runAsNonRoot"], true);
        assert_eq!(workload["securityContext"]["runAsUser"], 1000);
        assert_eq!(workload["securityContext"]["runAsGroup"], 1000);
        assert!(
            workload["volumeMounts"]
                .as_array()
                .expect("mounts")
                .iter()
                .any(|mount| mount["name"] == "remote-cache"
                    && mount["mountPath"] == "/run/aiperf/remote-cache"
                    && mount["subPath"] == "private")
        );
        assert!(
            workload["env"]
                .as_array()
                .expect("environment")
                .iter()
                .any(|entry| entry["name"] == "AIPERF_DATASET_REMOTE_CACHE_DIR"
                    && entry["value"] == "/run/aiperf/remote-cache")
        );
    }

    #[test]
    fn custom_remote_cache_storage_gets_no_framework_init() {
        for template in [
            json!({"env": [{"name": "AIPERF_DATASET_REMOTE_CACHE_DIR", "value": "/mnt/custom"}]}),
            json!({"volumes": [{"name": "custom", "persistentVolumeClaim": {"claimName": "remote"}}], "volumeMounts": [{"name": "custom", "mountPath": "/run/aiperf/remote-cache", "readOnly": true, "subPath": "nested"}]}),
            json!({"volumes": [{"name": "remote-cache", "persistentVolumeClaim": {"claimName": "remote"}}]}),
        ] {
            let mut spec = minimal_spec();
            spec.remote_dataset = true;
            spec.pod_template = PodTemplateConfig::from_value(&template);
            let manifest = spec.to_k8s_manifest().expect("valid");
            let jobs = manifest["spec"]["replicatedJobs"].as_array().unwrap();
            assert!(
                jobs.iter().all(|job| {
                    job["template"]["spec"]["template"]["spec"]["initContainers"]
                        .as_array()
                        .is_none_or(|containers| {
                            containers
                                .iter()
                                .all(|container| container["name"] != "remote-cache-init")
                        })
                }),
                "custom storage must not receive framework init: {template}"
            );
            for job in jobs {
                let pod = &job["template"]["spec"]["template"]["spec"];
                for container in pod["containers"].as_array().unwrap() {
                    for mount in container["volumeMounts"].as_array().unwrap() {
                        if mount["name"] == "remote-cache" {
                            assert!(
                                mount.get("subPath").is_none(),
                                "custom storage must not require an uninitialized private subPath"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn nonrendered_nested_cache_fields_keep_controller_init() {
        for template in [
            json!({"extraPodSpec": {"env": [{"name": "AIPERF_DATASET_REMOTE_CACHE_DIR", "value": "/mnt/custom"}]}}),
            json!({"extraPodSpec": {"volumeMounts": [{"name": "custom", "mountPath": "/run/aiperf/remote-cache"}]}}),
        ] {
            let mut spec = minimal_spec();
            spec.remote_dataset = true;
            spec.pod_template = PodTemplateConfig::from_value(&template);
            let manifest = spec.to_k8s_manifest().expect("valid");
            let controller = manifest["spec"]["replicatedJobs"]
                .as_array()
                .unwrap()
                .iter()
                .find(|job| job["name"] == "controller")
                .expect("controller job");
            assert!(
                controller["template"]["spec"]["template"]["spec"]["initContainers"]
                    .as_array()
                    .is_some_and(|containers| {
                        containers
                            .iter()
                            .any(|container| container["name"] == "remote-cache-init")
                    }),
                "a non-rendered nested field must not suppress controller init: {template}"
            );
        }
    }

    #[test]
    fn worker_init_containers_filter_local_credential_env_and_mounts() {
        let mut spec = minimal_spec();
        spec.pod_template = PodTemplateConfig::from_value(&json!({
            "volumes": [
                {"name": "hf-init", "secret": {"secretName": "hf"}},
                {"name": "aws-init", "secret": {"secretName": "aws"}}
            ],
            "initContainers": [{
                "name": "credential-init",
                "env": [
                    {"name": "HF_TOKEN_PATH", "value": "/mnt/hf-init/token"},
                    {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf", "key": "token"}}},
                    {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/mnt/aws-init/credentials"},
                    {"name": "AWS_SECRET_ACCESS_KEY", "valueFrom": {"secretKeyRef": {"name": "aws", "key": "secret"}}},
                    {"name": "AIPERF_INJECTED_DATASET_URLS", "valueFrom": {"secretKeyRef": {"name": "dataset", "key": "urls"}}},
                    {"name": "SHARED_CONFIG", "value": "kept"}
                ],
                "envFrom": [
                    {"secretRef": {"name": "dataset-credentials"}},
                    {"configMapRef": {"name": "shared-config"}}
                ],
                "volumeMounts": [
                    {"name": "hf-init", "mountPath": "/mnt/hf-init/token", "subPath": "token"},
                    {"name": "aws-init", "mountPath": "/mnt/aws-init/credentials", "subPath": "credentials"}
                ]
            }]
        }));
        let manifest = spec.to_k8s_manifest().expect("valid");
        for job_name in ["controller", "workers"] {
            let pod = &manifest["spec"]["replicatedJobs"]
                .as_array()
                .expect("replicated jobs")
                .iter()
                .find(|job| job["name"] == job_name)
                .expect("replicated job")["template"]["spec"]["template"]["spec"];
            let init = pod["initContainers"]
                .as_array()
                .expect("init containers")
                .iter()
                .find(|container| container["name"] == "credential-init")
                .expect("authored init container");
            let volumes = pod["volumes"].as_array().expect("volumes");
            let env = init["env"].as_array().expect("init env");
            let env_from = init["envFrom"].as_array().expect("init envFrom");
            let mounts = init["volumeMounts"].as_array().expect("init mounts");
            assert!(env.iter().any(|entry| entry["name"] == "SHARED_CONFIG"));
            assert!(
                env_from
                    .iter()
                    .any(|entry| entry.get("configMapRef").is_some())
            );
            if job_name == "workers" {
                assert!(
                    env_from
                        .iter()
                        .all(|entry| entry.get("secretRef").is_none())
                );
            } else {
                assert!(
                    env_from
                        .iter()
                        .any(|entry| entry.get("secretRef").is_some())
                );
            }
            if job_name == "controller" {
                for name in ["hf-init", "aws-init"] {
                    assert!(volumes.iter().any(|volume| volume["name"] == name));
                    assert!(mounts.iter().any(|mount| mount["name"] == name));
                }
                for name in [
                    "HF_TOKEN_PATH",
                    "AWS_SHARED_CREDENTIALS_FILE",
                    "AWS_SECRET_ACCESS_KEY",
                    "AIPERF_INJECTED_DATASET_URLS",
                ] {
                    assert!(env.iter().any(|entry| entry["name"] == name));
                }
            } else {
                assert!(env.iter().any(|entry| entry["name"] == "HF_TOKEN"));
                for name in ["HF_TOKEN_PATH", "AIPERF_INJECTED_DATASET_URLS"] {
                    assert!(!env.iter().any(|entry| entry["name"] == name));
                }
                for name in ["AWS_SHARED_CREDENTIALS_FILE", "AWS_SECRET_ACCESS_KEY"] {
                    assert!(
                        env.iter().any(|entry| entry["name"] == name),
                        "{name} must remain available for endpoint SigV4 on workers"
                    );
                }
                assert!(!volumes.iter().any(|volume| volume["name"] == "hf-init"));
                assert!(!mounts.iter().any(|mount| mount["name"] == "hf-init"));
                // The init container's envFrom keys are not statically known, so
                // its Secret mounts fail closed on workers even for AWS paths.
                assert!(!volumes.iter().any(|volume| volume["name"] == "aws-init"));
                assert!(!mounts.iter().any(|mount| mount["name"] == "aws-init"));
            }
        }
    }

    #[test]
    fn worker_custody_has_no_framework_volume_name_exemption() {
        for name in [
            "results",
            "tmp",
            "remote-cache",
            "config",
            "bootstrap-worker-group",
            "bootstrap-worker-group-private",
        ] {
            for use_extra in [false, true] {
                let mut spec = minimal_spec();
                let volumes = json!([{"name": name, "secret": {"secretName": "dataset"}}]);
                let mut template = json!({
                    "env": [{"name": "HF_TOKEN_PATH", "value": "/dataset-token/token"}],
                    "volumeMounts": [{"name": name, "mountPath": "/dataset-token"}],
                    "initContainers": [{
                        "name": "authored-init",
                        "volumeMounts": [{"name": name, "mountPath": "/dataset-token"}]
                    }]
                });
                if use_extra {
                    template["extraPodSpec"] = json!({"volumes": volumes});
                } else {
                    template["volumes"] = volumes;
                }
                spec.pod_template = PodTemplateConfig::from_value(&template);
                assert!(
                    spec.to_k8s_manifest().is_err(),
                    "credential storage cannot replace required framework storage"
                );
                let controller = spec
                    .build_controller_replicated_job(build_shared_volumes(
                        &spec.name,
                        &spec.pod_template,
                        true,
                    ))
                    .unwrap();
                let worker = spec
                    .build_worker_replicated_job(
                        build_shared_volumes(&spec.name, &spec.pod_template, false),
                        "controller.test",
                    )
                    .unwrap();
                // Inspect the final custody pass before the public renderer
                // rejects its now-incomplete required storage. No Secret is restored.
                for (job_name, pod) in [
                    ("controller", controller.build_pod_spec()),
                    ("workers", worker.build_pod_spec()),
                ] {
                    let has_secret = pod["volumes"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|volume| volume["name"] == name && volume.get("secret").is_some());
                    if job_name == "controller" {
                        assert!(has_secret, "controller keeps {name}, extra={use_extra}");
                        continue;
                    }
                    assert!(!has_secret, "worker withheld {name}, extra={use_extra}");
                    for field in ["containers", "initContainers"] {
                        for container in pod[field].as_array().into_iter().flatten() {
                            assert!(
                                container["volumeMounts"]
                                    .as_array()
                                    .into_iter()
                                    .flatten()
                                    .all(|mount| mount["name"] != name),
                                "worker mount leaked {name}, extra={use_extra}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn alternate_hf_token_preserves_default_cache_in_full_worker_manifest() {
        let mut spec = minimal_spec();
        spec.pod_template = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf", "key": "token"}}}
            ],
            "volumes": [
                {"name": "hf-cache", "persistentVolumeClaim": {"claimName": "hf-cache"}}
            ],
            "volumeMounts": [
                {"name": "hf-cache", "mountPath": "/tmp/aiperf/hf_home"}
            ]
        }));
        let manifest = spec.to_k8s_manifest().expect("valid");
        let pod = &manifest["spec"]["replicatedJobs"]
            .as_array()
            .expect("replicated jobs")
            .iter()
            .find(|job| job["name"] == "workers")
            .expect("worker job")["template"]["spec"]["template"]["spec"];
        assert!(
            pod["initContainers"]
                .as_array()
                .expect("init containers")
                .iter()
                .any(|container| container["name"] == "bootstrap-worker-group-copy")
        );
        assert!(
            pod["volumes"]
                .as_array()
                .expect("volumes")
                .iter()
                .any(|volume| volume["name"] == "hf-cache")
        );
        assert!(
            pod["containers"][0]["volumeMounts"]
                .as_array()
                .expect("worker mounts")
                .iter()
                .any(|mount| mount["name"] == "hf-cache")
        );
    }

    #[test]
    fn final_extra_pod_spec_filters_dataset_mounts_but_preserves_tls_and_cache() {
        let mut spec = minimal_spec();
        spec.remote_dataset = true;
        spec.pod_template = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": "HF_TOKEN_PATH", "value": "/mnt/hf-secret"},
                {"name": "AWS_WEB_IDENTITY_TOKEN_FILE", "value": "/mnt/hf-host"},
                {"name": "AWS_CONFIG_FILE", "value": "/mnt/hf-csi"}
            ],
            "initContainers": [{
                "name": "init-tls",
                "volumeMounts": [
                    {"name": "hf-secret", "mountPath": "/mnt/hf-secret"},
                    {"name": "tls-secret", "mountPath": "/certs"},
                    {"name": "remote-cache", "mountPath": "/run/aiperf/remote-cache"}
                ]
            }],
            "extraPodSpec": {
                "volumes": [
                    {"name": "hf-secret", "secret": {"secretName": "hf"}},
                    {"name": "tls-secret", "persistentVolumeClaim": {"claimName": "tls"}},
                    {"name": "init-only-hf", "secret": {"secretName": "init-hf"}}
                ],
                "initContainers": [{
                    "name": "extra-init",
                    "env": [
                        {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/mnt/init-only-hf"},
                        {"name": "AWS_SECRET_ACCESS_KEY", "valueFrom": {"secretKeyRef": {"name": "aws", "key": "secret"}}}
                    ],
                    "envFrom": [
                        {"secretRef": {"name": "extra-dataset-credentials"}},
                        {"configMapRef": {"name": "extra-shared-config"}}
                    ],
                    "volumeMounts": [
                        {"name": "hf-secret", "mountPath": "/mnt/hf-secret"},
                        {"name": "tls-secret", "mountPath": "/certs"},
                        {"name": "init-only-hf", "mountPath": "/mnt/init-only-hf"}
                    ]
                }]
            }
        }));
        declare_framework_volumes_in_raw_fixture(&mut spec);
        let manifest = spec
            .to_k8s_manifest()
            .expect("valid explicit full replacement");
        for job_name in ["controller", "workers"] {
            let pod = &manifest["spec"]["replicatedJobs"]
                .as_array()
                .expect("replicated jobs")
                .iter()
                .find(|job| job["name"] == job_name)
                .expect("replicated job")["template"]["spec"]["template"]["spec"];
            let init_names = pod["initContainers"]
                .as_array()
                .expect("init containers")
                .iter()
                .filter_map(|container| container["name"].as_str())
                .collect::<Vec<_>>();
            if job_name == "controller" {
                assert!(
                    !init_names.contains(&"remote-cache-init"),
                    "explicit cache storage is custom"
                );
                for name in ["bootstrap-controller-copy", "extra-init"] {
                    assert!(init_names.contains(&name), "missing {name}");
                }
            } else {
                assert!(init_names.contains(&"bootstrap-worker-group-copy"));
                assert!(init_names.contains(&"extra-init"));
                assert!(!init_names.contains(&"remote-cache-init"));
            }
            let volumes = pod["volumes"].as_array().expect("volumes");
            assert!(volumes.iter().any(|volume| volume["name"] == "tls-secret"));
            assert!(
                volumes
                    .iter()
                    .any(|volume| volume["name"] == "remote-cache")
            );
            if job_name == "workers" {
                assert!(!volumes.iter().any(|volume| volume["name"] == "hf-secret"));
                assert!(
                    !volumes
                        .iter()
                        .any(|volume| volume["name"] == "init-only-hf")
                );
            }
            // The results sidecar reads results only; every other workload
            // container mounts the cache.
            for container in pod["containers"]
                .as_array()
                .expect("workload containers")
                .iter()
                .filter(|container| container["name"] != containers::RESULTS_SIDECAR)
            {
                let mounts = container["volumeMounts"].as_array().expect("mounts");
                assert!(mounts.iter().any(|mount| mount["name"] == "remote-cache"));
            }
            for container in pod["containers"]
                .as_array()
                .expect("workload containers")
                .iter()
                .chain(
                    pod["initContainers"]
                        .as_array()
                        .expect("init containers")
                        .iter(),
                )
            {
                let mounts = container["volumeMounts"].as_array().expect("mounts");
                // Only the authored extra init container mounts the shared TLS
                // volume; framework containers carry their own mounts.
                if container["name"] == "extra-init" {
                    assert!(mounts.iter().any(|mount| mount["name"] == "tls-secret"));
                }
                if job_name == "workers" {
                    assert!(!mounts.iter().any(|mount| mount["name"] == "hf-secret"));
                    assert!(!mounts.iter().any(|mount| mount["name"] == "init-only-hf"));
                }
                if container["name"] == "extra-init" {
                    let env = container["env"].as_array().expect("extra init env");
                    let env_from = container["envFrom"].as_array().expect("extra init envFrom");
                    assert!(
                        env_from
                            .iter()
                            .any(|entry| entry.get("configMapRef").is_some())
                    );
                    if job_name == "workers" {
                        assert!(
                            env_from
                                .iter()
                                .all(|entry| entry.get("secretRef").is_none())
                        );
                    } else {
                        assert!(
                            env_from
                                .iter()
                                .any(|entry| entry.get("secretRef").is_some())
                        );
                    }
                    // AWS SDK settings are dual-use dataset and endpoint-signing
                    // material, so workers retain them (remote-dataset spec).
                    for name in ["AWS_SHARED_CREDENTIALS_FILE", "AWS_SECRET_ACCESS_KEY"] {
                        assert!(env.iter().any(|entry| entry["name"] == name));
                    }
                }
            }
        }
    }

    /// An agentic replay controller holds the lowered corpus, so it
    /// is rendered with the worker pod sizing; every other controller keeps the
    /// routing default.
    #[test]
    fn a_corpus_lowering_controller_is_sized_as_a_worker_pod_plus_the_router() {
        let controller_resources = |spec: &AIPerfJobSetSpec| {
            let manifest = spec.to_k8s_manifest().expect("valid");
            manifest["spec"]["replicatedJobs"]
                .as_array()
                .expect("replicated jobs")
                .iter()
                .find(|job| job["name"] == "controller")
                .expect("controller job")["template"]["spec"]["template"]["spec"]["containers"]
                .as_array()
                .expect("containers")
                .iter()
                .find(|container| container["name"] == containers::CONTROLLER)
                .expect("controller container")["resources"]
                .clone()
        };
        let mut spec = minimal_spec();
        spec.resource_mode = ResourceMode::Guaranteed;
        let router = controller_resources(&spec);
        assert_eq!(router["limits"]["memory"], json!("192Mi"), "{router}");
        spec.size_controller_for_corpus_lowering();
        let driver = controller_resources(&spec);
        // Worker pod (3350m, 6Gi) plus the routing controller (75m, 192Mi).
        assert_eq!(driver["requests"]["memory"], json!("6336Mi"), "{driver}");
        assert_eq!(driver["limits"]["memory"], json!("6336Mi"), "{driver}");
        assert_eq!(driver["requests"]["cpu"], json!("3425m"), "{driver}");
    }

    #[test]
    fn recreated_job_uses_a_fresh_immutable_secret_for_every_role() {
        let first = minimal_spec();
        let mut next = first.clone();
        next.incarnation_uid = "next-uid".to_owned();
        next.worker_replicas = 20;
        assert_ne!(
            first.run_bootstrap_secret_name(),
            next.run_bootstrap_secret_name()
        );
        assert_eq!(
            next.run_bootstrap_secret_name(),
            next.clone().run_bootstrap_secret_name()
        );
        let manifest = next.to_k8s_manifest().expect("valid");
        for job in manifest["spec"]["replicatedJobs"].as_array().unwrap() {
            let volumes = job["template"]["spec"]["template"]["spec"]["volumes"]
                .as_array()
                .unwrap();
            let secrets: Vec<_> = volumes
                .iter()
                .filter_map(|volume| volume.get("secret"))
                .collect();
            assert_eq!(secrets.len(), 1);
            assert_eq!(secrets[0]["secretName"], next.run_bootstrap_secret_name());
            assert_ne!(secrets[0]["secretName"], first.run_bootstrap_secret_name());
        }
    }

    #[test]
    fn bootstrap_source_secret_is_mounted_only_in_the_copy_init_container() {
        let manifest = minimal_spec().to_k8s_manifest().expect("valid");
        for (job_name, source_name, private_name, role_container) in [
            (
                "controller",
                "bootstrap-controller",
                "bootstrap-controller-private",
                containers::CONTROLLER,
            ),
            (
                "workers",
                "bootstrap-worker-group",
                "bootstrap-worker-group-private",
                containers::WORKER_GROUP,
            ),
        ] {
            let pod = manifest["spec"]["replicatedJobs"]
                .as_array()
                .expect("replicated jobs")
                .iter()
                .find(|job| job["name"] == job_name)
                .expect("replicated job")["template"]["spec"]["template"]["spec"]
                .clone();
            let volumes = pod["volumes"].as_array().expect("volumes");
            let source = volumes
                .iter()
                .find(|volume| volume["name"] == source_name)
                .expect("source Secret volume");
            assert!(
                source["secret"]["defaultMode"]
                    .as_i64()
                    .is_some_and(|mode| mode & 0o004 != 0),
                "the source projection must be readable by a non-root uid: {source}"
            );

            let init = pod["initContainers"]
                .as_array()
                .expect("init containers")
                .iter()
                .find(|container| container["name"] == format!("{source_name}-copy"))
                .expect("copy init container");
            assert!(
                init["volumeMounts"]
                    .as_array()
                    .expect("init mounts")
                    .iter()
                    .any(|mount| mount["name"] == source_name),
                "the copy init container mounts the raw Secret"
            );

            for container in pod["containers"].as_array().expect("containers") {
                let mounts = container["volumeMounts"].as_array().expect("mounts");
                assert!(
                    !mounts.iter().any(|mount| mount["name"] == source_name),
                    "{} must not mount the raw bootstrap Secret",
                    container["name"]
                );
            }
            let role = pod["containers"]
                .as_array()
                .expect("containers")
                .iter()
                .find(|container| container["name"] == role_container)
                .expect("role container");
            assert!(
                role["volumeMounts"]
                    .as_array()
                    .expect("role mounts")
                    .iter()
                    .any(|mount| mount["name"] == private_name),
                "the role container reads the private copy"
            );
        }
    }

    #[test]
    fn controller_api_port_annotation_and_bind_share_one_resolved_value() {
        // The annotation is only useful if the controller binds the same port;
        // the container env is how the resolved value reaches the role.
        let mut spec = minimal_spec();
        spec.environment.ports.api_service = 8443;
        let manifest = spec.to_k8s_manifest().expect("valid");
        let controller = manifest["spec"]["replicatedJobs"]
            .as_array()
            .expect("replicated jobs")
            .iter()
            .find(|job| job["name"] == "controller")
            .expect("controller job");
        assert_eq!(
            controller["template"]["spec"]["template"]["metadata"]["annotations"]["prometheus.io/port"],
            json!("8443")
        );
        let controller_container = controller["template"]["spec"]["template"]["spec"]["containers"]
            .as_array()
            .expect("containers")
            .iter()
            .find(|container| container["name"] == containers::CONTROLLER)
            .expect("controller container");
        assert!(
            controller_container["env"]
                .as_array()
                .expect("env")
                .contains(&json!({
                    "name": ports::API_SERVICE_PORT_ENV,
                    "value": "8443",
                })),
            "controller container must receive the annotated port: {controller_container:?}"
        );
    }

    /// The oracle probed the controller pod's API (startup and liveness on
    /// `/healthz`; readiness was skipped so pod readiness never gates the
    /// controller's headless-service DNS) and probed no worker container. The
    /// controller probes target the same resolved API port the role binds.
    #[test]
    fn controller_container_is_probed_on_its_api_port_and_worker_groups_are_not() {
        let mut spec = minimal_spec();
        spec.environment.ports.api_service = 8443;
        let manifest = spec.to_k8s_manifest().expect("valid");
        let all: Vec<Value> = manifest["spec"]["replicatedJobs"]
            .as_array()
            .expect("replicated jobs")
            .iter()
            .flat_map(|job| {
                job["template"]["spec"]["template"]["spec"]["containers"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
            })
            .collect();
        let controller = all
            .iter()
            .find(|container| container["name"] == containers::CONTROLLER)
            .expect("controller container");
        for probe in ["startupProbe", "livenessProbe"] {
            assert_eq!(
                controller[probe]["httpGet"]["path"],
                json!("/healthz"),
                "{probe}: {controller:?}"
            );
            assert_eq!(
                controller[probe]["httpGet"]["port"],
                json!(8443),
                "{probe}: {controller:?}"
            );
        }
        assert!(
            controller.get("readinessProbe").is_none(),
            "controller readiness must not gate pod readiness: {controller:?}"
        );
        let workers: Vec<&Value> = all
            .iter()
            .filter(|container| container["name"] == containers::WORKER_GROUP)
            .collect();
        assert!(!workers.is_empty(), "the manifest renders a worker group");
        for worker in workers {
            for probe in ["startupProbe", "livenessProbe", "readinessProbe"] {
                assert!(worker.get(probe).is_none(), "{probe}: {worker:?}");
            }
        }
    }

    #[test]
    fn results_sidecar_is_native_and_preserves_its_pod_contract() {
        let mut spec = minimal_spec();
        spec.environment.ports.results_sidecar = 9191;
        spec.environment.results_sidecar_log_level = "warning".to_owned();
        let sidecar = spec.create_results_sidecar();
        assert_eq!(sidecar.name, containers::RESULTS_SIDECAR);
        assert_eq!(
            sidecar.command,
            Some(vec![
                "aiperf".to_owned(),
                "--kube-results-sidecar".to_owned()
            ])
        );
        assert_eq!(sidecar.args, None);
        assert!(sidecar.env.contains(&json!({
            "name": "AIPERF_RESULTS_SIDECAR_PORT", "value": "9191",
        })));
        assert!(sidecar.env.contains(&json!({
            "name": "AIPERF_RESULTS_SIDECAR_LOG_LEVEL", "value": "warning",
        })));
        assert!(sidecar.volume_mounts.contains(&json!({
            "name": "results", "mountPath": "/results", "readOnly": true,
        })));
        for probe in [
            sidecar.startup_probe,
            sidecar.liveness_probe,
            sidecar.readiness_probe,
        ] {
            let probe = probe.expect("sidecar retains health probes");
            assert_eq!(probe["httpGet"]["path"], "/healthz");
            assert_eq!(probe["httpGet"]["port"], 9191);
        }
    }

    #[test]
    fn results_sidecar_port_env_and_declared_port_share_one_resolved_value() {
        // The role binds the env value and the CLI dials the declared port, so
        // an override must move both or result downloads land on a dead port.
        let mut spec = minimal_spec();
        spec.environment.ports.results_sidecar = 9191;
        let manifest = spec.to_k8s_manifest().expect("valid");
        let controller = manifest["spec"]["replicatedJobs"]
            .as_array()
            .expect("replicated jobs")
            .iter()
            .find(|job| job["name"] == "controller")
            .expect("controller job");
        let sidecar = controller["template"]["spec"]["template"]["spec"]["containers"]
            .as_array()
            .expect("containers")
            .iter()
            .find(|container| container["name"] == containers::RESULTS_SIDECAR)
            .expect("results-sidecar container");
        assert!(
            sidecar["env"].as_array().expect("env").contains(&json!({
                "name": ports::RESULTS_SIDECAR_PORT_ENV,
                "value": "9191",
            })),
            "sidecar must bind the resolved port: {sidecar:?}"
        );
        assert_eq!(
            sidecar["ports"],
            json!([{"containerPort": 9191, "name": "results"}]),
            "the dialed `results` port must be the same resolved value"
        );
    }

    #[test]
    fn minimal_manifest_matches_the_native_golden() {
        assert_eq!(
            minimal_spec().to_k8s_manifest().expect("valid"),
            golden("jobset_minimal")
        );
    }

    #[test]
    fn rich_manifest_matches_the_native_golden() {
        let spec = AIPerfJobSetSpec {
            name: "aiperf-rich".to_owned(),
            namespace: "ns2".to_owned(),
            job_id: "rich".to_owned(),
            incarnation_uid: "uid".to_owned(),
            image: "img:2".to_owned(),
            image_pull_policy: Some("IfNotPresent".to_owned()),
            resource_mode: ResourceMode::Guaranteed,
            controller_hub_http_bind: None,
            remote_dataset: false,
            worker_replicas: 3,
            ttl_seconds: Some(120),
            keep_failed_pods: false,
            pod_template: PodTemplateConfig::from_value(&json!({
                "env": [{"name": "FOO", "value": "bar"}, {"name": "AIPERF_JOB_ID", "value": "nope"}],
                "volumes": [{"name": "extra", "emptyDir": {}}],
                "volumeMounts": [{"name": "extra", "mountPath": "/extra"}],
                "nodeSelector": {"gpu": "true"},
                "tolerations": [{"key": "k", "operator": "Exists"}],
                "affinity": {"nodeAffinity": {}},
                "annotations": {"a": "b"},
                "labels": {"l": "v"},
                "imagePullSecrets": [{"name": "regcred"}],
                "serviceAccountName": "sa",
                "containerSecurityContext": {"capabilities": {"add": ["SYS_ADMIN"]}, "runAsUser": 1500},
                "shareProcessNamespace": true,
                "priorityClassName": "high",
                "runtimeClassName": "nvidia",
                "schedulerName": "custom",
                "topologySpreadConstraints": [{"maxSkew": 1}],
                "hostAliases": [{"ip": "1.2.3.4", "hostnames": ["h"]}],
                "dnsPolicy": "None",
                "dnsConfig": {"nameservers": ["1.1.1.1"]},
                "terminationGracePeriodSeconds": 45,
                "podSecurityContext": {"fsGroup": 2000},
                "initContainers": [{"name": "userinit", "image": "busybox"}],
                "extraPodSpec": {"schedulingGates": [{"name": "g"}]},
            })),
            scheduling: SchedulingConfig {
                queue_name: Some("lq".to_owned()),
                priority_class: Some("pc".to_owned()),
            },
            name_label: Some("My Bench".to_owned()),
            extra_annotations: BTreeMap::from([("x".to_owned(), "y".to_owned())]),
            environment: ManifestEnvironment::default(),
        };
        assert_eq!(
            spec.to_k8s_manifest().expect("valid"),
            golden("jobset_rich")
        );
    }

    #[test]
    fn keep_failed_pods_and_no_resources_manifest_matches_the_native_golden() {
        let spec = AIPerfJobSetSpec {
            name: "aiperf-kf".to_owned(),
            namespace: "ns3".to_owned(),
            job_id: "kf".to_owned(),
            incarnation_uid: "uid".to_owned(),
            image: "img:3".to_owned(),
            image_pull_policy: None,
            resource_mode: ResourceMode::None,
            controller_hub_http_bind: None,
            remote_dataset: false,
            worker_replicas: 2,
            ttl_seconds: None,
            keep_failed_pods: true,
            pod_template: PodTemplateConfig::default(),
            scheduling: SchedulingConfig::default(),
            name_label: None,
            extra_annotations: BTreeMap::new(),
            environment: ManifestEnvironment::default(),
        };
        assert_eq!(
            spec.to_k8s_manifest().expect("valid"),
            golden("jobset_keepfailed")
        );
    }

    #[test]
    fn kueue_default_queue_suspends_the_jobset() {
        let mut environment = ManifestEnvironment::default();
        environment.jobset.kueue_default_queue_name = "default-lq".to_owned();
        let mut spec = minimal_spec();
        spec.environment = environment;
        let manifest = spec.to_k8s_manifest().expect("valid");
        assert_eq!(manifest["spec"]["suspend"], json!(true));
        assert_eq!(
            manifest["metadata"]["labels"][kueue_labels::QUEUE_NAME],
            json!("default-lq")
        );
    }

    #[test]
    fn audit_warnings_are_empty_for_a_clean_template() {
        assert!(pod_template_audit_warnings(&PodTemplateConfig::default()).is_empty());
    }

    /// The accepted-override warnings reproduce the oracle's wording
    /// (`risky_volume_warnings`, `risky_security_context_warnings`,
    /// `risky_init_container_warnings`).
    #[test]
    fn audit_warnings_match_the_oracle_wording() {
        let template = PodTemplateConfig::from_value(&json!({
            "volumes": [
                {"name": "host-etc", "hostPath": {"path": "/etc"}},
                {"name": "shm", "hostPath": {"path": "/dev/shm"}},
                {"name": "data", "nfs": {"server": "filer", "path": "/exports"}},
            ],
            "containerSecurityContext": {
                "capabilities": {"add": ["SYS_ADMIN"], "drop": ["NET_RAW"]},
                "readOnlyRootFilesystem": false,
                "seccompProfile": {"type": "Unconfined"},
            },
            "podSecurityContext": {"runAsUser": 0},
            "initContainers": [
                {"name": "init", "image": "busybox", "securityContext": {"privileged": true}},
                {"name": "plain", "image": "busybox", "securityContext": {"runAsUser": 1500}},
            ],
        }));
        let warnings = pod_template_audit_warnings(&template);
        assert_eq!(
            warnings,
            vec![
                "podTemplate.volumes[0] ('host-etc'): hostPath volume mounting node path '/etc' \
                 which exposes node credentials, the container runtime, or kubelet state to the \
                 benchmark pod. This is allowed - AIPerf benchmarks legitimately need host \
                 access - but it is not covered by AIPerf's pod hardening."
                    .to_owned(),
                "podTemplate.volumes[1] ('shm'): hostPath volume mounting node path '/dev/shm'. \
                 This is allowed - AIPerf benchmarks legitimately need host access - but it is \
                 not covered by AIPerf's pod hardening."
                    .to_owned(),
                "podTemplate.volumes[2] ('data'): nfs volume backed by storage outside the pod. \
                 This is allowed - AIPerf benchmarks legitimately need host access - but it is \
                 not covered by AIPerf's pod hardening."
                    .to_owned(),
                "podTemplate.containerSecurityContext: adds Linux capabilities ['SYS_ADMIN']; \
                 narrows the dropped capability set to ['NET_RAW'] instead of ALL; disables \
                 readOnlyRootFilesystem; sets seccompProfile.type='Unconfined'. This is allowed \
                 - profiling, GPU, and tracing workloads legitimately need it - but it widens \
                 the hardened container securityContext AIPerf applies to every benchmark \
                 container."
                    .to_owned(),
                "podTemplate.podSecurityContext: sets runAsUser=0. This is allowed - profiling, \
                 GPU, and tracing workloads legitimately need it - but it widens the hardened \
                 container securityContext AIPerf applies to every benchmark container."
                    .to_owned(),
                "podTemplate.initContainers[0] ('init'): sets privileged=True. This is allowed \
                 - init containers exist for sysctl tweaks and permission fixups - but the \
                 container runs outside AIPerf's hardened baseline."
                    .to_owned(),
                "podTemplate.initContainers[1] ('plain'): supplies its own securityContext, so \
                 AIPerf's hardened container baseline is not applied to it. This is allowed - \
                 init containers exist for sysctl tweaks and permission fixups - but the \
                 container runs outside AIPerf's hardened baseline."
                    .to_owned(),
            ]
        );
    }
}
